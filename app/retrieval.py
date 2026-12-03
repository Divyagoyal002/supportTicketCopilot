"""Heading-aware chunking with lexical, vector, and RRF retrieval."""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.embeddings import EmbeddingClient, EmbeddingError

WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "get",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "please",
    "the",
    "this",
    "to",
    "we",
    "what",
    "when",
    "where",
    "with",
    "you",
    "your",
}


def tokenize(text: str) -> list[str]:
    return [word.lower() for word in WORD_RE.findall(text) if word.lower() not in STOP_WORDS]


@dataclass(frozen=True)
class Chunk:
    article_id: str
    title: str
    heading: str
    text: str

    @property
    def evidence(self) -> str:
        cleaned = " ".join(self.text.split())
        sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
        return sentence[:320]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResponse:
    results: list[SearchResult]
    # Raw top cosine for vector/hybrid retrieval; never an RRF score.
    confidence: float
    embedding_tokens: int = 0


class Retriever(Protocol):
    async def initialize(self) -> None: ...

    async def search(self, query: str, top_k: int = 4) -> SearchResponse: ...


def _split_section(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    results: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(words):
        end = min(len(words), start + size)
        results.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return results


def load_markdown_chunks(directory: Path, chunk_size: int = 500, overlap: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = path.stem
        sections: list[tuple[str, list[str]]] = []
        heading_path: list[str] = []
        lines: list[str] = []
        for line in raw.splitlines():
            match = HEADING_RE.match(line)
            if match:
                if lines:
                    sections.append((" > ".join(heading_path) or title, lines))
                level = len(match.group(1))
                heading_path = heading_path[: level - 1]
                heading_path.append(match.group(2))
                lines = []
            else:
                lines.append(line)
        if lines:
            sections.append((" > ".join(heading_path) or title, lines))

        article_id_match = re.match(r"^(KB-\d{3})", path.stem)
        article_id = article_id_match.group(1) if article_id_match else path.stem
        article_title = title.replace("-", " ")
        nonempty_sections = [
            (section_heading, "\n".join(section_lines).strip())
            for section_heading, section_lines in sections
            if "\n".join(section_lines).strip()
        ]
        if not nonempty_sections:
            continue

        article_word_count = sum(
            len(f"{article_title} {section_heading} {section_text}".split())
            for section_heading, section_text in nonempty_sections
        )
        if article_word_count <= chunk_size:
            text = "\n".join(
                f"{article_title}. {section_heading}. {section_text}"
                for section_heading, section_text in nonempty_sections
            )
            chunks.append(
                Chunk(
                    article_id=article_id,
                    title=article_title,
                    heading=nonempty_sections[0][0],
                    text=text,
                )
            )
            continue

        for section_heading, section_text in nonempty_sections:
            prefix = f"{article_title}. {section_heading}."
            section_size = max(1, chunk_size - len(prefix.split()))
            for part in _split_section(section_text, section_size, overlap):
                chunks.append(
                    Chunk(
                        article_id=article_id,
                        title=article_title,
                        heading=section_heading,
                        text=f"{prefix} {part}",
                    )
                )
    return chunks


class HybridRetriever:
    """In-memory BM25 and sparse TF-IDF keyword ranking."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tokens = [tokenize(chunk.text) for chunk in chunks]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = sum(self._lengths) / max(1, len(self._lengths))
        document_frequency: dict[str, int] = {}
        for tokens in self._tokens:
            for term in set(tokens):
                document_frequency[term] = document_frequency.get(term, 0) + 1
        total = len(chunks)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    async def initialize(self) -> None:
        return None

    async def search(self, query: str, top_k: int = 4) -> SearchResponse:
        query_tokens = tokenize(query)
        query_terms = set(query_tokens)
        if not query_terms or not self.chunks:
            return SearchResponse(results=[], confidence=0.0)

        term_query_weights: dict[str, float] = {}
        query_norm = 0.0
        for term in query_terms:
            idf = math.log(1 + len(self.chunks) / (1 + sum(term in doc for doc in self._tokens)))
            term_query_weights[term] = idf
            query_norm += idf * idf
        query_norm = math.sqrt(query_norm)
        scored: list[SearchResult] = []
        for chunk, tokens, length in zip(self.chunks, self._tokens, self._lengths, strict=True):
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            bm25 = 0.0
            dot = 0.0
            document_norm = 0.0
            matched = 0
            for term, query_weight in term_query_weights.items():
                count = counts.get(term, 0)
                if count:
                    matched += 1
                    denominator = count + 1.5 * (
                        1 - 0.75 + 0.75 * length / max(1, self._average_length)
                    )
                    bm25 += self._idf.get(term, 0.0) * count * 2.5 / denominator
                    document_weight = (1 + math.log(count)) * self._idf.get(term, 0.0)
                    dot += query_weight * document_weight
                    document_norm += document_weight * document_weight
            cosine = dot / max(1e-12, query_norm * math.sqrt(document_norm))
            coverage = matched / len(query_terms)
            bm25_scaled = bm25 / (bm25 + 2.0) if bm25 > 0 else 0.0
            combined = (0.55 * bm25_scaled + 0.45 * cosine) * (0.5 + 0.5 * min(1.0, coverage * 2.0))
            if combined > 0:
                scored.append(SearchResult(chunk=chunk, score=min(1.0, combined)))
        scored.sort(key=lambda result: result.score, reverse=True)
        results = scored[:top_k]
        confidence = results[0].score if results else 0.0
        return SearchResponse(results=results, confidence=confidence)


class VectorRetriever:
    """In-memory cosine search over embeddings generated by an embedding client."""

    def __init__(self, chunks: list[Chunk], embedding_client: EmbeddingClient) -> None:
        self.chunks = chunks
        self._embedding_client = embedding_client
        self._vectors: list[list[float]] | None = None
        self._index_embedding_tokens = 0
        self._initialization_lock = asyncio.Lock()
        self._query_vectors: dict[str, list[float]] = {}
        self._query_cache_lock = asyncio.Lock()

    @property
    def index_embedding_tokens(self) -> int:
        return self._index_embedding_tokens

    async def initialize(self) -> None:
        if self._vectors is not None:
            return
        async with self._initialization_lock:
            if self._vectors is not None:
                return
            if not self.chunks:
                self._vectors = []
                return
            inputs = [f"{chunk.title}. {chunk.heading}. {chunk.text}" for chunk in self.chunks]
            embedded = await self._embedding_client.embed(inputs)
            if len(embedded.vectors) != len(self.chunks):
                raise EmbeddingError("Embedding count does not match the knowledge base")
            dimensions = len(embedded.vectors[0])
            if dimensions == 0 or any(len(vector) != dimensions for vector in embedded.vectors):
                raise EmbeddingError("Knowledge base vectors have inconsistent dimensions")
            self._vectors = embedded.vectors
            self._index_embedding_tokens = embedded.input_tokens

    async def search(self, query: str, top_k: int = 4) -> SearchResponse:
        return (await self.search_many([query], top_k))[0]

    async def search_many(self, queries: Sequence[str], top_k: int = 4) -> list[SearchResponse]:
        await self.initialize()
        if self._vectors is None:
            raise EmbeddingError("Vector index did not initialize")
        if not queries:
            return []
        unique_queries = list(dict.fromkeys(query for query in queries if query.strip()))
        async with self._query_cache_lock:
            missing_queries = [
                query for query in unique_queries if query not in self._query_vectors
            ]
            cached_vectors = {
                query: self._query_vectors[query]
                for query in unique_queries
                if query in self._query_vectors
            }
        query_tokens: dict[str, int] = {}
        if missing_queries:
            embedded = await self._embedding_client.embed(missing_queries)
            if len(embedded.vectors) != len(missing_queries):
                raise EmbeddingError("Query embedding count does not match the query count")
            token_share, remainder = divmod(embedded.input_tokens, len(missing_queries))
            new_vectors = dict(zip(missing_queries, embedded.vectors, strict=True))
            query_tokens = {
                query: token_share + (1 if index < remainder else 0)
                for index, query in enumerate(missing_queries)
            }
            async with self._query_cache_lock:
                for query, vector in new_vectors.items():
                    if len(self._query_vectors) >= 512:
                        oldest_query = next(iter(self._query_vectors))
                        del self._query_vectors[oldest_query]
                    self._query_vectors[query] = vector
            cached_vectors.update(new_vectors)

        responses: list[SearchResponse] = []
        charged_queries: set[str] = set()
        for query in queries:
            if not query.strip():
                responses.append(SearchResponse(results=[], confidence=0.0))
                continue
            query_vector = cached_vectors.get(query)
            if query_vector is None:
                raise EmbeddingError("Query embedding was not found")
            if self._vectors and len(query_vector) != len(self._vectors[0]):
                raise EmbeddingError("Query and index embedding dimensions do not match")
            scored = [
                SearchResult(chunk=chunk, score=max(0.0, _cosine_similarity(query_vector, vector)))
                for chunk, vector in zip(self.chunks, self._vectors, strict=True)
            ]
            scored.sort(key=lambda result: result.score, reverse=True)
            results = [result for result in scored[:top_k] if result.score > 0]
            query_input_tokens = (
                query_tokens.get(query, 0) if query not in charged_queries else 0
            )
            charged_queries.add(query)
            responses.append(
                SearchResponse(
                    results=results,
                    confidence=results[0].score if results else 0.0,
                    embedding_tokens=query_input_tokens,
                )
            )
        return responses


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise EmbeddingError("Embedding vectors have different dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def fuse_rankings(
    lexical: Sequence[SearchResult],
    vector: Sequence[SearchResult],
    top_k: int,
    rrf_constant: int = 60,
) -> SearchResponse:
    """Combine lexical and vector rankings with reciprocal-rank fusion."""
    scores: dict[Chunk, float] = {}
    for ranking in (lexical, vector):
        for rank, result in enumerate(ranking, start=1):
            scores[result.chunk] = scores.get(result.chunk, 0.0) + 1 / (rrf_constant + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    results = [SearchResult(chunk=chunk, score=score) for chunk, score in ordered]
    maximum_score = 2 / (rrf_constant + 1)
    confidence = min(1.0, results[0].score / maximum_score) if results else 0.0
    return SearchResponse(results=results, confidence=confidence)


def fuse_multiple_rankings(
    rankings: Sequence[Sequence[SearchResult]], top_k: int, rrf_constant: int = 60
) -> list[SearchResult]:
    """Fuse several per-issue rankings while keeping rank scores separate from relevance."""
    scores: dict[Chunk, float] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            scores[result.chunk] = scores.get(result.chunk, 0.0) + 1 / (rrf_constant + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [SearchResult(chunk=chunk, score=score) for chunk, score in ordered]


class ReciprocalRankFusionRetriever:
    """Fuse the current BM25/TF-IDF ranking with Azure vector search."""

    def __init__(self, lexical: HybridRetriever, vector: VectorRetriever) -> None:
        self.chunks = lexical.chunks
        self._lexical = lexical
        self._vector = vector

    @property
    def index_embedding_tokens(self) -> int:
        return self._vector.index_embedding_tokens

    async def initialize(self) -> None:
        await self._vector.initialize()

    async def search(self, query: str, top_k: int = 4) -> SearchResponse:
        lexical_response, vector_response = await asyncio.gather(
            self._lexical.search(query, top_k), self._vector.search(query, top_k)
        )
        fused = fuse_rankings(lexical_response.results, vector_response.results, top_k)
        return SearchResponse(
            results=fused.results,
            confidence=vector_response.confidence,
            embedding_tokens=vector_response.embedding_tokens,
        )

    async def search_queries(
        self,
        english_queries: Sequence[str],
        original_text: str,
        top_k: int = 4,
    ) -> SearchResponse:
        """Use English queries for BM25 and English plus original text for dense search."""
        if not english_queries:
            return SearchResponse(results=[], confidence=0.0)
        lexical_responses = await asyncio.gather(
            *(self._lexical.search(query, top_k) for query in english_queries)
        )
        dense_queries = list(dict.fromkeys([*english_queries, original_text.strip()]))
        dense_queries = [query for query in dense_queries if query]
        vector_responses = await self._vector.search_many(dense_queries, top_k)
        rankings = [response.results for response in lexical_responses] + [
            response.results for response in vector_responses
        ]
        return SearchResponse(
            results=fuse_multiple_rankings(rankings, top_k),
            confidence=max((response.confidence for response in vector_responses), default=0.0),
            embedding_tokens=sum(response.embedding_tokens for response in vector_responses),
        )
