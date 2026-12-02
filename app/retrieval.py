"""Heading-aware Markdown chunking and a small BM25 + TF-IDF retriever."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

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
        heading = title
        lines: list[str] = []
        for line in raw.splitlines():
            match = HEADING_RE.match(line)
            if match:
                if lines:
                    sections.append((heading, lines))
                heading = match.group(2)
                lines = []
            else:
                lines.append(line)
        if lines:
            sections.append((heading, lines))

        for section_heading, section_lines in sections:
            section_text = "\n".join(section_lines).strip()
            if not section_text:
                continue
            # Include headings in each chunk so a short section keeps its context.
            content = f"{section_heading}. {section_text}"
            for part in _split_section(content, chunk_size, overlap):
                article_match = re.match(r"^(KB-\d{3})", path.stem)
                chunks.append(
                    Chunk(
                        article_id=article_match.group(1) if article_match else path.stem,
                        title=title.replace("-", " "),
                        heading=section_heading,
                        text=part,
                    )
                )
    return chunks


class HybridRetriever:
    """In-memory BM25 and sparse TF-IDF ranking, with a 0..1 lexical confidence score."""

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

    def search(self, query: str, top_k: int = 4) -> tuple[list[SearchResult], float]:
        query_tokens = tokenize(query)
        query_terms = set(query_tokens)
        if not query_terms or not self.chunks:
            return [], 0.0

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
        return results, confidence
