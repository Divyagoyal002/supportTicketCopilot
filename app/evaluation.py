"""Evaluation harness for labeled tickets and citation support checks."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.embeddings import AzureOpenAIEmbeddingClient, EmbeddingClient
from app.logging_config import request_id_context
from app.main import make_model_client, make_retriever
from app.metrics import accuracy, hit_rate_at_k, per_class_metrics
from app.retrieval import (
    HybridRetriever,
    SearchResult,
    VectorRetriever,
    fuse_rankings,
    load_markdown_chunks,
    tokenize,
)
from app.schemas import Category, TicketRequest
from app.service import SupportService
from app.settings import Settings

ROOT = Path(__file__).resolve().parent.parent
CITATION_RE = re.compile(r"\[(KB-\d{3})\]")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _retrieved_article_ids(results: Sequence[SearchResult]) -> list[str]:
    return list(dict.fromkeys(result.chunk.article_id for result in results))


def _reciprocal_rank(
    expected_article_ids: Sequence[str], retrieved_article_ids: Sequence[str]
) -> float:
    expected = set(expected_article_ids)
    return next(
        (
            1 / rank
            for rank, article_id in enumerate(retrieved_article_ids, start=1)
            if article_id in expected
        ),
        0.0,
    )


async def run_retrieval_comparison(
    settings: Settings | None = None,
    embedding_client: EmbeddingClient | None = None,
) -> str:
    """Compare keyword, Azure-vector, and RRF retrieval without chat-model calls."""
    app_settings = settings or Settings()
    if embedding_client is None and not app_settings.azure_embeddings_available:
        raise ValueError(
            "Set AZURE_EMBEDDING_ENDPOINT and AZURE_EMBEDDING_API_KEY, or configure the "
            "Azure OpenAI endpoint and key, before running retrieval comparison."
        )

    tickets = {row["id"]: row for row in _read_jsonl(ROOT / "data" / "tickets.jsonl")}
    labels = _read_jsonl(ROOT / "data" / "labels.jsonl")
    challenge_tickets = _read_jsonl(ROOT / "data" / "retrieval_challenges.jsonl")
    tickets.update({row["id"]: row for row in challenge_tickets})
    challenge_labels = [
        {"id": row["id"], "expected_article_ids": row["expected_article_ids"]}
        for row in challenge_tickets
    ]
    chunks = load_markdown_chunks(ROOT / "kb")
    lexical = HybridRetriever(chunks)
    vector = VectorRetriever(
        chunks,
        embedding_client or AzureOpenAIEmbeddingClient(app_settings),
    )
    all_labels = [*labels, *challenge_labels]
    test_tickets = [TicketRequest.model_validate(tickets[label["id"]]) for label in all_labels]
    queries = [f"{ticket.subject}\n{ticket.body}".strip() for ticket in test_tickets]
    vector_results = await vector.search_many(queries, app_settings.retrieval_top_k)
    lexical_results = [
        await lexical.search(query, app_settings.retrieval_top_k) for query in queries
    ]
    rrf_results = [
        fuse_rankings(lexical.results, vector_result.results, app_settings.retrieval_top_k)
        for lexical, vector_result in zip(lexical_results, vector_results, strict=True)
    ]
    rankings = {
        "BM25 + TF-IDF": lexical_results,
        "Azure embedding cosine": vector_results,
        "Reciprocal Rank Fusion (RRF)": rrf_results,
    }

    baseline_count = len(labels)
    datasets = (
        ("Original labeled set", labels, 0, baseline_count),
        ("Challenging paraphrases", challenge_labels, baseline_count, len(all_labels)),
        ("Combined", all_labels, 0, len(all_labels)),
    )
    metric_rows: list[str] = []
    for dataset_name, dataset_labels, start, end in datasets:
        for method, responses in rankings.items():
            hit_at_one: list[float] = []
            hit_at_k: list[float] = []
            reciprocal_ranks: list[float] = []
            for label, response in zip(dataset_labels, responses[start:end], strict=True):
                article_ids = _retrieved_article_ids(response.results)
                expected = label["expected_article_ids"]
                hit_at_one.append(hit_rate_at_k(expected, article_ids[:1]))
                hit_at_k.append(hit_rate_at_k(expected, article_ids))
                reciprocal_ranks.append(_reciprocal_rank(expected, article_ids))
            count = max(1, len(dataset_labels))
            metric_rows.append(
                f"| {dataset_name} ({len(dataset_labels)}) | {method} | "
                f"{sum(hit_at_one) / count:.3f} | {sum(hit_at_k) / count:.3f} | "
                f"{sum(reciprocal_ranks) / count:.3f} |"
            )

    disagreement_rows: list[str] = []
    for label, ticket, lexical_result, vector_result, rrf_result in zip(
        challenge_labels,
        challenge_tickets,
        lexical_results[baseline_count:],
        vector_results[baseline_count:],
        rrf_results[baseline_count:],
        strict=True,
    ):
        expected = label["expected_article_ids"]
        method_article_ids = [
            _retrieved_article_ids(result.results)
            for result in (lexical_result, vector_result, rrf_result)
        ]
        top_articles = [article_ids[:1] for article_ids in method_article_ids]
        if all(hit_rate_at_k(expected, article_ids) for article_ids in top_articles):
            continue
        ticket_id = ticket["id"]
        disagreement_rows.append(
            f"| {ticket_id} | {', '.join(expected)} | "
            f"{', '.join(top_articles[0]) or '—'} | "
            f"{', '.join(top_articles[1]) or '—'} | "
            f"{', '.join(top_articles[2]) or '—'} |"
        )
    disagreements = (
        "\n".join(disagreement_rows)
        if disagreement_rows
        else "All methods ranked an expected article first for every challenge ticket."
    )

    total_embedding_tokens = vector.index_embedding_tokens + sum(
        result.embedding_tokens for result in vector_results
    )
    embedding_rate = app_settings.effective_cost_per_million_embedding_tokens_usd
    cost = total_embedding_tokens * embedding_rate / 1_000_000
    if app_settings.cost_per_million_embedding_tokens_usd > 0:
        cost_note = "This estimate uses the configured rate; it is not an Azure bill."
    elif embedding_rate > 0:
        cost_note = (
            "This estimate uses the Azure Global Standard reference rate for "
            "text-embedding-3-small ($0.02/M input tokens); actual prices vary by deployment."
        )
    else:
        cost_note = (
            "Embedding cost is unavailable until `COST_PER_MILLION_EMBEDDING_TOKENS_USD` is set."
        )
    count = max(1, len(all_labels))
    return f"""# Retrieval comparison

Baseline tickets: {len(labels)} (synthetic)  
Challenging tickets: {len(challenge_labels)} (synthetic paraphrases)  
Top-k: {app_settings.retrieval_top_k}  
Embedding deployment: `{app_settings.embedding_deployment}`

| Dataset | Retrieval method | Hit@1 | Hit@{app_settings.retrieval_top_k} | MRR |
|---|---|---:|---:|---:|
{chr(10).join(metric_rows)}

Azure embedding tokens: {total_embedding_tokens}  
Estimated embedding cost: ${cost:.8f} total (${cost / count:.8f}/ticket)

## Challenging-set top-1 ranking disagreements

| Ticket | Expected article | BM25 + TF-IDF top-1 | Azure vector top-1 | RRF top-1 |
|---|---|---|---|---|
{disagreements}

Hit@k counts a ticket as found when at least one expected article appears in the top-k. MRR uses
the rank of the first expected article. The challenge set uses paraphrases written from the same
help-centre articles and is a stress test, not an independent measure of production performance.
{cost_note}
"""


def groundedness_check(reply: str, article_text: dict[str, str]) -> tuple[int, int]:
    """Return supported factual claim lines and total factual claim lines.

    This is a lexical sanity check, not an entailment or truthfulness proof.
    """
    supported = total = 0
    for line in (part.strip() for part in reply.splitlines()):
        if not line or line.endswith("?"):
            continue
        citations = CITATION_RE.findall(line)
        claim = CITATION_RE.sub("", line).strip()
        total += 1
        claim_terms = set(tokenize(claim))
        if citations and all(
            article_id in article_text
            and bool(claim_terms.intersection(tokenize(article_text[article_id])))
            for article_id in citations
        ):
            supported += 1
    return supported, total


async def run_evaluation(settings: Settings | None = None) -> str:
    app_settings = settings or Settings()
    tickets = {row["id"]: row for row in _read_jsonl(ROOT / "data" / "tickets.jsonl")}
    labels = _read_jsonl(ROOT / "data" / "labels.jsonl")
    chunks = load_markdown_chunks(ROOT / "kb")
    retriever = make_retriever(app_settings, chunks)
    await retriever.initialize()
    service = SupportService(make_model_client(app_settings), retriever, app_settings)
    article_text: dict[str, str] = {}
    for chunk in chunks:
        article_text[chunk.article_id] = article_text.get(chunk.article_id, "") + " " + chunk.text

    actual_categories: list[str] = []
    predicted_categories: list[str] = []
    actual_urgencies: list[str] = []
    predicted_urgencies: list[str] = []
    retrieval_hits: list[float] = []
    grounded_claims = total_claims = 0
    grounded_replies = answerable_replies = 0
    latencies_ms: list[float] = []
    for label in labels:
        ticket_data = tickets[label["id"]]
        ticket = TicketRequest.model_validate(ticket_data)
        started = time.perf_counter()
        request_token = request_id_context.set(f"eval-{ticket.id}")
        try:
            triage = await service.triage(ticket)
            reply = await service.reply(ticket)
        finally:
            request_id_context.reset(request_token)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        retrieval = await retriever.search(
            f"{ticket.subject}\n{ticket.body}", app_settings.retrieval_top_k
        )
        retrieved_ids = _retrieved_article_ids(retrieval.results)
        retrieval_hits.append(hit_rate_at_k(label["expected_article_ids"], retrieved_ids))
        actual_categories.append(label["category"])
        predicted_categories.append(triage.category.value)
        actual_urgencies.append(label["urgency"])
        predicted_urgencies.append(triage.urgency.value)
        if reply.answerable:
            answerable_replies += 1
            supported, total = groundedness_check(reply.reply, article_text)
            grounded_claims += supported
            total_claims += total
            if total > 0 and supported == total:
                grounded_replies += 1

    class_rows = per_class_metrics(
        actual_categories,
        predicted_categories,
        [category.value for category in Category],
    )
    average_cost = (
        (
            service.total_input_tokens
            * app_settings.effective_cost_per_million_input_tokens_usd
            + service.total_output_tokens
            * app_settings.effective_cost_per_million_output_tokens_usd
            + (
                service.total_embedding_tokens
                + getattr(retriever, "index_embedding_tokens", 0)
            )
            * app_settings.effective_cost_per_million_embedding_tokens_usd
        )
        / 1_000_000
        / max(1, len(labels))
    )
    total_embedding_tokens = service.total_embedding_tokens + getattr(
        retriever, "index_embedding_tokens", 0
    )
    total_cost = average_cost * max(1, len(labels))
    pricing_assumption = (
        "Azure Global Standard reference rates: GPT-4.1 mini $0.40/M input and $1.60/M output; "
        "text-embedding-3-small $0.02/M input. Override the COST_PER_MILLION_* settings for "
        "your deployment SKU/region or a different model."
        if app_settings.model_backend == "azure_openai"
        and app_settings.model_name.lower().startswith("gpt-4.1-mini")
        and app_settings.embedding_deployment.lower().startswith("text-embedding-3-small")
        else (
            "Rates come from COST_PER_MILLION_* settings; zero rates mean cost is unavailable."
        )
    )
    class_table = "\n".join(
        f"| {name} | {metrics.precision:.3f} | {metrics.recall:.3f} | {metrics.support} |"
        for name, metrics in class_rows.items()
    )
    retrieval_hit_rate = sum(retrieval_hits) / max(1, len(retrieval_hits))
    grounded_share = grounded_claims / max(1, total_claims)
    grounded_pass_rate = grounded_replies / max(1, answerable_replies)
    average_latency_ms = sum(latencies_ms) / max(1, len(latencies_ms))
    category_errors = Counter(
        f"{expected} → {received}"
        for expected, received in zip(actual_categories, predicted_categories, strict=True)
        if expected != received
    )
    urgency_errors = Counter(
        f"{expected} → {received}"
        for expected, received in zip(actual_urgencies, predicted_urgencies, strict=True)
        if expected != received
    )
    common_category_error = category_errors.most_common(1)[0][0] if category_errors else "none"
    common_urgency_error = urgency_errors.most_common(1)[0][0] if urgency_errors else "none"
    retrieval_misses = sum(hit == 0 for hit in retrieval_hits)
    report = f"""# Evaluation results

Run mode: `{app_settings.model_backend}`  
Retrieval mode: `{type(retriever).__name__}`  
Labeled tickets: {len(labels)}  
Retrieval top-k: {app_settings.retrieval_top_k}  
Confidence threshold: {app_settings.retrieval_confidence_threshold:.2f}

| Metric | Result |
|---|---:|
| Category accuracy | {accuracy(actual_categories, predicted_categories):.3f} |
| Urgency accuracy | {accuracy(actual_urgencies, predicted_urgencies):.3f} |
| Retrieval hit-rate@{app_settings.retrieval_top_k} | {retrieval_hit_rate:.3f} |
| Grounded answer pass rate | {grounded_replies}/{answerable_replies} ({grounded_pass_rate:.3f}) |
| Grounded claim lines | {grounded_claims}/{total_claims} ({grounded_share:.3f}) |
| Average triage + reply latency | {average_latency_ms:.2f} ms/ticket |
| Chat input tokens | {service.total_input_tokens} |
| Chat output tokens | {service.total_output_tokens} |
| Embedding tokens | {total_embedding_tokens} |
| Estimated model + embedding cost | ${total_cost:.8f} total (${average_cost:.8f}/ticket) |

Cost estimate: {pricing_assumption}

## Category precision and recall

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
{class_table}

## Error analysis

1. Category errors: {sum(category_errors.values())}; the most common was `{common_category_error}`.
   Review those examples with support agents and refine the routing rules or model instructions.
2. Urgency errors: {sum(urgency_errors.values())}; the most common was `{common_urgency_error}`.
   Define impact-based urgency examples with agents and evaluate on tickets from each tier.
3. Retrieval missed {retrieval_misses} expected article sets. Review the misses and compare
   keyword, vector, and RRF rankings. The groundedness check only verifies article IDs and lexical
   overlap; it does not prove the cited text entails the claim.

The corpus and labels are synthetic, so these error counts are not production estimates. Replace
these samples with reviewed historical tickets before making production claims.

## Limits

The local model is a deterministic offline baseline, not a generative LLM. The results above are
from the configured provider. Cost uses the documented reference rates where they match the
configured deployments, or the `COST_PER_MILLION_*_TOKENS_USD` settings. Actual prices vary by
deployment SKU and region; treat this as an estimate rather than a bill. Azure quota/credits,
provider latency, and model quality also vary by deployment and region.
"""
    return report
