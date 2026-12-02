"""Evaluation harness for labeled tickets and citation support checks."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from app.logging_config import request_id_context
from app.main import make_model_client
from app.metrics import accuracy, hit_rate_at_k, per_class_metrics
from app.retrieval import HybridRetriever, load_markdown_chunks, tokenize
from app.schemas import Category, TicketRequest
from app.service import SupportService
from app.settings import Settings

ROOT = Path(__file__).resolve().parent.parent
CITATION_RE = re.compile(r"\[(KB-\d{3})\]")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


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
    retriever = HybridRetriever(chunks)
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
        results, _ = retriever.search(
            f"{ticket.subject}\n{ticket.body}", app_settings.retrieval_top_k
        )
        retrieved_ids = list(dict.fromkeys(result.chunk.article_id for result in results))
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
            service.total_input_tokens * app_settings.cost_per_million_input_tokens_usd
            + service.total_output_tokens * app_settings.cost_per_million_output_tokens_usd
        )
        / 1_000_000
        / max(1, len(labels))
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
| Estimated model cost | ${average_cost:.8f}/ticket |

## Category precision and recall

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
{class_table}

## Error analysis

1. Category errors: {sum(category_errors.values())}; the most common was `{common_category_error}`.
   Review those examples with support agents and refine the routing rules or model instructions.
2. Urgency errors: {sum(urgency_errors.values())}; the most common was `{common_urgency_error}`.
   Define impact-based urgency examples with agents and evaluate on tickets from each tier.
3. Retrieval missed {retrieval_misses} expected article sets. Expand reviewed synonyms and compare a
   multilingual embedding retriever. The groundedness check only verifies article IDs and lexical
   overlap; it does not prove the cited text entails the claim.

The corpus and labels are synthetic, so these error counts are not production estimates. Replace
these samples with reviewed historical tickets before making production claims.

## Limits

The `local` model is a deterministic offline baseline, not a generative LLM, and reports zero
provider tokens and cost. For a provider run, set `MODEL_BACKEND`, `MODEL_API_KEY`, `MODEL_NAME`,
and token-price settings, then rerun `make eval`. OpenRouter free-model quotas may limit a full
60-ticket run, and provider latency and quality vary by model and network.
"""
    return report
