"""Evaluation harness for labeled tickets and citation support checks."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.embeddings import AzureOpenAIEmbeddingClient, EmbeddingClient
from app.language import detect_language, language_matches, normalize_language_code
from app.logging_config import request_id_context
from app.main import make_model_client, make_retriever
from app.metrics import accuracy, hit_rate_at_k, per_class_metrics
from app.models import PROMPT_VERSION, ModelClient, ModelError
from app.redaction import redact_pii
from app.retrieval import (
    HybridRetriever,
    ReciprocalRankFusionRetriever,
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
class ClaimJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    reason: str = Field(default="", max_length=500)


@dataclass
class TicketEvaluation:
    ticket_id: str
    split: str
    actual_category: str
    predicted_category: str
    actual_urgency: str
    predicted_urgency: str
    language: str
    expected_articles: list[str]
    retrieved_articles: list[str]
    expected_answerable: bool
    reply_answerable: bool
    citation_count: int = 0
    existing_citation_count: int = 0
    claim_count: int = 0
    supported_claim_count: int = 0
    evaluated_claim_count: int = 0
    not_evaluated_claim_count: int = 0
    language_checks: int = 0
    language_matches: int = 0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    fallback_count: int = 0
    content_filter_count: int = 0
    failures: list[str] = field(default_factory=list)


def _confusion_matrix(
    actual: Sequence[str], predicted: Sequence[str], classes: Sequence[str]
) -> dict[str, dict[str, int]]:
    matrix = {expected: {received: 0 for received in classes} for expected in classes}
    for expected, received in zip(actual, predicted, strict=True):
        if expected in matrix and received in matrix[expected]:
            matrix[expected][received] += 1
    return matrix


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sorted(values)[max(0, math.ceil(0.95 * len(values)) - 1)]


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


async def _judge_claim(
    client: ModelClient,
    claim: str,
    article_ids: Sequence[str],
    article_text: dict[str, str],
) -> tuple[bool | None, str, int, int]:
    if not article_ids or any(article_id not in article_text for article_id in article_ids):
        return None, "No valid cited article text was available.", 0, 0
    try:
        result = await client.complete(
            "judge",
            {
                "claim": claim,
                "cited_article_ids": list(article_ids),
                "cited_article_text": {
                    article_id: article_text[article_id] for article_id in article_ids
                },
            },
        )
        judgment = ClaimJudgment.model_validate_json(result.content)
        return judgment.supported, judgment.reason, result.input_tokens, result.output_tokens
    except (ModelError, ValidationError, ValueError, TypeError):
        return None, "Judge failed or returned an invalid schema.", 0, 0


async def run_evaluation(settings: Settings | None = None) -> str:
    configured = settings or Settings()
    if configured.model_backend != "azure_openai":
        raise ValueError("make eval requires MODEL_BACKEND=azure_openai")
    if configured.configuration_issues:
        raise ValueError(
            "Azure evaluation configuration is incomplete: "
            + ", ".join(configured.configuration_issues)
        )

    # Evaluation must exercise the provider for every ticket; never reuse response-cache entries.
    app_settings = configured.model_copy(update={"cache_ttl_seconds": 0})
    original_tickets = _read_jsonl(ROOT / "data" / "tickets.jsonl")
    original_labels = _read_jsonl(ROOT / "data" / "labels.jsonl")
    development_tickets = _read_jsonl(ROOT / "data" / "additional_dev_tickets.jsonl")
    development_labels = _read_jsonl(ROOT / "data" / "additional_dev_labels.jsonl")
    holdout_tickets = _read_jsonl(ROOT / "data" / "additional_holdout_tickets.jsonl")
    holdout_labels = _read_jsonl(ROOT / "data" / "additional_holdout_labels.jsonl")
    split_data = json.loads((ROOT / "data" / "split_ids.json").read_text(encoding="utf-8"))
    split_ids = split_data["original_60"]
    development_ids = set(split_ids["development_ids"])
    holdout_ids = set(split_ids["holdout_ids"])
    if development_ids & holdout_ids or development_ids | holdout_ids != {
        label["id"] for label in original_labels
    }:
        raise ValueError("Frozen development and holdout IDs do not partition the original labels")

    ticket_map = {ticket["id"]: ticket for ticket in original_tickets}
    ticket_map.update({ticket["id"]: ticket for ticket in development_tickets})
    ticket_map.update({ticket["id"]: ticket for ticket in holdout_tickets})
    labels_with_split = [
        (label, "development" if label["id"] in development_ids else "holdout")
        for label in original_labels
    ]
    labels_with_split.extend((label, "development") for label in development_labels)
    labels_with_split.extend((label, "holdout") for label in holdout_labels)
    expected_dev_extras = set(split_data["additional_edge_cases"]["development_ids"])
    expected_holdout_extras = set(split_data["additional_edge_cases"]["holdout_ids"])
    if expected_dev_extras != {label["id"] for label in development_labels}:
        raise ValueError("Additional development labels differ from the frozen split file")
    if expected_holdout_extras != {label["id"] for label in holdout_labels}:
        raise ValueError("Additional holdout labels differ from the frozen split file")

    chunks = load_markdown_chunks(ROOT / "kb")
    semaphore = asyncio.Semaphore(app_settings.model_max_concurrency)
    retriever = make_retriever(app_settings, chunks, semaphore=semaphore)
    await retriever.initialize()
    evaluation_top_k = max(5, app_settings.retrieval_top_k)
    model_client = make_model_client(app_settings)
    service = SupportService(model_client, retriever, app_settings, semaphore=semaphore)
    article_text: dict[str, str] = {}
    for chunk in chunks:
        article_text[chunk.article_id] = article_text.get(chunk.article_id, "") + " " + chunk.text
    known_article_ids = set(article_text)
    rows: list[TicketEvaluation] = []
    review_sample: list[dict[str, object]] = []
    judge_input_tokens = judge_output_tokens = 0
    failure_ids: dict[str, list[str]] = {}

    for label, split in labels_with_split:
        ticket = TicketRequest.model_validate(ticket_map[label["id"]])
        expected_articles = list(label["expected_article_ids"])
        started = time.perf_counter()
        request_token = request_id_context.set(f"eval-{ticket.id}")
        before_input = service.total_input_tokens
        before_output = service.total_output_tokens
        before_embedding = service.total_embedding_tokens
        before_fallbacks = service.total_fallback_events
        before_filters = service.total_content_filter_events
        try:
            triage = await service._triage_internal(ticket)
            reply = await service.reply(ticket, triage)
            retrieval_responses = []
            original_query = f"{ticket.subject}\n{ticket.body}".strip()
            for query in triage.search_queries_en:
                if isinstance(retriever, ReciprocalRankFusionRetriever):
                    retrieval_responses.append(
                        await retriever.search_queries(
                            [query], original_query, evaluation_top_k
                        )
                    )
                else:
                    retrieval_responses.append(
                        await retriever.search(query, evaluation_top_k)
                    )
            article_scores: dict[str, float] = {}
            retrieved_evidence: dict[str, list[str]] = {}
            for response in retrieval_responses:
                for result in response.results:
                    article_scores[result.chunk.article_id] = max(
                        article_scores.get(result.chunk.article_id, float("-inf")),
                        result.score,
                    )
                    retrieved_evidence.setdefault(result.chunk.article_id, []).append(
                        result.chunk.text
                    )
            retrieved_articles = sorted(
                article_scores, key=article_scores.__getitem__, reverse=True
            )

            row = TicketEvaluation(
                ticket_id=ticket.id,
                split=split,
                actual_category=str(label["category"]),
                predicted_category=triage.category.value,
                actual_urgency=str(label["urgency"]),
                predicted_urgency=triage.urgency.value,
                language=normalize_language_code(
                    str(
                        label.get("language")
                        or detect_language(f"{ticket.subject} {ticket.body}")
                    )
                ),
                expected_articles=expected_articles,
                retrieved_articles=retrieved_articles,
                expected_answerable=bool(expected_articles),
                reply_answerable=reply.answerable,
                latency_ms=(time.perf_counter() - started) * 1000,
                input_tokens=service.total_input_tokens - before_input,
                output_tokens=service.total_output_tokens - before_output,
                embedding_tokens=service.total_embedding_tokens - before_embedding,
                fallback_count=service.total_fallback_events - before_fallbacks,
                content_filter_count=service.total_content_filter_events - before_filters,
            )
            if row.actual_category != row.predicted_category:
                row.failures.append("category mismatch")
            if row.actual_urgency != row.predicted_urgency:
                row.failures.append("urgency mismatch")
            if row.expected_answerable != row.reply_answerable:
                row.failures.append("escalation correctness")
            if row.expected_answerable and not hit_rate_at_k(
                row.expected_articles, row.retrieved_articles
            ):
                row.failures.append("retrieval miss")

            reply_lines = [line.strip() for line in reply.reply.splitlines() if line.strip()]
            for line in reply_lines:
                article_ids = CITATION_RE.findall(line)
                clean_claim = CITATION_RE.sub("", line).strip()
                if clean_claim:
                    row.language_checks += 1
                    if language_matches(clean_claim, row.language):
                        row.language_matches += 1
                    else:
                        row.failures.append("reply language mismatch")
                if not reply.answerable or not clean_claim or clean_claim.endswith("?"):
                    continue

                row.claim_count += 1
                row.citation_count += len(article_ids)
                row.existing_citation_count += sum(
                    article_id in known_article_ids for article_id in article_ids
                )
                supported, reason, judge_in, judge_out = await _judge_claim(
                    model_client,
                    clean_claim,
                    article_ids,
                    {
                        article_id: "\n".join(retrieved_evidence[article_id])
                        for article_id in article_ids
                        if article_id in retrieved_evidence
                    },
                )
                row.input_tokens += judge_in
                row.output_tokens += judge_out
                judge_input_tokens += judge_in
                judge_output_tokens += judge_out
                if supported is None:
                    row.not_evaluated_claim_count += 1
                else:
                    row.evaluated_claim_count += 1
                    if supported:
                        row.supported_claim_count += 1
                    else:
                        row.failures.append("unsupported claim")
                if len(review_sample) < 15:
                    review_sample.append(
                        {
                            "ticket_id": ticket.id,
                            "split": split,
                            "claim": redact_pii(clean_claim).text,
                            "article_ids": article_ids,
                            "evidence": {
                                article_id: "\n".join(retrieved_evidence[article_id])
                                for article_id in article_ids
                                if article_id in retrieved_evidence
                            },
                            "judge_supported": supported,
                            "judge_reason": reason,
                            "judge_status": "not_evaluated" if supported is None else "evaluated",
                        }
                    )
                if not article_ids or any(
                    article_id not in known_article_ids
                    or article_id not in retrieved_evidence
                    for article_id in article_ids
                ):
                    row.failures.append("citation validation")
            if (
                row.language_checks
                and row.language_matches != row.language_checks
                and "reply language mismatch" not in row.failures
            ):
                row.failures.append("reply language mismatch")
            rows.append(row)
            for failure in set(row.failures):
                failure_ids.setdefault(failure, []).append(ticket.id)
        finally:
            request_id_context.reset(request_token)

    total_tickets = max(1, len(rows))
    index_tokens = getattr(retriever, "index_embedding_tokens", 0)
    class_names = [category.value for category in Category]

    def split_report(name: str, selected: list[TicketEvaluation]) -> str:
        actual_categories = [row.actual_category for row in selected]
        predicted_categories = [row.predicted_category for row in selected]
        actual_urgencies = [row.actual_urgency for row in selected]
        predicted_urgencies = [row.predicted_urgency for row in selected]
        class_metrics = per_class_metrics(actual_categories, predicted_categories, class_names)
        matrix = _confusion_matrix(actual_urgencies, predicted_urgencies, [
            "low", "medium", "high", "critical"
        ])
        answerable = [row for row in selected if row.expected_answerable]
        hit_rates = {
            k: sum(
                hit_rate_at_k(row.expected_articles, row.retrieved_articles[:k])
                for row in answerable
            )
            / max(1, len(answerable))
            for k in (1, 3, 5)
        }
        escalation_correct = sum(
            row.expected_answerable == row.reply_answerable for row in selected
        )
        citation_total = sum(row.citation_count for row in selected)
        existing_citations = sum(row.existing_citation_count for row in selected)
        evaluated_claims = sum(row.evaluated_claim_count for row in selected)
        supported_claims = sum(row.supported_claim_count for row in selected)
        unevaluated_claims = sum(row.not_evaluated_claim_count for row in selected)
        language_checks = sum(row.language_checks for row in selected)
        language_matches_count = sum(row.language_matches for row in selected)
        latencies = [row.latency_ms for row in selected]
        fallback_count = sum(row.fallback_count for row in selected)
        content_filter_count = sum(row.content_filter_count for row in selected)
        input_tokens = sum(row.input_tokens for row in selected)
        output_tokens = sum(row.output_tokens for row in selected)
        embedding_tokens = sum(row.embedding_tokens for row in selected) + index_tokens * (
            len(selected) / total_tickets
        )
        estimated_cost = (
            input_tokens * app_settings.effective_cost_per_million_input_tokens_usd
            + output_tokens * app_settings.effective_cost_per_million_output_tokens_usd
            + embedding_tokens * app_settings.effective_cost_per_million_embedding_tokens_usd
        ) / 1_000_000
        category_table = "\n".join(
            f"| {category} | {metrics.precision:.3f} | {metrics.recall:.3f} | {metrics.support} |"
            for category, metrics in class_metrics.items()
        )
        urgency_table = "\n".join(
            f"| {actual} | " + " | ".join(str(matrix[actual][guess]) for guess in (
                "low", "medium", "high", "critical"
            )) + " |"
            for actual in ("low", "medium", "high", "critical")
        )
        escalation_rate = escalation_correct / max(1, len(selected))
        citation_rate = existing_citations / max(1, citation_total)
        claim_support_rate = supported_claims / max(1, evaluated_claims)
        language_match_rate = language_matches_count / max(1, language_checks)
        average_latency = sum(latencies) / max(1, len(latencies))
        average_cost = estimated_cost / max(1, len(selected))
        escalation_summary = f"{escalation_correct}/{len(selected)} ({escalation_rate:.3f})"
        citation_summary = f"{existing_citations}/{citation_total} ({citation_rate:.3f})"
        claim_summary = f"{supported_claims}/{evaluated_claims} ({claim_support_rate:.3f})"
        language_summary = f"{language_matches_count}/{language_checks} ({language_match_rate:.3f})"
        return f"""### {name} ({len(selected)} tickets)

| Metric | Result |
|---|---:|
| Category accuracy | {accuracy(actual_categories, predicted_categories):.3f} |
| Urgency accuracy | {accuracy(actual_urgencies, predicted_urgencies):.3f} |
| Retrieval hit-rate@1 | {hit_rates[1]:.3f} over {len(answerable)} answerable tickets |
| Retrieval hit-rate@3 | {hit_rates[3]:.3f} over {len(answerable)} answerable tickets |
| Retrieval hit-rate@5 | {hit_rates[5]:.3f} over {len(answerable)} answerable tickets |
| Escalation correctness | {escalation_summary} |
| Citation existence rate | {citation_summary} |
| Claim support rate (Azure judge) | {claim_summary} |
| Claims not evaluated | {unevaluated_claims} |
| Reply language match | {language_summary} |
| Fallbacks / content filters | {fallback_count} / {content_filter_count} |
| Average / p95 service latency | {average_latency:.2f} / {_p95(latencies):.2f} ms |
| Chat input / output tokens (includes judge) | {input_tokens} / {output_tokens} |
| Embedding tokens (index amortized by split) | {embedding_tokens:.1f} |
| Estimated cost | ${estimated_cost:.8f} total; ${average_cost:.8f}/ticket |

#### Category precision, recall and support

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
{category_table}

#### Urgency confusion matrix (rows = expected, columns = predicted)

| Expected \\ Predicted | low | medium | high | critical |
|---|---:|---:|---:|---:|
{urgency_table}
"""

    development_rows = [row for row in rows if row.split == "development"]
    holdout_rows = [row for row in rows if row.split == "holdout"]
    development_count = len(development_rows)
    holdout_count = len(holdout_rows)
    error_rows = []
    next_steps = {
        "category mismatch": (
            "Review the ticket meaning and improve category examples in the triage prompt."
        ),
        "urgency mismatch": "Review the impact and workaround against the written urgency rubric.",
        "retrieval miss": (
            "Inspect English per-issue queries and compare the missed article ranking."
        ),
        "escalation correctness": (
            "Inspect the raw-cosine gate and answerability decision for this ticket."
        ),
        "citation validation": "Check the cited IDs against the retrieved and indexed article set.",
        "unsupported claim": "Narrow the claim to wording directly supported by the cited article.",
        "reply language mismatch": (
            "Check normalized language and claim-by-claim validation for this language."
        ),
    }
    for failure, ids in sorted(
        failure_ids.items(), key=lambda item: (-len(item[1]), item[0])
    )[:3]:
        error_rows.append(
            f"| {failure} ({len(ids)}) | {', '.join(ids)} | {next_steps[failure]} |"
        )
    top_errors = "\n".join(error_rows) or "| None observed | — | No immediate corrective action. |"
    review_path = ROOT / "eval_judged_claims.jsonl"
    review_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in review_sample),
        encoding="utf-8",
    )
    judge_errors = sum(row.not_evaluated_claim_count for row in rows)
    return f"""# Evaluation results

Run date: {datetime.now(UTC).date().isoformat()}  
Chat deployment: `{app_settings.model_name}`  
Embedding deployment: `{app_settings.embedding_deployment}`  
Judge deployment: `{app_settings.azure_judge_deployment or app_settings.model_name}`  
Prompt version: `{PROMPT_VERSION}`  
Retrieval mode: `{type(retriever).__name__}`  
Threshold: raw top cosine `>{app_settings.retrieval_confidence_threshold:.6f}`  
Runtime chunks per query: {app_settings.retrieval_top_k}  
Evaluation ranking depth: {evaluation_top_k}  
Response cache: disabled for this run  
Evaluation tickets: {len(rows)} ({development_count} development, {holdout_count} holdout)

The original 60 labels were used in earlier work. Their reported numbers are not holdout results.
This run uses the frozen split in `data/split_ids.json`; only development labels are eligible for
tuning. All repository tickets, labels, articles, and additions are synthetic.

{split_report("Development", development_rows)}

{split_report("Holdout", holdout_rows)}

{split_report("All tickets", rows)}

## Three most common failures

| Failure | Count and ticket IDs | Next step |
|---|---|---|
{top_errors}

## Judge sample and limits

The Azure judge evaluated each factual reply claim against the cited article text. Judge errors or
invalid judge schemas count as **not evaluated**, never as supported ({judge_errors} claims were
not evaluated in this run). The first {len(review_sample)} judged claims, cited IDs, evidence text,
and decisions are in [`eval_judged_claims.jsonl`](./eval_judged_claims.jsonl) for human review.
The judge can share model-family bias with the drafting model and does not replace a human audit.

Cost uses `COST_PER_MILLION_*_TOKENS_USD` or the configured reference defaults; it is an estimate,
not an Azure bill. Index embedding tokens are amortized across tickets and split sizes. Latency
covers triage and reply service work, not the additional offline evaluation judge calls. The corpus
and labels are synthetic and are not a production quality estimate.
"""
