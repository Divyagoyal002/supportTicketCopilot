"""Choose a raw-cosine retrieval threshold using development data only."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from app.embeddings import AzureOpenAIEmbeddingClient
from app.language import detect_language
from app.main import make_model_client, make_retriever
from app.retrieval import Chunk, ReciprocalRankFusionRetriever, load_markdown_chunks
from app.schemas import TicketRequest
from app.service import SupportService
from app.settings import Settings

ROOT = Path(__file__).resolve().parent.parent


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def select_threshold(scores: list[tuple[str, float, bool, str]]) -> tuple[float, int, int]:
    """Return the lowest threshold that excludes every development unanswerable.

    The runtime escalates at scores less than or equal to the threshold. This
    makes the selected cutoff safe for an unanswerable case tied at its score.
    """
    negative_scores = [score for _, score, answerable, _ in scores if not answerable]
    threshold = max(negative_scores, default=0.0)
    false_answers = sum(
        not answerable and score > threshold
        for _, score, answerable, _ in scores
    )
    false_escalations = sum(
        answerable and score <= threshold
        for _, score, answerable, _ in scores
    )
    return threshold, false_answers, false_escalations


def sweep_thresholds(
    scores: list[tuple[str, float, bool, str]],
) -> list[tuple[float, int, int]]:
    """Measure false answers and escalations at development negative-score cutoffs."""
    candidates = sorted(
        {0.0, *(score for _, score, answerable, _ in scores if not answerable)}
    )
    return [
        (
            threshold,
            sum(not answerable and score > threshold for _, score, answerable, _ in scores),
            sum(answerable and score <= threshold for _, score, answerable, _ in scores),
        )
        for threshold in candidates
    ]


async def calibrate_threshold(settings: Settings | None = None) -> str:
    app_settings = settings or Settings()
    if app_settings.configuration_issues:
        raise ValueError(
            "Azure runtime configuration is incomplete: "
            + ", ".join(app_settings.configuration_issues)
        )

    split = json.loads((ROOT / "data" / "split_ids.json").read_text(encoding="utf-8"))
    dev_ids = set(split["original_60"]["development_ids"])
    dev_ids.update(split["additional_edge_cases"]["development_ids"])
    tickets = {
        row["id"]: row
        for row in [
            *_read_jsonl(ROOT / "data" / "tickets.jsonl"),
            *_read_jsonl(ROOT / "data" / "additional_dev_tickets.jsonl"),
        ]
    }
    labels = {
        row["id"]: row
        for row in [
            *_read_jsonl(ROOT / "data" / "labels.jsonl"),
            *_read_jsonl(ROOT / "data" / "additional_dev_labels.jsonl"),
        ]
    }
    missing = dev_ids - tickets.keys() | (dev_ids - labels.keys())
    if missing:
        raise ValueError(f"Development split references missing records: {len(missing)}")

    chunks: list[Chunk] = load_markdown_chunks(ROOT / "kb")
    semaphore = asyncio.Semaphore(app_settings.model_max_concurrency)
    embedding_client = AzureOpenAIEmbeddingClient(app_settings, semaphore=semaphore)
    retriever = make_retriever(app_settings, chunks, embedding_client, semaphore)
    if not isinstance(retriever, ReciprocalRankFusionRetriever):
        raise ValueError("Threshold calibration requires hybrid Azure retrieval")
    await retriever.initialize()
    service = SupportService(
        make_model_client(app_settings), retriever, app_settings, semaphore=semaphore
    )

    rows: list[tuple[str, float, bool, str]] = []
    for ticket_id in sorted(dev_ids):
        ticket = TicketRequest.model_validate(tickets[ticket_id])
        triage = await service._triage_internal(ticket)
        if not triage.search_queries_en:
            score = 0.0
        else:
            issue_scores = [
                await retriever.search_queries(
                    [query],
                    f"{ticket.subject}\n{ticket.body}".strip(),
                    app_settings.retrieval_top_k,
                )
                for query in triage.search_queries_en
            ]
            # Runtime requires every issue to clear the gate.
            score = min((result.confidence for result in issue_scores), default=0.0)
        label = labels[ticket_id]
        language = label.get("language") or detect_language(
            f"{ticket.subject} {ticket.body}"
        )
        rows.append((ticket_id, score, bool(label["expected_article_ids"]), language))

    threshold, false_answers, false_escalations = select_threshold(rows)
    sweep_rows = "\n".join(
        f"| {candidate:.6f} | {candidate_false_answers} | {candidate_false_escalations} |"
        for candidate, candidate_false_answers, candidate_false_escalations in sweep_thresholds(
            rows
        )
    )
    language_scores: dict[str, list[float]] = defaultdict(list)
    for _, score, answerable, language in rows:
        if answerable:
            language_scores[language].append(score)
    language_rows = "\n".join(
        f"| {language} | {len(scores)} | {sum(scores) / len(scores):.4f} | "
        f"{sum(score <= threshold for score in scores)} |"
        for language, scores in sorted(language_scores.items())
    )
    score_rows = "\n".join(
        f"| {ticket_id} | {'yes' if answerable else 'no'} | {language} | {score:.4f} |"
        for ticket_id, score, answerable, language in rows
    )
    report = f"""# Development retrieval threshold calibration

Date: {date.today().isoformat()}  
Embedding deployment: `{app_settings.embedding_deployment}`  
Chat deployment: `{app_settings.model_name}`  
Split: frozen development IDs from `data/split_ids.json` only ({len(rows)} tickets)  
Threshold metric: maximum raw cosine across dense query variants for each issue; ticket score is
the minimum issue score because runtime requires every issue to clear the gate. The threshold is
selected as the largest unanswerable development score, and runtime escalates when score is less
than or equal to it.

Recommended threshold: **{threshold:.6f}**  
False answers on development: **{false_answers}**  
False escalations on answerable development tickets: **{false_escalations}**

| Raw cosine threshold | False answers | False escalations |
|---:|---:|---:|
{sweep_rows}

| Language | Answerable tickets | Mean score | Escalated at threshold |
|---|---:|---:|---:|
{language_rows}

| Ticket | Has expected article | Language | Raw cosine score |
|---|---|---|---:|
{score_rows}

This calibration measures separation only on synthetic development examples. It is not an
independent estimate of production error. Holdout IDs were not loaded or scored.
"""
    output = ROOT / "retrieval_calibration.md"
    output.write_text(report, encoding="utf-8")
    return report


async def main() -> None:
    report = await calibrate_threshold()
    print(report)
    print("Wrote retrieval_calibration.md")


if __name__ == "__main__":
    asyncio.run(main())
