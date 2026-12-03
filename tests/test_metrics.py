from app.evaluation import _confusion_matrix, _p95, groundedness_check
from app.metrics import accuracy, hit_rate_at_k, per_class_metrics


def test_accuracy_and_per_class_precision_recall() -> None:
    actual = ["billing", "billing", "bug"]
    predicted = ["billing", "bug", "bug"]

    assert accuracy(actual, predicted) == 2 / 3
    metrics = per_class_metrics(actual, predicted, ["billing", "bug"])
    assert metrics["billing"].precision == 1.0
    assert metrics["billing"].recall == 0.5
    assert metrics["bug"].precision == 0.5
    assert metrics["bug"].recall == 1.0


def test_retrieval_hit_rate_uses_any_expected_article() -> None:
    assert hit_rate_at_k(["KB-001", "KB-002"], ["KB-003", "KB-002"]) == 1.0
    assert hit_rate_at_k(["KB-001"], ["KB-003"]) == 0.0


def test_groundedness_check_requires_existing_citation_and_overlap() -> None:
    article_text = {"KB-001": "Invoices are available in Billing after a successful payment."}

    assert groundedness_check("Invoices are available in Billing [KB-001]", article_text) == (1, 1)
    assert groundedness_check("Refunds are already approved [KB-001]", article_text) == (0, 1)
    assert groundedness_check("Invoices are available", article_text) == (0, 1)


def test_evaluation_confusion_matrix_and_nearest_rank_p95() -> None:
    assert _confusion_matrix(
        ["low", "high", "low"], ["low", "low", "high"], ["low", "high"]
    ) == {"low": {"low": 1, "high": 1}, "high": {"low": 1, "high": 0}}
    assert _p95([10.0, 20.0, 30.0, 40.0]) == 40.0


def test_frozen_original_split_is_complete_and_disjoint() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    split = json.loads((root / "data" / "split_ids.json").read_text(encoding="utf-8"))
    development = set(split["original_60"]["development_ids"])
    holdout = set(split["original_60"]["holdout_ids"])
    labels = {
        json.loads(line)["id"]
        for line in (root / "data" / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    }

    assert len(development) == len(holdout) == 30
    assert development.isdisjoint(holdout)
    assert development | holdout == labels
