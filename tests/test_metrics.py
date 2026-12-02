from app.evaluation import groundedness_check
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
