"""Small dependency-free evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    support: int


def accuracy(actual: Sequence[str], predicted: Sequence[str]) -> float:
    if not actual or len(actual) != len(predicted):
        return 0.0
    return sum(
        expected == received for expected, received in zip(actual, predicted, strict=True)
    ) / len(actual)


def per_class_metrics(
    actual: Sequence[str], predicted: Sequence[str], classes: Sequence[str]
) -> dict[str, ClassMetrics]:
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have the same length")
    result: dict[str, ClassMetrics] = {}
    for label in classes:
        true_positive = sum(
            expected == label and received == label
            for expected, received in zip(actual, predicted, strict=True)
        )
        false_positive = sum(
            expected != label and received == label
            for expected, received in zip(actual, predicted, strict=True)
        )
        false_negative = sum(
            expected == label and received != label
            for expected, received in zip(actual, predicted, strict=True)
        )
        support = true_positive + false_negative
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = true_positive / support if support else 0.0
        result[label] = ClassMetrics(precision=precision, recall=recall, support=support)
    return result


def hit_rate_at_k(
    expected_article_ids: Sequence[str], retrieved_article_ids: Sequence[str]
) -> float:
    if not expected_article_ids:
        return 0.0
    return float(bool(set(expected_article_ids).intersection(retrieved_article_ids)))
