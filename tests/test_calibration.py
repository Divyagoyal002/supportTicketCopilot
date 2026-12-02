from app.calibrate_threshold import select_threshold


def test_threshold_is_selected_from_development_unanswerables_only() -> None:
    development_scores = [
        ("dev-answerable-high", 0.48, True, "en"),
        ("dev-answerable-tie", 0.19, True, "es"),
        ("dev-unanswerable-a", 0.11, False, "en"),
        ("dev-unanswerable-b", 0.19, False, "en"),
    ]

    threshold, false_answers, false_escalations = select_threshold(development_scores)

    assert threshold == 0.19
    assert false_answers == 0
    assert false_escalations == 1
