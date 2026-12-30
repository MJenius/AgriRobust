"""Guard against catastrophic forgetting during target-domain adaptation."""

import pytest

from agrirobust.evaluation.domain_selection import select_domain_candidate


def test_guard_rejects_target_winner_with_source_regression():
    target = {"original": 0.18, "target_only": 0.57, "replayed": 0.41}
    source = {"original": 0.99, "target_only": 0.55, "replayed": 0.96}
    assert select_domain_candidate(target, source, 0.05) == "replayed"


def test_guard_falls_back_to_original():
    assert (
        select_domain_candidate(
            {"original": 0.18, "adapted": 0.6}, {"original": 0.98, "adapted": 0.8}
        )
        == "original"
    )


def test_guard_fails_closed_on_missing_source_metric():
    with pytest.raises(ValueError, match="same candidates"):
        select_domain_candidate({"original": 0.18, "adapted": 0.6}, {"original": 0.98})
