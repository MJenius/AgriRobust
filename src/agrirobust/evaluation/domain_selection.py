"""Validation-only selection with a source-retention guard."""


def select_domain_candidate(
    target_f1: dict[str, float],
    source_f1: dict[str, float],
    max_source_drop: float = 0.05,
) -> str:
    """Maximize target F1 among candidates preserving source validation quality."""
    if not 0 <= max_source_drop <= 1:
        raise ValueError("max_source_drop must be a fraction in [0, 1]")
    if target_f1.keys() != source_f1.keys() or "original" not in source_f1:
        raise ValueError("Both domains must score the same candidates, including original")
    if any(not 0 <= value <= 1 for value in (*target_f1.values(), *source_f1.values())):
        raise ValueError("Validation scores must be finite fractions in [0, 1]")
    floor = source_f1["original"] - max_source_drop
    eligible = [name for name in target_f1 if source_f1[name] >= floor]
    return max(eligible, key=lambda name: (target_f1[name], source_f1[name]))
