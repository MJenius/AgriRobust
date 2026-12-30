"""Leakage-aware PlantDoc adaptation protocol (separate from zero-shot evaluation)."""

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit


def _source(record: dict) -> str:
    # Original OD train/test folders can contain the same photograph name.
    return Path(record["source_image_path"]).name.casefold()


def _hash(record: dict) -> str:
    value = record.get("crop_sha256")
    if not value:
        raise ValueError("Every crop must have a SHA-256 identifier")
    return value


def split_plantdoc(records: list[dict], seed: int = 42) -> dict:
    """Reserve official test crops; split training photos by group for validation.

    Exclude train/validation crops overlapping the test by exact crop hash or
    source filename. Also remove training overlaps with validation. This does
    not detect visually similar or re-encoded photographs.
    """
    if any(r.get("original_od_split") not in {"train", "test"} for r in records):
        raise ValueError("PlantDoc records require official OD train/test split")
    test = [r for r in records if r["original_od_split"] == "test"]
    development = [r for r in records if r["original_od_split"] == "train"]
    if not test or not development:
        raise ValueError("Both official splits must be present")
    test_names = {_source(r) for r in test}
    test_hashes = {_hash(r) for r in test}
    # Two historical train crops in the supplied manifest failed hashing.
    # Quarantine their entire photograph groups rather than trusting identity.
    missing = {_source(r) for r in development if not r.get("crop_sha256")}
    development_verified = [r for r in development if _source(r) not in missing]
    excluded = {
        _source(r)
        for r in development_verified
        if _source(r) in test_names or _hash(r) in test_hashes
    }
    clean_dev = [r for r in development_verified if _source(r) not in excluded]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    groups = [_source(r) for r in clean_dev]
    train_i, val_i = next(splitter.split(clean_dev, groups=groups))
    train = [clean_dev[i] for i in train_i]
    val = [clean_dev[i] for i in val_i]
    val_hashes = {_hash(r) for r in val}
    val_overlap = {_source(r) for r in train if _hash(r) in val_hashes}
    train = [r for r in train if _source(r) not in val_overlap]
    result = {"train": train, "val": val, "test": test}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        for key in (_source, _hash):
            if {key(r) for r in result[first]} & {key(r) for r in result[second]}:
                raise AssertionError(f"{first}/{second} overlap")
    if not all(result.values()):
        raise ValueError("All adaptation partitions must be nonempty")
    result["excluded_missing_hash"] = len(development) - len(development_verified)
    result["excluded_test_overlap"] = len(development_verified) - len(clean_dev)
    result["excluded_val_overlap"] = len(train_i) - len(train)
    return result
