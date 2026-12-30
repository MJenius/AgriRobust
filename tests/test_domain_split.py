"""Regression tests for the separate supervised target-domain protocol."""

import pytest

from agrirobust.data.domain_split import split_plantdoc


def _record(split, name, crop_hash):
    return {
        "source_image_path": f"{split}/{name}.jpg",
        "crop_sha256": crop_hash,
        "original_od_split": split,
    }


def test_groups_and_exact_crop_duplicates_never_cross_partitions():
    rows = [_record("train", f"photo{i}", f"{i}-{j}") for i in range(30) for j in range(2)]
    rows.extend(
        [
            _record("test", "reserved", "test"),
            _record("train", "reserved", "different-crop"),
            _record("train", "duplicate_test", "test"),
            _record("train", "duplicate_test", "sibling-crop"),
            _record("train", "duplicate_a", "shared"),
            _record("train", "duplicate_b", "shared"),
        ]
    )
    split = split_plantdoc(rows, seed=11)
    assert split == split_plantdoc(rows, seed=11)
    assert split["test"] == [_record("test", "reserved", "test")]
    assert split["excluded_test_overlap"] == 3
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        for key in ("crop_sha256", "source_image_path"):
            assert not {r[key] for r in split[left]} & {r[key] for r in split[right]}


def test_split_requires_explicit_official_partition():
    with pytest.raises(ValueError, match="official"):
        split_plantdoc([_record("unknown", "example", "hash")])


def test_split_rejects_missing_crop_identity():
    rows = [_record("test", "reserved", None), _record("train", "train", "hash")]
    with pytest.raises(ValueError, match="SHA-256"):
        split_plantdoc(rows)


def test_missing_train_hash_quarantines_whole_photo():
    rows = [_record("train", f"photo{i}", str(i)) for i in range(10)]
    rows += [
        _record("test", "reserved", "test"),
        _record("train", "unverified", None),
        _record("train", "unverified", "hash"),
    ]
    split = split_plantdoc(rows)
    assert split["excluded_missing_hash"] == 2
    assert all("unverified" not in r["source_image_path"] for r in split["train"] + split["val"])
