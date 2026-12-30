"""Evaluate supervised PlantDoc adaptation; never mix with historical zero-shot scores."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from agrirobust.config import get_project_root
from agrirobust.data.dataset import (
    ManifestImageDataset,
    PlantDocCropsDataset,
    get_canonical_class_mapping,
)
from agrirobust.data.domain_split import split_plantdoc
from agrirobust.data.transforms import get_eval_transforms
from agrirobust.evaluation.domain_selection import select_domain_candidate
from agrirobust.models.student import build_student_model
from agrirobust.training.train_student import set_seed


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stratified_subset(records, per_class, rng):
    subset = []
    for label in sorted({record["canonical_label"] for record in records}):
        group = [record for record in records if record["canonical_label"] == label]
        indices = rng.permutation(len(group))[:per_class]
        subset.extend(group[i] for i in indices)
    return subset


def _extract(model, dataset, records, batch_size, device, name, cache_dir=None, lineage=None):
    dataset.records = records
    cache_path = None
    if cache_dir is not None:
        key = hashlib.sha256(
            json.dumps(
                {
                    "records": records,
                    "lineage": lineage,
                    "device": device,
                    "torch_version": str(torch.__version__),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{key}.pt"
        if cache_path.exists():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            x, y = cached["features"], cached["labels"]
            if (
                cached["key"] != key
                or x.ndim != 2
                or y.ndim != 1
                or len(x) != len(records)
                or len(y) != len(records)
                or not torch.isfinite(x).all()
                or (y < 0).any()
            ):
                raise ValueError("Feature cache identity mismatch")
            print(f"{name}: loaded {len(records)} lineage-matched cached features", flush=True)
            return x, y
    features, labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    with torch.no_grad():
        for index, (images, targets, _) in enumerate(loader):
            features.append(model.extract_features(images.to(device)).cpu())
            labels.append(targets)
            if (index + 1) % 20 == 0 or index + 1 == len(loader):
                print(f"{name}: {index + 1}/{len(loader)} batches", flush=True)
    x, y = torch.cat(features), torch.cat(labels)
    if (y < 0).any():
        raise ValueError(f"{name} contains unmapped canonical labels")
    if cache_path is not None:
        temp_path = cache_path.with_suffix(".tmp")
        torch.save({"key": key, "features": x, "labels": y}, temp_path)
        temp_path.replace(cache_path)
    return x, y


def _metrics(head, data):
    head.eval()
    x, y = data
    with torch.no_grad():
        pred = head(x).argmax(dim=1).numpy()
    actual = y.numpy()
    return {
        "samples": len(y),
        "accuracy": float(accuracy_score(actual, pred)),
        "macro_f1": float(f1_score(actual, pred, average="macro", zero_division=0)),
    }


def _fit_head(original, train, val, source, weighted, seed, epochs):
    set_seed(seed)
    head = copy.deepcopy(original).cpu()
    x, y = train
    if source is not None:
        x = torch.cat((x, source[0]))
        y = torch.cat((y, source[1]))
    counts = torch.bincount(y, minlength=head[-1].out_features).float()
    weights = counts.clamp_min(1).rsqrt() if weighted else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_score, best_state = -1.0, None
    for _ in range(epochs):
        head.train()
        for features, labels in loader:
            optimizer.zero_grad()
            loss = criterion(head(features), labels)
            loss.backward()
            optimizer.step()
        score = _metrics(head, val)["macro_f1"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head


def _fit_preserving_head(original, train, val, source, source_val, seed, epochs, source_weight):
    """Balance target supervision with replay and original-head distillation."""
    set_seed(seed)
    head = copy.deepcopy(original).cpu()
    teacher = copy.deepcopy(original).cpu().eval()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    x, y = train
    sx, sy = source
    temperature = 2.0
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True, generator=generator)
    with torch.no_grad():
        source_teacher = torch.softmax(teacher(sx) / temperature, dim=1)
    best_score, best_state = -1.0, None
    # Select epochs by two-domain validation harmonic mean; the hard guard applies next.
    for _ in range(epochs):
        head.train()
        for target_x, target_y in loader:
            indices = torch.randint(len(sy), (len(target_y),), generator=generator)
            source_logits = head(sx[indices])
            source_loss = criterion(source_logits, sy[indices])
            distillation = (
                torch.nn.functional.kl_div(
                    torch.log_softmax(source_logits / temperature, dim=1),
                    source_teacher[indices],
                    reduction="batchmean",
                )
                * temperature**2
            )
            loss = criterion(head(target_x), target_y) + source_weight * (
                source_loss + distillation
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        target_score = _metrics(head, val)["macro_f1"]
        source_score = _metrics(head, source_val)["macro_f1"]
        score = 2 * target_score * source_score / max(target_score + source_score, 1e-12)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head


def run(
    seed,
    batch_size,
    threads,
    epochs,
    device,
    source_replay_per_class,
    max_source_val_f1_drop=None,
    cache_features=False,
    replay_distillation=False,
):
    if min(batch_size, threads, epochs, source_replay_per_class) < 1:
        raise ValueError("Batch size, threads, epochs, and replay count must be positive")
    set_seed(seed)
    torch.set_num_threads(threads)
    root = get_project_root()
    manifests = root / "data" / "manifests"
    target_path = manifests / "plantdoc_crops_manifest.json"
    source_path = manifests / "plantvillage_manifest.json"
    target_records = json.loads(target_path.read_text(encoding="utf-8"))["records"]
    source_records = json.loads(source_path.read_text(encoding="utf-8"))["records"]
    split = split_plantdoc(target_records, seed)
    class_to_idx, _ = get_canonical_class_mapping()
    checkpoint = root / "experiments/checkpoints/P04_student_kd_response_plantvillage_s42.pt"
    if replay_distillation and max_source_val_f1_drop is None:
        raise ValueError("Replay distillation requires a validation retention guard")
    lineage = {
        "checkpoint": _sha(checkpoint),
        "plantdoc": _sha(target_path),
        "plantvillage": _sha(source_path),
        "preprocessing": "agrirobust_eval_224_v1",
    }
    cache = root / "data/processed/features/domain_adaptation" if cache_features else None
    model = build_student_model(num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    original = copy.deepcopy(model.classifier).cpu().eval()
    transform = get_eval_transforms()
    target_ds = PlantDocCropsDataset(target_path, transform, class_to_idx)
    source_ds = ManifestImageDataset(source_path, transform=transform, class_to_idx=class_to_idx)
    rng = np.random.default_rng(seed)
    source_train = _stratified_subset(
        [r for r in source_records if r["split"] == "train"], source_replay_per_class, rng
    )
    source_test = _stratified_subset([r for r in source_records if r["split"] == "test"], 20, rng)

    def extract(dataset, records, name):
        return _extract(model, dataset, records, batch_size, device, name, cache, lineage)

    train = extract(target_ds, split["train"], "PlantDoc train")
    val = extract(target_ds, split["val"], "PlantDoc validation")
    replay = extract(source_ds, source_train, "PlantVillage replay")
    # Candidate fitting and selection never use either test partition.
    candidates = {"original": original}
    for name, use_replay, weighted in [
        ("target_balanced", False, True),
        ("target_unweighted", False, False),
        ("target_balanced_with_source_replay", True, True),
    ]:
        candidates[name] = _fit_head(
            original, train, val, replay if use_replay else None, weighted, seed, epochs
        )
    validation = {name: _metrics(head, val) for name, head in candidates.items()}
    source_validation = None
    if max_source_val_f1_drop is not None:
        source_val_records = _stratified_subset(
            [r for r in source_records if r["split"] == "val"], 20, rng
        )
        source_val = extract(source_ds, source_val_records, "PlantVillage validation")
        if replay_distillation:
            for weight in (0.5, 1.0, 2.0):
                candidates[f"replay_distillation_{weight:g}"] = _fit_preserving_head(
                    original, train, val, replay, source_val, seed, epochs, weight
                )
        # Single-head weight interpolation preserves the same inference architecture.
        for name, head in list(candidates.items()):
            if name == "original":
                continue
            for alpha in (0.25, 0.5, 0.75):
                blended = copy.deepcopy(original)
                blended.load_state_dict(
                    {
                        key: value.lerp(head.state_dict()[key], alpha)
                        for key, value in original.state_dict().items()
                    }
                )
                candidates[f"{name}_blend_{alpha}"] = blended
        validation = {name: _metrics(head, val) for name, head in candidates.items()}
        source_validation = {name: _metrics(head, source_val) for name, head in candidates.items()}
        selected = select_domain_candidate(
            {name: score["macro_f1"] for name, score in validation.items()},
            {name: score["macro_f1"] for name, score in source_validation.items()},
            max_source_val_f1_drop,
        )
    else:
        selected = max(validation, key=lambda name: validation[name]["macro_f1"])
    print("Selected on validation:", selected, validation, flush=True)
    # Reserved test splits are not used until after candidate selection.
    test = extract(target_ds, split["test"], "PlantDoc official test")
    source_holdout = extract(source_ds, source_test, "PlantVillage test sample")
    results = {
        "protocol": "supervised_frozen_student_head_adaptation_not_zero_shot",
        "seed": seed,
        "epochs": epochs,
        "source_replay_per_class": source_replay_per_class,
        "max_source_val_f1_drop": max_source_val_f1_drop,
        "replay_distillation": replay_distillation,
        "cached_features_allowed": cache_features,
        "selection": (
            "PlantDoc validation macro-F1 with PlantVillage validation retention guard"
            if max_source_val_f1_drop is not None
            else "PlantDoc official train grouped validation macro-F1"
        ),
        "selected": selected,
        "manifest_sha256": {"plantdoc": _sha(target_path), "plantvillage": _sha(source_path)},
        "base_checkpoint_sha256": _sha(checkpoint),
        "partition_counts": {key: len(split[key]) for key in ("train", "val", "test")},
        "excluded_test_overlap": split["excluded_test_overlap"],
        "excluded_missing_hash": split["excluded_missing_hash"],
        "excluded_val_overlap": split["excluded_val_overlap"],
        "validation": validation,
        "source_validation": source_validation,
        "plantdoc_official_test": {
            "original": _metrics(original, test),
            "selected": _metrics(candidates[selected], test),
        },
        "plantvillage_test_sample": {
            "original": _metrics(original, source_holdout),
            "selected": _metrics(candidates[selected], source_holdout),
        },
        "limitations": [
            "Target-domain labels used for training; not comparable to zero-shot PlantDoc score.",
            "Original PlantDoc test partition was included in historical zero-shot evaluation.",
            "Exact hashes and filenames checked; perceptual near-duplicates are not ruled out.",
            "PlantVillage test is a stratified sample, not full clean test.",
            "No Android export or field validation performed.",
        ],
    }
    output = root / "experiments/runs/P10_supervised_domain_adaptation"
    if max_source_val_f1_drop is not None:
        output = output / f"source_guard_{max_source_val_f1_drop:g}"
    if replay_distillation:
        output = output / "replay_distillation"
    output.mkdir(parents=True, exist_ok=True)
    model.classifier = candidates[selected].to(device)
    adapted_path = output / f"candidate_s{seed}.pt"
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, adapted_path)
    results["candidate_sha256"] = _sha(adapted_path)
    (output / f"metrics_s{seed}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source-replay-per-class", type=int, default=40)
    parser.add_argument(
        "--max-source-val-f1-drop",
        type=float,
        help="Optional source validation guard in absolute F1 (e.g. 0.05)",
    )
    parser.add_argument(
        "--cache-features",
        action="store_true",
        help="Reuse feature caches keyed by ordered manifest and model lineage",
    )
    parser.add_argument(
        "--replay-distillation",
        action="store_true",
        help="Add source-preserving replay/KL candidates (requires guard)",
    )
    run(**vars(parser.parse_args()))
