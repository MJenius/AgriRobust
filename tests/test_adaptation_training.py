"""Hermetic tests of the replay and feature cache adaptation helpers."""

import torch
from torch import nn
from torch.utils.data import Dataset

from experiments.scripts.run_domain_adaptation import _extract, _fit_preserving_head, _metrics


class ToyDataset(Dataset):
    def __init__(self):
        self.records = []

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return torch.tensor([float(index), 1.0]), index % 2, str(index)


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def extract_features(self, x):
        self.calls += 1
        return x


def test_feature_cache_scopes_record_order_and_lineage(tmp_path):
    model = ToyBackbone()
    dataset = ToyDataset()
    rows = [{"id": id_} for id_ in range(4)]
    first = _extract(model, dataset, rows, 2, "cpu", "test", tmp_path, {"model": "a"})
    assert model.calls == 2
    second = _extract(model, dataset, rows, 2, "cpu", "test", tmp_path, {"model": "a"})
    assert model.calls == 2
    assert all(torch.equal(x, y) for x, y in zip(first, second))
    _extract(model, dataset, rows, 2, "cpu", "test", tmp_path, {"model": "b"})
    assert model.calls == 4
    _extract(model, dataset, list(reversed(rows)), 2, "cpu", "test", tmp_path, {"model": "b"})
    assert model.calls == 6


def test_replay_distillation_does_not_mutate_original_head():
    torch.manual_seed(42)
    original = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2))
    state = {k: v.clone() for k, v in original.state_dict().items()}
    target = (torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 8), torch.tensor([0, 1] * 8))
    source = (torch.tensor([[2.0, 0.0], [0.0, 2.0]] * 8), torch.tensor([0, 1] * 8))
    candidate = _fit_preserving_head(original, target, target, source, source, 42, 2, 1.0)
    assert candidate is not original
    assert all(torch.equal(state[k], v) for k, v in original.state_dict().items())
    assert all(torch.isfinite(v).all() for v in candidate.state_dict().values())
    assert 0 <= _metrics(candidate, target)["macro_f1"] <= 1
