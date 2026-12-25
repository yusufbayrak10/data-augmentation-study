import numpy as np
import pytest
import torch

from src.augment import list_conditions
from src.evaluate import compute_metrics, evaluate_conditions
from src.models import build_model


def test_perfect_predictions():
    m = compute_metrics([0, 1, 2, 3], [0, 1, 2, 3])
    assert m == {"acc": 1.0, "macro_f1": 1.0, "n": 4}


def test_half_accuracy_and_macro_f1():
    m = compute_metrics([0, 0], [0, 1])
    assert m["acc"] == 0.5
    assert m["macro_f1"] == pytest.approx(1 / 3)
    assert m["n"] == 2


def test_all_wrong():
    m = compute_metrics([0, 0, 0], [1, 1, 1])
    assert m["acc"] == 0.0
    assert m["macro_f1"] == 0.0


def test_evaluate_conditions_keys_and_fields(fake_cache):
    test_idx = np.flatnonzero(fake_cache.is_test)
    model = build_model("smallcnn", num_classes=5, pretrained=False)
    out = evaluate_conditions(
        model,
        fake_cache,
        test_idx,
        torch.device("cpu"),
        batch_size=8,
        num_workers=0,
    )
    assert tuple(out.keys()) == list_conditions()
    for metrics in out.values():
        assert set(metrics) == {"acc", "macro_f1", "n"}
        assert metrics["n"] == len(test_idx)
        assert 0.0 <= metrics["acc"] <= 1.0


def test_evaluate_conditions_is_deterministic(fake_cache):
    test_idx = np.flatnonzero(fake_cache.is_test)
    model = build_model("smallcnn", num_classes=5, pretrained=False)
    a = evaluate_conditions(
        model, fake_cache, test_idx, torch.device("cpu"), batch_size=8, num_workers=0
    )
    b = evaluate_conditions(
        model, fake_cache, test_idx, torch.device("cpu"), batch_size=8, num_workers=0
    )
    assert a == b
