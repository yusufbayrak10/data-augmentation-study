import numpy as np
import torch
from torch import nn

from src.bn_recalibrate import recalibrate_and_eval
from src.gradcam import augmentation_sample_grid, gradcam_grid
from src.models import build_model


def test_recalibration_updates_bn_statistics(fake_cache):
    train_idx = np.flatnonzero(~fake_cache.is_test)[:24]
    test_idx = np.flatnonzero(fake_cache.is_test)
    model = build_model("smallcnn", num_classes=5, pretrained=False)
    bn = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)][0]
    before_mean = bn.running_mean.clone()
    out = recalibrate_and_eval(
        model,
        fake_cache,
        train_idx,
        test_idx,
        torch.device("cpu"),
        batches=2,
        batch_size=8,
    )
    assert set(out) == {"before", "after"}
    assert 0.0 <= out["before"]["acc"] <= 1.0
    assert not torch.allclose(before_mean, bn.running_mean)
    assert bn.momentum is None


def test_gradcam_grid_writes_image(fake_cache, tmp_path):
    model = build_model("resnet18", num_classes=5, pretrained=False)
    model._short_name = "resnet18"
    idx = np.flatnonzero(fake_cache.is_test)[:2]
    p = gradcam_grid(
        model,
        fake_cache,
        idx,
        tmp_path / "cam.png",
        torch.device("cpu"),
        n=2,
    )
    assert p.exists() and p.stat().st_size > 1000


def test_augmentation_sample_grid_writes_image(fake_cache, tmp_path):
    p = augmentation_sample_grid(fake_cache, 0, tmp_path / "aug.png")
    assert p.exists() and p.stat().st_size > 1000
