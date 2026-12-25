import numpy as np
import pytest
import torch

from src.augment import (
    ARMS,
    IMAGENET_MEAN,
    STRENGTHS,
    build_condition,
    build_train_transform,
    list_conditions,
    precompute_crops,
    resolve_aug,
)


@pytest.fixture
def x():
    rng = np.random.default_rng(0)
    hwc = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    return torch.from_numpy(hwc.transpose(2, 0, 1).copy())


@pytest.fixture
def gradient():
    col = torch.arange(256, dtype=torch.uint8).view(1, 1, 256).expand(3, 256, 256)
    return col.contiguous()


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("strength", STRENGTHS)
def test_every_arm_shape_dtype_range(arm, strength, x):
    y = build_train_transform(arm, strength)(x)
    assert y.shape == (3, 224, 224)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    # range only; brightness legitimately shifts the mean
    assert y.min() > -3.0 and y.max() < 3.0


def test_none_is_deterministic(x):
    tf = build_train_transform("none")
    assert torch.equal(tf(x), tf(x))


def test_all_is_stochastic(x):
    tf = build_train_transform("all")
    tf(x)
    outs = torch.stack([tf(x) for _ in range(8)])
    assert not all(torch.equal(outs[0], o) for o in outs[1:])


def test_hflip_reverses_a_gradient(gradient):
    clean = build_condition("clean", normalize=False)(gradient)
    flip = build_condition("hflip", normalize=False)(gradient)
    assert clean[:, :, 0].mean() < clean[:, :, -1].mean()
    assert flip[:, :, 0].mean() > flip[:, :, -1].mean()


def test_crop_params_deterministic_and_valid():
    a = precompute_crops(20, (0.5, 0.7), (0.8, 1.25), 777)
    b = precompute_crops(20, (0.5, 0.7), (0.8, 1.25), 777)
    assert torch.equal(a, b)
    assert a.shape == (20, 4)
    top, left, h, w = a.t().tolist()
    assert all(0 <= t and t + hh <= 256 for t, hh in zip(top, h))
    assert all(0 <= l and l + ww <= 256 for l, ww in zip(left, w))


def test_conditions_all_present_and_shaped(x):
    conds = list_conditions()
    assert conds == (
        "clean",
        "hflip",
        "crop_matched",
        "crop_strong",
        "bright_matched",
        "bright_strong",
        "dark_strong",
        "blur",
        "combined",
    )
    crops = precompute_crops(1, (0.5, 0.7), (0.8, 1.25), 777)
    for c in conds:
        y = build_condition(c, crops, 0)(x)
        assert y.shape == (3, 224, 224)
        assert torch.isfinite(y).all()


def test_brightness_ordering(x):
    def lum(c):
        return build_condition(c, normalize=False)(x).mean().item()

    assert lum("clean") < lum("bright_matched") < lum("bright_strong")
    assert lum("dark_strong") < lum("clean")


def test_blur_reduces_high_frequency(x):
    def roughness(c):
        y = build_condition(c, normalize=False)(x).float()
        return (y[:, 1:, :] - y[:, :-1, :]).abs().mean().item()

    assert roughness("blur") < roughness("clean")


def test_condition_crops_shared_between_instances(fake_cache):
    from src.augment import ConditionDataset

    idx = np.flatnonzero(fake_cache.is_test)
    a = ConditionDataset(fake_cache, idx, "crop_strong")
    b = ConditionDataset(fake_cache, idx, "crop_strong")
    x1, _ = a[0]
    x2, _ = b[0]
    assert torch.equal(x1, x2)
    assert torch.equal(a.crops, b.crops)


def test_normalization_matches_imagenet_stats(x):
    y = build_condition("clean")(x)
    raw = build_condition("clean", normalize=False)(x)
    expected = (raw - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)
    assert torch.allclose(y, expected, atol=1e-4)


def test_resolve_aug_names():
    assert resolve_aug("none") == ("none", "medium")
    assert resolve_aug("flip+crop") == ("flip+crop", "medium")
    assert resolve_aug("all-mild") == ("all", "mild")
    assert resolve_aug("all-strong") == ("all", "strong")
