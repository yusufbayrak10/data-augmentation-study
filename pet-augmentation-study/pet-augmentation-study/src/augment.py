"""Label-preserving augmentation arms and deterministic test conditions.

Every transform maps an HWC uint8 tensor (256x256) to a normalized float32
CHW tensor (3x224x224). All arms share the same base pipeline, so `crop` is a
one-factor change rather than a different preprocessing stack.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIZE = 224
CACHE = 256

ARMS = ("none", "flip", "crop", "bright", "flip+crop", "all")
STRENGTHS = ("mild", "medium", "strong")

STRENGTH_PARAMS = {
    "mild": {"scale": (0.80, 1.0), "brightness": 0.15},
    "medium": {"scale": (0.65, 1.0), "brightness": 0.30},
    "strong": {"scale": (0.45, 1.0), "brightness": 0.50},
}

CONDITIONS = (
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

CONDITION_CROPS = {
    "crop_matched": {"scale": (0.8, 1.0), "ratio": (0.9, 1.11)},
    "crop_strong": {"scale": (0.5, 0.7), "ratio": (0.8, 1.25)},
    "combined": {"scale": (0.5, 0.7), "ratio": (0.8, 1.25)},
}


def list_conditions() -> tuple[str, ...]:
    return CONDITIONS


def resolve_aug(name: str) -> tuple[str, str]:
    """Map a grid name like `all-strong` to (arm, strength)."""
    if name.endswith("-mild"):
        return name[: -len("-mild")], "mild"
    if name.endswith("-strong"):
        return name[: -len("-strong")], "strong"
    return name, "medium"


def _finish(ops: list, normalize: bool) -> T.Compose:
    tail = [T.ToDtype(torch.float32, scale=True)]
    if normalize:
        tail.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(ops + tail)


class _FixedCrop:
    """Deterministic RandomResizedCrop replacement for evaluation."""

    def __init__(self, top: int, left: int, height: int, width: int, size: int = SIZE):
        self.top, self.left, self.height, self.width, self.size = (
            top,
            left,
            height,
            width,
            size,
        )

    def __call__(self, img):
        return F.resized_crop(
            img,
            self.top,
            self.left,
            self.height,
            self.width,
            [self.size, self.size],
            antialias=True,
        )


def _rrc(scale: tuple[float, float]) -> T.RandomResizedCrop:
    return T.RandomResizedCrop(SIZE, scale=scale, ratio=(0.8, 1.25), antialias=True)


def build_train_transform(arm: str, strength: str = "medium") -> T.Compose:
    base, suffix = resolve_aug(arm)
    arm = base
    if suffix != "medium":
        strength = suffix
    if strength not in STRENGTH_PARAMS:
        raise ValueError(f"unknown strength {strength!r}")
    p = STRENGTH_PARAMS[strength]
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")

    if arm == "none":
        ops = [T.CenterCrop(SIZE)]
    elif arm == "flip":
        ops = [T.CenterCrop(SIZE), T.RandomHorizontalFlip(0.5)]
    elif arm == "crop":
        ops = [_rrc(p["scale"])]
    elif arm == "bright":
        ops = [T.CenterCrop(SIZE), T.ColorJitter(brightness=p["brightness"])]
    elif arm == "flip+crop":
        ops = [_rrc(p["scale"]), T.RandomHorizontalFlip(0.5)]
    else:  # all
        ops = [
            _rrc(p["scale"]),
            T.RandomHorizontalFlip(0.5),
            T.ColorJitter(brightness=p["brightness"]),
        ]
    return _finish(ops, normalize=True)


def precompute_crops(
    n: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
    seed: int,
) -> torch.Tensor:
    """RandomResizedCrop-style boxes, fixed per (n, scale, ratio, seed).

    Equivalent sampling to torchvision's RandomResizedCrop.get_params: sample
    area, then aspect ratio, then a top-left corner.
    """
    g = torch.Generator().manual_seed(int(seed))
    area = CACHE * CACHE
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    out = torch.zeros((n, 4), dtype=torch.long)
    for i in range(n):
        target_area = area * float(
            torch.empty(1).uniform_(scale[0], scale[1], generator=g).item()
        )
        aspect = math.exp(
            float(torch.empty(1).uniform_(log_ratio[0], log_ratio[1], generator=g).item())
        )
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if w <= CACHE and h <= CACHE:
            top = int(torch.randint(0, CACHE - h + 1, (1,), generator=g).item())
            left = int(torch.randint(0, CACHE - w + 1, (1,), generator=g).item())
        else:
            w = h = CACHE
            top = left = 0
        out[i] = torch.tensor([top, left, h, w])
    return out


def build_condition(
    condition: str,
    crop_params: torch.Tensor | None = None,
    index: int = 0,
    normalize: bool = True,
) -> T.Compose:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")

    if condition == "clean":
        ops = [T.CenterCrop(SIZE)]
    elif condition == "hflip":
        ops = [T.CenterCrop(SIZE), T.RandomHorizontalFlip(p=1.0)]
    elif condition in CONDITION_CROPS:
        if crop_params is None:
            crop_params = precompute_crops(
                1,
                CONDITION_CROPS[condition]["scale"],
                CONDITION_CROPS[condition]["ratio"],
                seed=777,
            )
        top, left, h, w = (int(v) for v in crop_params[index])
        ops = [_FixedCrop(top, left, h, w)]
        if condition == "combined":
            ops.append(T.ColorJitter(brightness=(1.4, 1.4)))
    elif condition == "bright_matched":
        ops = [T.CenterCrop(SIZE), T.ColorJitter(brightness=(1.2, 1.2))]
    elif condition == "bright_strong":
        ops = [T.CenterCrop(SIZE), T.ColorJitter(brightness=(1.4, 1.4))]
    elif condition == "dark_strong":
        ops = [T.CenterCrop(SIZE), T.ColorJitter(brightness=(0.6, 0.6))]
    elif condition == "blur":
        ops = [T.CenterCrop(SIZE), T.GaussianBlur(kernel_size=9, sigma=1.5)]
    else:  # pragma: no cover
        raise AssertionError(condition)
    return _finish(ops, normalize=normalize)


class ConditionDataset(torch.utils.data.Dataset):
    """Test-time dataset for one condition.

    Crop conditions use precomputed boxes so every model is scored on exactly
    the same crops.
    """

    def __init__(self, cache, indices, condition: str):
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}")
        self.cache = cache
        self.indices = np.asarray(indices)
        self.condition = condition
        self.crops = (
            precompute_crops(
                len(self.indices),
                CONDITION_CROPS[condition]["scale"],
                CONDITION_CROPS[condition]["ratio"],
                seed=777,
            )
            if condition in CONDITION_CROPS
            else None
        )
        self.base = build_condition(condition) if self.crops is None else None
        self.post = (
            T.ColorJitter(brightness=(1.4, 1.4)) if condition == "combined" else None
        )
        self.tail = _finish([], normalize=True)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        hwc = np.ascontiguousarray(self.cache.images[j])
        img = torch.from_numpy(hwc.transpose(2, 0, 1).copy())
        if self.crops is not None:
            top, left, h, w = (int(v) for v in self.crops[i])
            img = F.resized_crop(img, top, left, h, w, [SIZE, SIZE], antialias=True)
            if self.post is not None:
                img = self.post(img)
            img = self.tail(img)
        else:
            img = self.base(img)
        return img, int(self.cache.labels[j])
