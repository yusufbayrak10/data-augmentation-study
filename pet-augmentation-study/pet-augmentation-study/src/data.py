"""Oxford-IIIT Pet: one in-memory (mmap) image cache, deterministic splits and
stratified training-set fractions.

The cache is built once from torchvision's OxfordIIITPet and stored as a
uint8 [N, 256, 256, 3] .npy file. DataLoader spawn-workers mmap the same file,
so N workers do not each copy ~1.4 GB of pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

CACHE_SIZE = 256
NUM_CLASSES = 37


@dataclass
class PetCache:
    images: np.ndarray  # uint8 [N, 256, 256, 3]
    labels: np.ndarray  # int64 [N], 0-based
    classes: list[str]
    is_test: np.ndarray  # bool [N]
    path: Path | None = None

    # DataLoader spawn-workers receive this object by pickle. Ship only the
    # path and reopen the mmap inside the worker, otherwise every worker would
    # copy ~1.4 GB of pixels.
    def __getstate__(self):
        state = self.__dict__.copy()
        if self.path is not None:
            state["images"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.images is None:
            self.images = np.load(self.path, mmap_mode="r")


@dataclass(frozen=True)
class Splits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _build(root: Path, download: bool) -> None:
    from PIL import Image
    from torchvision.datasets import OxfordIIITPet

    parts = {}
    for split in ("trainval", "test"):
        ds = OxfordIIITPet(
            root=str(root), split=split, target_types="category", download=download
        )
        n = len(ds)
        imgs = np.empty((n, CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
        labels = np.empty(n, dtype=np.int64)
        for i in range(n):
            img, target = ds[i]
            if not isinstance(img, Image.Image):
                raise TypeError(f"unexpected image type {type(img)}")
            imgs[i] = np.asarray(
                img.convert("RGB").resize(
                    (CACHE_SIZE, CACHE_SIZE), Image.BICUBIC
                ),
                dtype=np.uint8,
            )
            labels[i] = int(target)
        parts[split] = (imgs, labels, list(ds.classes))
        print(f"[data] {split}: {n} images, {len(ds.classes)} classes", flush=True)

    images = np.concatenate([parts["trainval"][0], parts["test"][0]], axis=0)
    labels = np.concatenate([parts["trainval"][1], parts["test"][1]], axis=0)
    is_test = np.zeros(len(images), dtype=bool)
    is_test[len(parts["trainval"][0]):] = True
    classes = np.array(parts["trainval"][2])

    if parts["trainval"][2] != parts["test"][2]:
        raise RuntimeError("class lists differ between splits")

    out = root / "pet_256.npy"
    np.save(out, images)
    np.savez(root / "pet_meta.npz", labels=labels, is_test=is_test, classes=classes)
    print(f"[data] wrote {out} ({images.nbytes / 1e9:.2f} GB)", flush=True)


def load_pet(root: str | Path, download: bool = True) -> PetCache:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "pet_256.npy").exists() or not (root / "pet_meta.npz").exists():
        _build(root, download)
    return open_cache(root)


def open_cache(root: str | Path) -> PetCache:
    root = Path(root)
    images = np.load(root / "pet_256.npy", mmap_mode="r")
    meta = np.load(root / "pet_meta.npz", allow_pickle=False)
    return PetCache(
        images=images,
        labels=meta["labels"].astype(np.int64),
        classes=[str(c) for c in meta["classes"]],
        is_test=meta["is_test"].astype(bool),
        path=root / "pet_256.npy",
    )


def make_splits(cache: PetCache, val_frac: float = 0.1, seed: int = 42) -> Splits:
    """Stratified train/val split of the official trainval indices."""
    trainval = np.flatnonzero(~cache.is_test)
    rng = np.random.default_rng(seed)
    val_parts = []
    for cls in np.unique(cache.labels[trainval]):
        idx = np.sort(trainval[cache.labels[trainval] == cls])
        perm = rng.permutation(len(idx))
        n_val = int(round(val_frac * len(idx)))
        val_parts.append(idx[perm[:n_val]])
    val = np.sort(np.concatenate(val_parts))
    train = np.setdiff1d(trainval, val)
    test = np.flatnonzero(cache.is_test)
    return Splits(train=train, val=val, test=test)


def stratified_subset(
    indices: np.ndarray, labels: np.ndarray, fraction: float, seed: int = 1234
) -> np.ndarray:
    """Per-class fraction of `indices`, nested across fractions.

    A single permutation of `indices` fixes the ranking; each class keeps its
    first ceil(fraction * n_c) images in that ranking. Therefore 5% is a subset
    of 25% which is a subset of 100%, and the result never depends on any model
    seed.
    """
    ind = np.asarray(indices)
    order = np.random.default_rng(seed).permutation(len(ind))
    ranked = ind[order]
    ranked_labels = labels[ranked]
    parts = []
    for cls in np.unique(labels[ind]):
        cls_idx = ranked[ranked_labels == cls]
        n_keep = min(len(cls_idx), max(1, math.ceil(fraction * len(cls_idx))))
        parts.append(cls_idx[:n_keep])
    return np.sort(np.concatenate(parts))


class PetDataset:
    """Returns (transformed image, label). The transform is the only thing that
    differs between augmentation arms."""

    def __init__(self, cache: PetCache, indices: np.ndarray, transform=None):
        self.cache = cache
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        # HWC uint8 (cache layout) -> CHW uint8 tensor, because torchvision v2
        # assumes plain tensors are channels-first.
        hwc = np.ascontiguousarray(self.cache.images[j])
        img = torch.from_numpy(hwc.transpose(2, 0, 1).copy())
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.cache.labels[j])
