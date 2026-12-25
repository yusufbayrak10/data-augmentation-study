import math

import numpy as np
import pytest
import torch

from src.data import PetDataset, make_splits, stratified_subset


def test_splits_disjoint_and_deterministic(fake_cache):
    a = make_splits(fake_cache, val_frac=0.1, seed=42)
    b = make_splits(fake_cache, val_frac=0.1, seed=42)
    assert np.array_equal(a.train, b.train)
    assert np.array_equal(a.val, b.val)
    assert not set(a.train.tolist()) & set(a.val.tolist())
    assert not set(a.train.tolist()) & set(a.test.tolist())
    assert not set(a.val.tolist()) & set(a.test.tolist())
    assert len(a.train) + len(a.val) == int((~fake_cache.is_test).sum())
    assert np.array_equal(a.test, np.flatnonzero(fake_cache.is_test))


def test_splits_are_stratified(fake_cache):
    s = make_splits(fake_cache, val_frac=0.2, seed=42)
    train_counts = np.bincount(fake_cache.labels[s.train], minlength=5)
    val_counts = np.bincount(fake_cache.labels[s.val], minlength=5)
    assert (train_counts > 0).all()
    assert (val_counts > 0).all()


def test_subset_exact_size(fake_cache):
    labels = fake_cache.labels
    idx = np.flatnonzero(~fake_cache.is_test)
    for frac in (0.05, 0.1, 0.25, 1.0):
        sub = stratified_subset(idx, labels, frac)
        expected = sum(
            max(1, math.ceil(frac * int((labels[idx] == c).sum())))
            for c in np.unique(labels[idx])
        )
        assert len(sub) == expected
        assert len(set(sub.tolist())) == len(sub)


def test_subset_nested_and_seed_independent(fake_cache):
    labels = fake_cache.labels
    idx = np.flatnonzero(~fake_cache.is_test)
    s5 = stratified_subset(idx, labels, 0.05, seed=1234)
    s25 = stratified_subset(idx, labels, 0.25, seed=1234)
    s100 = stratified_subset(idx, labels, 1.0, seed=1234)
    assert set(s5.tolist()) <= set(s25.tolist()) <= set(s100.tolist())
    assert np.array_equal(s25, stratified_subset(idx, labels, 0.25, seed=1234))
    assert len(s100) == len(idx)


def test_subset_does_not_depend_on_model_seed(fake_cache):
    labels = fake_cache.labels
    idx = np.flatnonzero(~fake_cache.is_test)
    a = stratified_subset(idx, labels, 0.25)
    assert np.array_equal(a, stratified_subset(idx, labels, 0.25, seed=1234))


def test_dataset_returns_cached_pixels_and_label(fake_cache):
    idx = np.array([0, 55, 99])
    ds = PetDataset(fake_cache, idx, transform=None)
    img, label = ds[1]
    assert img.shape == (3, 256, 256)
    assert img.dtype == torch.uint8
    expected = fake_cache.images[55].transpose(2, 0, 1)
    assert np.array_equal(img.numpy(), expected)
    assert label == int(fake_cache.labels[55])
    assert len(ds) == 3
