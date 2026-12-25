import numpy as np
import pytest
import torch

from src.data import PetCache, make_splits
from src.train import HYPER, RunSpec, make_spec, run_id, train_run


@pytest.fixture
def tiny_cache():
    rng = np.random.default_rng(3)
    n = 18
    images = rng.integers(0, 256, size=(n, 256, 256, 3), dtype=np.uint8)
    labels = np.tile(np.arange(3, dtype=np.int64), 6)
    is_test = np.zeros(n, dtype=bool)
    is_test[:6] = True
    return PetCache(images, labels, ["a", "b", "c"], is_test)


def test_run_id_encodes_identity():
    a = make_spec("resnet18", "all", 0.05, 2)
    b = make_spec("resnet18", "all", 0.05, 3)
    c = make_spec("resnet18", "all", 0.05, 2, tag="eqsteps")
    assert run_id(a) == "resnet18__all__f005__s2"
    assert run_id(a) != run_id(b)
    assert run_id(c).endswith("__eqsteps")
    assert run_id(a) != run_id(c)


def test_make_spec_uses_hyperparameters():
    for model, h in HYPER.items():
        s = make_spec(model, "none", 0.1, 0)
        assert (s.lr, s.wd, s.epochs) == (h["lr"], h["wd"], h["epochs"])
    s = make_spec("resnet18", "none", 0.05, 0, epochs=520)
    assert s.epochs == 520


def test_train_run_record_contract(tiny_cache, tmp_path):
    splits = make_splits(tiny_cache, val_frac=0.25, seed=1)
    spec = RunSpec(
        model="smallcnn",
        aug="none",
        fraction=1.0,
        seed=0,
        epochs=2,
        lr=1e-3,
        wd=5e-4,
        batch_size=4,
    )
    rec = train_run(
        spec,
        tiny_cache,
        splits,
        torch.device("cpu"),
        num_workers=0,
        save_dir=tmp_path,
    )
    assert rec["run_id"] == "smallcnn__none__f100__s0"
    assert len(rec["history"]) == 2
    assert 0.0 <= rec["train_acc"] <= 1.0
    assert 0.0 <= rec["val_acc"] <= 1.0
    assert set(rec["test"]) == {
        "clean",
        "hflip",
        "crop_matched",
        "crop_strong",
        "bright_matched",
        "bright_strong",
        "dark_strong",
        "blur",
        "combined",
    }
    assert all(0.0 <= m["acc"] <= 1.0 for m in rec["test"].values())
    assert rec["n_train"] == len(splits.train)
    assert rec["wall_sec"] > 0


def test_train_run_is_reproducible(tiny_cache):
    splits = make_splits(tiny_cache, val_frac=0.25, seed=1)
    spec = RunSpec(
        model="smallcnn",
        aug="none",
        fraction=1.0,
        seed=0,
        epochs=2,
        lr=1e-3,
        wd=5e-4,
        batch_size=4,
    )
    a = train_run(spec, tiny_cache, splits, torch.device("cpu"), eval_test=False, num_workers=0)
    b = train_run(spec, tiny_cache, splits, torch.device("cpu"), eval_test=False, num_workers=0)
    assert a["train_acc"] == pytest.approx(b["train_acc"])
    assert a["val_acc"] == pytest.approx(b["val_acc"])
    assert [h["train_loss"] for h in a["history"]] == pytest.approx(
        [h["train_loss"] for h in b["history"]]
    )
