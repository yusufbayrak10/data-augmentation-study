"""Recompute BatchNorm running statistics on clean images.

Augmented arms see a different pixel distribution than clean test images, so
part of their clean-accuracy drop can be BN covariate shift rather than lost
features. Forward passes only.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .augment import build_condition
from .data import PetCache, PetDataset, make_splits, stratified_subset
from .evaluate import evaluate_conditions
from .models import build_model

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _bn_modules(model):
    return [
        m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]


def _clean_eval(model, cache, test_indices, device):
    return evaluate_conditions(
        model, cache, test_indices, device, num_workers=0, conditions=("clean",)
    )["clean"]


def recalibrate_and_eval(
    model,
    cache: PetCache,
    train_indices,
    test_indices,
    device,
    batches: int = 20,
    batch_size: int = 64,
) -> dict:
    before = _clean_eval(model, cache, test_indices, device)

    model.eval()
    for m in _bn_modules(model):
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average over the batches below
        m.train()

    loader = DataLoader(
        PetDataset(cache, train_indices, build_condition("clean")),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    with torch.no_grad():
        for i, (xb, _) in enumerate(loader):
            if i >= batches:
                break
            model(xb.to(device))
    model.eval()

    after = _clean_eval(model, cache, test_indices, device)
    return {"before": before, "after": after}


def main() -> None:
    from .data import load_pet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_pet(ROOT / "data")
    splits = make_splits(cache, val_frac=0.1, seed=42)
    out = {}
    for aug in ("none", "all", "all-strong"):
        for frac in (0.05, 1.0):
            rid = f"resnet18__{aug}__f{int(round(frac * 100)):03d}__s0"
            path = RESULTS / "checkpoints" / f"{rid}.pt"
            if not path.exists():
                print(f"missing {path}")
                continue
            model = build_model("resnet18", num_classes=37, pretrained=False).to(device)
            model.load_state_dict(
                torch.load(path, map_location=device, weights_only=False)["state_dict"]
            )
            train_idx = stratified_subset(splits.train, cache.labels, frac)
            out[rid] = recalibrate_and_eval(model, cache, train_idx, splits.test, device)
            print(rid, out[rid], flush=True)
    (RESULTS / "bn_recal.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
