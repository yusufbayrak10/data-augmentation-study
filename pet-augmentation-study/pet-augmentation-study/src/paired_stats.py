"""Paired bootstrap confidence intervals between augmentation arms.

Re-evaluates the saved headline checkpoints on the clean test set and compares
each arm against `none` image by image (paired, same test set).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .analyze import bootstrap_ci
from .augment import ConditionDataset
from .data import load_pet, make_splits
from .models import build_model

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


@torch.inference_mode()
def predictions(model, cache, indices, device, batch_size: int = 128):
    ds = ConditionDataset(cache, indices, "clean")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, trues = [], []
    model.eval()
    for xb, yb in loader:
        logits = model(xb.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(yb.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_pet(ROOT / "data")
    splits = make_splits(cache, val_frac=0.1, seed=42)
    ckpt_dir = RESULTS / "checkpoints"

    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model_name in ("resnet18", "smallcnn"):
        for arm in ("none", "all", "all-strong"):
            for frac in (5, 100):
                rid = f"{model_name}__{arm}__f{frac:03d}__s0"
                path = ckpt_dir / f"{rid}.pt"
                if not path.exists():
                    print(f"missing {path}")
                    continue
                model = build_model(model_name, num_classes=37, pretrained=False).to(device)
                model.load_state_dict(
                    torch.load(path, map_location=device, weights_only=False)["state_dict"]
                )
                y, p = predictions(model, cache, splits.test, device)
                preds[rid] = (y, p)
                print(f"{rid}: clean acc {(y == p).mean():.4f}", flush=True)

    out = {}
    for model_name in ("resnet18", "smallcnn"):
        for frac in (5, 100):
            base = preds.get(f"{model_name}__none__f{frac:03d}__s0")
            if base is None:
                continue
            y, p_base = base
            for arm in ("all", "all-strong"):
                other = preds.get(f"{model_name}__{arm}__f{frac:03d}__s0")
                if other is None:
                    continue
                _, p_arm = other
                lo, hi = bootstrap_ci(y, p_arm, p_base)
                point = (p_arm == y).mean() - (p_base == y).mean()
                key = f"{model_name}__f{frac:03d}__{arm}_vs_none"
                out[key] = {
                    "delta": float(point),
                    "ci_low": lo,
                    "ci_high": hi,
                    "acc_arm": float((p_arm == y).mean()),
                    "acc_none": float((p_base == y).mean()),
                }
                print(key, out[key], flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "paired_stats.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
