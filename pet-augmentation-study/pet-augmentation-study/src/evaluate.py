"""Metrics and deterministic multi-condition evaluation."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .augment import ConditionDataset, list_conditions


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "n": int(len(y_true)),
    }


@torch.inference_mode()
def evaluate_loader(model, loader, device, max_batches: int | None = None) -> dict:
    model.eval()
    preds, trues = [], []
    for i, (xb, yb) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(xb)
        preds.append(logits.argmax(1).cpu())
        trues.append(yb)
    return compute_metrics(
        torch.cat(trues).numpy(), torch.cat(preds).numpy()
    )


def evaluate_conditions(
    model,
    cache,
    test_indices: np.ndarray,
    device,
    batch_size: int = 128,
    num_workers: int = 4,
    conditions: tuple[str, ...] | None = None,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for cond in conditions or list_conditions():
        ds = ConditionDataset(cache, test_indices, cond)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        out[cond] = evaluate_loader(model, loader, device)
    return out

