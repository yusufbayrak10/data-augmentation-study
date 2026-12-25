"""One training run: fixed epochs, cosine to completion, no early stopping."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .augment import build_condition, build_train_transform
from .data import PetCache, PetDataset, Splits, stratified_subset
from .evaluate import evaluate_conditions, evaluate_loader
from .models import build_model, count_params

HYPER = {
    "smallcnn": {"lr": 1e-3, "wd": 5e-4, "epochs": 30},
    "resnet18": {"lr": 3e-4, "wd": 1e-4, "epochs": 20},
    "resnet50": {"lr": 3e-4, "wd": 1e-4, "epochs": 12},
}


@dataclass(frozen=True)
class RunSpec:
    model: str
    aug: str
    fraction: float
    seed: int
    epochs: int
    lr: float
    wd: float
    batch_size: int = 64
    priority: int = 1
    tag: str = ""
    save: bool = False


def run_id(spec: RunSpec) -> str:
    base = (
        f"{spec.model}__{spec.aug}__f{int(round(spec.fraction * 100)):03d}"
        f"__s{spec.seed}"
    )
    return f"{base}__{spec.tag}" if spec.tag else base


def make_spec(
    model: str,
    aug: str,
    fraction: float,
    seed: int,
    priority: int = 1,
    tag: str = "",
    epochs: int | None = None,
    save: bool = False,
) -> RunSpec:
    h = HYPER[model]
    return RunSpec(
        model=model,
        aug=aug,
        fraction=fraction,
        seed=seed,
        epochs=h["epochs"] if epochs is None else epochs,
        lr=h["lr"],
        wd=h["wd"],
        priority=priority,
        tag=tag,
        save=save,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    # 6 physical cores: one thread per worker avoids oversubscription, and the
    # per-worker seeds derive from the DataLoader generator, so runs stay
    # reproducible.
    torch.set_num_threads(1)
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def _loader(ds, batch_size: int, shuffle: bool, num_workers: int, seed: int = 0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=g,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init if num_workers > 0 else None,
    )


def train_run(
    spec: RunSpec,
    cache: PetCache,
    splits: Splits,
    device: torch.device,
    eval_test: bool = True,
    save_dir: Path | None = None,
    num_workers: int = 5,
    verbose: bool = False,
    test_conditions: tuple[str, ...] | None = None,
) -> dict:
    seed_everything(spec.seed)

    train_idx = stratified_subset(splits.train, cache.labels, spec.fraction)
    train_ds = PetDataset(cache, train_idx, build_train_transform(spec.aug))
    train_loader = _loader(
        train_ds, spec.batch_size, shuffle=True, num_workers=num_workers, seed=spec.seed
    )
    clean = build_condition("clean")
    val_loader = _loader(PetDataset(cache, splits.val, clean), 256, False, 0)
    train_eval_loader = _loader(
        PetDataset(cache, train_idx, clean), 256, False, 0
    )

    model = build_model(spec.model, num_classes=37, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    val_every = max(1, spec.epochs // 20)
    last_val = 0.0
    t0 = time.time()
    for epoch in range(spec.epochs):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)
        sched.step()
        if (epoch + 1) % val_every == 0 or epoch + 1 == spec.epochs:
            last_val = evaluate_loader(model, val_loader, device)["acc"]
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(1, seen),
                "train_acc_running": correct / max(1, seen),
                "val_acc": last_val,
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if verbose and (epoch + 1) % 5 == 0:
            print(
                f"  [{run_id(spec)}] epoch {epoch + 1}/{spec.epochs} "
                f"loss {total_loss / max(1, seen):.3f} val {last_val:.3f}",
                flush=True,
            )

    model.eval()
    train_acc = evaluate_loader(model, train_eval_loader, device)["acc"]
    test = (
        evaluate_conditions(
            model,
            cache,
            splits.test,
            device,
            num_workers=0,
            conditions=test_conditions,
        )
        if eval_test
        else None
    )
    record = {
        "run_id": run_id(spec),
        "spec": asdict(spec),
        "params": count_params(model),
        "n_train": int(len(train_idx)),
        "train_acc": float(train_acc),
        "val_acc": float(history[-1]["val_acc"]),
        "test": test,
        "history": history,
        "wall_sec": round(time.time() - t0, 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if save_dir is not None and spec.save:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": model.state_dict(), "spec": asdict(spec)},
            save_dir / f"{run_id(spec)}.pt",
        )
    return record


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
