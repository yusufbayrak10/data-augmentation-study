"""Resumable grid runner.

Run:  python -m src.run_experiments --budget-minutes 330
Resume is automatic: any run_id already present in results/runs.jsonl is skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from .data import load_pet, make_splits
from .train import HYPER, RunSpec, append_record, make_spec, run_id, train_run

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs.jsonl"
CHECKPOINTS = RESULTS / "checkpoints"

BASE_ARMS = ("none", "flip", "crop", "bright", "flip+crop", "all")
FRACTIONS = (0.05, 0.10, 0.25, 1.0)
SEEDS = (0, 1, 2)


def build_grid() -> list[RunSpec]:
    specs: list[RunSpec] = []

    # E1: ResNet18, full grid.
    for aug in BASE_ARMS:
        for frac in FRACTIONS:
            for seed in SEEDS:
                specs.append(make_spec("resnet18", aug, frac, seed, priority=1))

    # E2: from-scratch SmallCNN, full grid -- the model where overfitting is
    # measurable.
    for aug in BASE_ARMS:
        for frac in FRACTIONS:
            for seed in SEEDS:
                specs.append(make_spec("smallcnn", aug, frac, seed, priority=1))

    # E3: strength sweep (medium is E1's `all`).
    for aug in ("all-mild", "all-strong"):
        for frac in (0.05, 1.0):
            for seed in SEEDS:
                specs.append(make_spec("resnet18", aug, frac, seed, priority=2))

    # E4: equal-step control at 5%: 3 steps/epoch * 347 epochs == 1041 ~= 52 * 20.
    for aug in ("none", "all"):
        for seed in SEEDS:
            specs.append(
                make_spec(
                    "resnet18", aug, 0.05, seed, priority=2, tag="eqsteps", epochs=347
                )
            )

    # E5: five seeds on the headline cells.
    for model in ("resnet18", "smallcnn"):
        for aug in ("none", "all", "all-strong"):
            for frac in (0.05, 1.0):
                seeds = (0, 1, 2, 3, 4) if aug == "all-strong" else (3, 4)
                for seed in seeds:
                    specs.append(
                        make_spec(model, aug, frac, seed, priority=2)
                    )

    # E6: optional capacity check.
    for aug in BASE_ARMS:
        for frac in (0.10, 1.0):
            for seed in (0, 1):
                specs.append(make_spec("resnet50", aug, frac, seed, priority=3))

    # Checkpoints needed for Grad-CAM and BN recalibration.
    keep = {
        (m, a, f, 0)
        for m in ("resnet18", "smallcnn")
        for a in ("none", "all", "all-strong")
        for f in (0.05, 1.0)
    }
    specs = [
        replace(s, save=True)
        if (s.tag == "" and (s.model, s.aug, s.fraction, s.seed) in keep)
        else s
        for s in specs
    ]

    # Deduplicate by id, keep the highest-priority (lowest number) copy.
    unique: dict[str, RunSpec] = {}
    for s in specs:
        rid = run_id(s)
        if rid not in unique or s.priority < unique[rid].priority:
            unique[rid] = s
    return sorted(
        unique.values(),
        key=lambda s: (s.priority, s.fraction, s.model, s.aug, s.seed),
    )


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["run_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def pending(specs: list[RunSpec], done: set[str]) -> list[RunSpec]:
    return [s for s in specs if run_id(s) not in done]


def append_result(path: Path, record: dict) -> None:
    append_record(path, record)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-minutes", type=float, default=330.0)
    ap.add_argument("--only", default=None, help="substring filter on run_id")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (smoke tests only; needs --tag)")
    ap.add_argument("--tag", default="", help="suffix added to run ids; keeps smoke runs out of the grid")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--num-workers", type=int, default=5)
    args = ap.parse_args(argv)

    grid = build_grid()
    if args.epochs is not None and not args.tag:
        raise SystemExit(
            "--epochs is for smoke tests only; pass --tag smoke so the run id cannot "
            "collide with a production cell"
        )
    if args.tag:
        grid = [
            replace(s, tag=f"{s.tag}-{args.tag}" if s.tag else args.tag) for s in grid
        ]
    if args.epochs is not None:
        grid = [replace(s, epochs=args.epochs) for s in grid]
    if args.only:
        grid = [s for s in grid if args.only in run_id(s)]
    done = load_done(RUNS)
    todo = pending(grid, done)
    if args.limit:
        todo = todo[: args.limit]

    print(f"grid={len(grid)} done={len(done)} todo={len(todo)}", flush=True)
    for s in todo[:5]:
        print(f"  next: {run_id(s)} epochs={s.epochs}", flush=True)
    if args.dry_run:
        for s in todo:
            print(run_id(s), s.priority, s.epochs)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    cache = load_pet(ROOT / "data", download=True)
    splits = make_splits(cache, val_frac=0.1, seed=42)
    print(
        f"split train={len(splits.train)} val={len(splits.val)} test={len(splits.test)}",
        flush=True,
    )

    t_start = time.time()
    ran = 0
    for spec in todo:
        elapsed_min = (time.time() - t_start) / 60.0
        if elapsed_min >= args.budget_minutes:
            print(f"budget reached after {ran} runs ({elapsed_min:.1f} min)", flush=True)
            break
        rid = run_id(spec)
        print(f"[{ran + 1}/{len(todo)}] {rid} ({elapsed_min:.1f} min elapsed)", flush=True)
        # Full 9-condition evaluation only where the analysis needs it; the
        # rest get clean accuracy, which keeps evaluation cost bounded.
        test_conditions = None if spec.fraction in (0.05, 1.0) else ("clean",)
        try:
            rec = train_run(
                spec,
                cache,
                splits,
                device,
                eval_test=not args.skip_eval,
                save_dir=CHECKPOINTS,
                num_workers=args.num_workers,
                verbose=True,
                test_conditions=test_conditions,
            )
        except Exception as exc:  # keep the grid alive on a single bad run
            print(f"FAILED {rid}: {type(exc).__name__}: {exc}", flush=True)
            with (RESULTS / "failures.log").open("a", encoding="utf-8") as f:
                f.write(f"{rid}\t{type(exc).__name__}: {exc}\n")
            continue
        append_result(RUNS, rec)
        ran += 1
        clean_acc = rec["test"]["clean"]["acc"] if rec.get("test") else float("nan")
        print(
            f"  done {rid} train={rec['train_acc']:.3f} val={rec['val_acc']:.3f} "
            f"test={clean_acc:.3f} {rec['wall_sec']:.0f}s",
            flush=True,
        )
    print(f"finished {ran} runs in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
