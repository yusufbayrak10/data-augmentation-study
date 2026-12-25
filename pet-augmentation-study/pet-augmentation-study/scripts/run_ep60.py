"""E7: does the from-scratch model's augmentation penalty survive a 2x budget?

Runs SmallCNN with 60 epochs instead of 30 for none / all / all-strong at 5% and
100%, tagged `ep60` so the main summary (tag == "") is unaffected.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data import load_pet, make_splits
from src.run_experiments import CHECKPOINTS, RUNS, load_done
from src.train import append_record, make_spec, run_id, train_run


def specs():
    out = []
    for aug in ("none", "all", "all-strong"):
        for frac in (0.05, 1.0):
            for seed in (0, 1, 2):
                s = make_spec("smallcnn", aug, frac, seed, priority=4, tag="ep60")
                out.append(replace(s, epochs=60))
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_pet("data")
    splits = make_splits(cache, val_frac=0.1, seed=42)
    done = load_done(RUNS)
    todo = [s for s in specs() if run_id(s) not in done]
    print(f"ep60: {len(todo)} runs to do", flush=True)
    for i, spec in enumerate(todo):
        print(f"[{i + 1}/{len(todo)}] {run_id(spec)}", flush=True)
        rec = train_run(
            spec,
            cache,
            splits,
            device,
            eval_test=True,
            save_dir=CHECKPOINTS,
            num_workers=5,
            verbose=True,
            test_conditions=None,
        )
        append_record(RUNS, rec)
        print(
            f"  done {run_id(spec)} train={rec['train_acc']:.3f} "
            f"test={rec['test']['clean']['acc']:.3f} {rec['wall_sec']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
