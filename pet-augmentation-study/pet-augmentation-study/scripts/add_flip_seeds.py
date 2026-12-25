"""Add two extra seeds for the headline flip gain at 5% (seeds 3 and 4).

Run id does not include the seed count, so this only appends the missing cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data import load_pet, make_splits
from src.run_experiments import RUNS, load_done
from src.train import append_record, make_spec, run_id, train_run


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = load_pet("data")
    splits = make_splits(cache, val_frac=0.1, seed=42)
    done = load_done(RUNS)
    specs = [make_spec("resnet18", "flip", 0.05, seed) for seed in (3, 4)]
    todo = [s for s in specs if run_id(s) not in done]
    print(f"extra seeds: {len(todo)} runs", flush=True)
    for spec in todo:
        rec = train_run(
            spec, cache, splits, device, eval_test=True, num_workers=5,
            verbose=True, test_conditions=None,
        )
        append_record(RUNS, rec)
        print(f"  done {run_id(spec)} test={rec['test']['clean']['acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
