"""Check the published results without PyTorch, a GPU or the dataset."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"


def main():
    groups = defaultdict(list)
    ids = set()
    for line in (ROOT / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        if run["run_id"] in ids:
            raise ValueError(f"Duplicate run: {run['run_id']}")
        ids.add(run["run_id"])
        spec = run["spec"]
        if not spec.get("tag"):
            key = (spec["model"], spec["aug"], round(100 * spec["fraction"]))
            groups[key].append(run["test"]["clean"]["acc"])
    if len(ids) != 236:
        raise ValueError(f"Expected 236 runs, found {len(ids)}")
    remaining = set(groups)
    with (ROOT / "summary.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["model"], row["aug"], int(row["frac_pct"]))
            remaining.remove(key)
            scores = groups[key]
            if len(scores) != int(row["n"]) or any(
                not math.isclose(value, float(row[name]), abs_tol=1e-10)
                for name, value in (("mean", mean(scores)), ("std", stdev(scores)))
            ):
                raise ValueError(f"Summary mismatch: {key}")
    if remaining:
        raise ValueError(f"Missing summary rows: {remaining}")
    print(f"{len(ids)} unique runs. Verified {len(groups)} clean accuracy summaries.")
    for pct in (5, 10, 25, 100):
        base, flip = [100 * mean(groups["resnet18", arm, pct]) for arm in ("none", "flip")]
        print(f"{pct:3}% data: {base:.2f}% -> {flip:.2f}% ({flip-base:+.2f} pp)")


if __name__ == "__main__":
    main()
