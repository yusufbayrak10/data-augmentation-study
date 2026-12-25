"""Final verification. Run after building the report.

    python scripts/verify.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
REPORT = ROOT / "report"

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
    if not ok:
        failures.append(label)


def main() -> int:
    # 1. tests
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True
    )
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    check("test suite", r.returncode == 0, tail[0])

    # 2. run records
    lines = [l for l in (RES / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [json.loads(l) for l in lines]
    ids = [x["run_id"] for x in records]
    check("run records", len(ids) == len(set(ids)), f"{len(ids)} runs, {len(set(ids))} unique")
    check("coverage 236", len(ids) == 236, f"{len(ids)} runs")
    check(
        "test evaluated for every run",
        all(x.get("test") and "clean" in x["test"] for x in records),
    )

    # 3. tables
    for name in ("summary.csv", "conditions.csv", "bn_recal.json", "paired_stats.json"):
        check(f"{name}", (RES / name).exists())

    # 4. report
    md = (REPORT / "report.md").read_text(encoding="utf-8")
    check("no placeholders", "{{" not in md and "??" not in md)
    check("report length", len(md.split()) > 3500, f"{len(md.split())} words")
    refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
    missing = [x for x in refs if not (REPORT / x).exists()]
    check("all figures present", not missing, f"missing {missing}" if missing else f"{len(refs)} figures")
    check("figure count", len(refs) >= 10, f"{len(refs)}")

    pdf = REPORT / "report.pdf"
    check("pdf exists", pdf.exists() and pdf.stat().st_size > 100_000,
          f"{pdf.stat().st_size // 1024} kB" if pdf.exists() else "missing")

    # 5. no unresolved TODOs in code paths that matter
    for name in ("src", "scripts"):
        for p in (ROOT / name).rglob("*.py"):
            if p.name == "verify.py":
                continue
            t = p.read_text(encoding="utf-8")
            if "TODO" in t or "FIXME" in t:
                check(f"no TODO in {p.name}", False)

    print()
    if failures:
        print(f"{len(failures)} failure(s)")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
