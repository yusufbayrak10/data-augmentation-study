import json

import numpy as np
import pandas as pd
import pytest

from src.analyze import (
    BASE_ARMS,
    CONDITIONS,
    bootstrap_ci,
    conditions_table,
    load_runs,
    make_figures,
    summary_table,
    table_markdown,
)


def _record(run_id, model, aug, fraction, seed, test_base, tag=""):
    test = {c: {"acc": test_base + 0.01 * i, "macro_f1": test_base, "n": 10} for i, c in enumerate(CONDITIONS)}
    return {
        "run_id": run_id,
        "spec": {
            "model": model,
            "aug": aug,
            "fraction": fraction,
            "seed": seed,
            "epochs": 30,
            "tag": tag,
        },
        "params": 1_000_000,
        "train_acc": 0.99,
        "val_acc": 0.8,
        "test": test,
        "wall_sec": 1.0,
    }


@pytest.fixture
def runs_jsonl(tmp_path):
    path = tmp_path / "runs.jsonl"
    lines = []
    arms = BASE_ARMS + ("all-mild", "all-strong")
    for model in ("resnet18", "smallcnn"):
        for aug in arms:
            for frac in (0.05, 0.10, 0.25, 1.0):
                for seed in (0, 1, 2):
                    base = 0.5 + 0.01 * len(aug)
                    lines.append(
                        json.dumps(
                            _record(
                                f"{model}__{aug}__f{int(frac * 100):03d}__s{seed}",
                                model,
                                aug,
                                frac,
                                seed,
                                base,
                            )
                        )
                    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_runs_flattens_conditions(runs_jsonl):
    df = load_runs(runs_jsonl)
    assert len(df) == 2 * 8 * 4 * 3
    assert {"test_clean", "test_hflip", "test_blur", "f1_clean"} <= set(df.columns)
    assert (df["frac_pct"] == (df["fraction"] * 100).round()).all()
    assert df["gap"].notna().all()


def test_summary_table_one_row_per_cell(runs_jsonl):
    df = load_runs(runs_jsonl)
    s = summary_table(df)
    assert len(s) == 2 * 8 * 4
    assert {"mean", "std", "n"} <= set(s.columns)
    assert (s["n"] == 3).all()


def test_conditions_table_shape(runs_jsonl):
    df = load_runs(runs_jsonl)
    c = conditions_table(df)
    assert len(c) == 2 * 8
    assert list(c.columns) == ["model", "aug"] + list(CONDITIONS) + [
        "mean_altered",
        "drop",
    ]


def test_table_markdown_has_header(runs_jsonl):
    md = table_markdown(summary_table(load_runs(runs_jsonl)))
    assert md.splitlines()[0].startswith("| model")
    assert "---" in md.splitlines()[1]


def test_bootstrap_ci_zero_for_identical():
    y = np.arange(10)
    assert bootstrap_ci(y, y, y) == (0.0, 0.0)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    a = y.copy()
    flip = rng.random(1000) < 0.3
    a[flip] = 1 - a[flip]
    b = y.copy()
    lo, hi = bootstrap_ci(y, a, b)
    point = (a == y).mean() - (b == y).mean()
    assert lo <= point <= hi
    assert hi - lo < 0.15


def test_make_figures_writes_pngs(runs_jsonl, tmp_path):
    df = load_runs(runs_jsonl)
    paths = make_figures(df, tmp_path)
    names = {p.name for p in paths}
    assert "fig1_accuracy_vs_fraction.png" in names
    assert "fig2_gain_heatmap.png" in names
    assert "fig3_invariance_matrix.png" in names
    assert "fig4_strength_sweep.png" in names
    assert "fig5_overfitting_gap.png" in names
    for p in paths:
        assert p.stat().st_size > 1000


def test_summary_excludes_tagged_control_rows(runs_jsonl):
    df = load_runs(runs_jsonl)
    before = summary_table(df)
    extra = df.iloc[0].copy()
    extra["tag"] = "eqsteps"
    extra["test_clean"] = 0.01
    after = summary_table(pd.concat([df, pd.DataFrame([extra])], ignore_index=True))
    assert len(after) == len(before)
    merged = before.merge(
        after, on=["model", "aug", "frac_pct"], suffixes=("_b", "_a")
    )
    assert (merged["mean_b"] == merged["mean_a"]).all()


def test_empty_runs_frame_has_no_crash(tmp_path):
    p = tmp_path / "runs.jsonl"
    p.write_text("", encoding="utf-8")
    df = load_runs(p)
    assert df.empty
    assert table_markdown(summary_table(df)).startswith("_no data_")
