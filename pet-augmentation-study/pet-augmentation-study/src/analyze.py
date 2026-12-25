"""Turn results/runs.jsonl into tables and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGDIR = RESULTS / "figures"

BASE_ARMS = ("none", "flip", "crop", "bright", "flip+crop", "all")
SWEEP_ARMS = ("all-mild", "all", "all-strong")
MODEL_LABEL = {"resnet18": "ResNet18 (pretrained)", "smallcnn": "SmallCNN (scratch)", "resnet50": "ResNet50 (pretrained)"}
ARM_COLORS = {
    "none": "#4d4d4d",
    "flip": "#1f77b4",
    "crop": "#2ca02c",
    "bright": "#ff7f0e",
    "flip+crop": "#9467bd",
    "all": "#d62728",
    "all-mild": "#80b1d3",
    "all-strong": "#b2182b",
}
CONDITIONS = (
    "clean",
    "hflip",
    "crop_matched",
    "crop_strong",
    "bright_matched",
    "bright_strong",
    "dark_strong",
    "blur",
    "combined",
)


def load_runs(path: Path = RESULTS / "runs.jsonl") -> pd.DataFrame:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                spec = r["spec"]
            except (json.JSONDecodeError, KeyError):
                continue
            row = {
                "run_id": r["run_id"],
                "model": spec["model"],
                "aug": spec["aug"],
                "fraction": float(spec["fraction"]),
                "seed": int(spec["seed"]),
                "epochs": int(spec["epochs"]),
                "tag": spec.get("tag", ""),
                "train_acc": float(r["train_acc"]),
                "val_acc": float(r["val_acc"]),
                "params": int(r["params"]),
                "wall_sec": float(r["wall_sec"]),
            }
            for cond, m in (r.get("test") or {}).items():
                row[f"test_{cond}"] = m["acc"]
                row[f"f1_{cond}"] = m["macro_f1"]
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["frac_pct"] = (df.fraction * 100).round().astype(int)
    df["gap"] = df["train_acc"] - df["test_clean"]
    return df


def summary_table(df: pd.DataFrame, metric: str = "test_clean") -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=["model", "aug", "frac_pct", "mean", "std", "n", "train_acc", "gap"]
        )
    d = df[df["tag"] == ""]
    g = (
        d.groupby(["model", "aug", "frac_pct"], as_index=False)
        .agg(
            mean=(metric, "mean"),
            std=(metric, "std"),
            n=(metric, "count"),
            train_acc=("train_acc", "mean"),
            gap=("gap", "mean"),
        )
        .sort_values(["model", "frac_pct", "aug"])
    )
    g["std"] = g["std"].fillna(0.0)
    return g


def conditions_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df["tag"] == "") & (df["fraction"] == 1.0)]
    cols = [f"test_{c}" for c in CONDITIONS]
    g = d.groupby(["model", "aug"], as_index=False)[cols].mean()
    g.columns = ["model", "aug"] + [c for c in CONDITIONS]
    altered = [c for c in CONDITIONS if c != "clean"]
    g["mean_altered"] = g[altered].mean(axis=1)
    g["drop"] = g["clean"] - g["mean_altered"]
    return g


ARM_ORDER = BASE_ARMS + ("all-mild", "all-strong")


def accuracy_matrix(df: pd.DataFrame, model: str) -> pd.DataFrame:
    s = summary_table(df)
    s = s[s.model == model]
    fracs = sorted(s.frac_pct.unique())
    arms = [a for a in ARM_ORDER if a in set(s.aug)]
    rows = []
    for arm in arms:
        row = {"aug": arm}
        for f in fracs:
            v = s[(s.aug == arm) & (s.frac_pct == f)]
            row[f"{f}%"] = (
                f"{100 * v['mean'].iloc[0]:.1f} ± {100 * v['std'].iloc[0]:.1f}"
                if len(v)
                else "-"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def conditions_matrix(df: pd.DataFrame, model: str) -> pd.DataFrame:
    c = conditions_table(df)
    c = c[c.model == model]
    arms = [a for a in ARM_ORDER if a in set(c.aug)]
    rows = []
    for arm in arms:
        v = c[c.aug == arm]
        if len(v) == 0:
            continue
        row = {"aug": arm}
        for cond in CONDITIONS:
            row[cond] = f"{100 * v[cond].iloc[0]:.1f}"
        row["mean altered"] = f"{100 * v['mean_altered'].iloc[0]:.1f}"
        row["drop"] = f"{100 * v['drop'].iloc[0]:.1f}"
        rows.append(row)
    return pd.DataFrame(rows)


def table_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if df.empty:
        return "_no data_\n"
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join(["---"] * len(df.columns)) + "|"
    lines = [header, rule]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(format(float(v), floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Paired bootstrap CI over test images for acc(a) - acc(b)."""
    y_true = np.asarray(y_true)
    a = (np.asarray(y_pred_a) == y_true).astype(np.float64)
    b = (np.asarray(y_pred_b) == y_true).astype(np.float64)
    diff = a - b
    if np.allclose(diff, 0):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig_accuracy_vs_fraction(df, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, model in zip(axes, ("resnet18", "smallcnn")):
        s = summary_table(df)
        s = s[s.model == model]
        if s.empty:
            ax.set_visible(False)
            continue
        for arm in BASE_ARMS:
            a = s[s.aug == arm].sort_values("frac_pct")
            if a.empty:
                continue
            ax.errorbar(
                a["frac_pct"],
                a["mean"],
                yerr=a["std"],
                marker="o",
                ms=4,
                lw=1.6,
                capsize=2,
                color=ARM_COLORS[arm],
                label=arm,
            )
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 25, 100])
        ax.set_xticklabels(["5%", "10%", "25%", "100%"])
        ax.margins(y=0.14)
        _style(ax, MODEL_LABEL[model], "training data", "test accuracy (clean)")
    axes[0].text(
        0.01, 0.02, "y-axis ranges differ", transform=axes[0].transAxes,
        fontsize=7, color="#666",
    )
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    p = outdir / "fig1_accuracy_vs_fraction.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_gain_heatmap(df, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, model in zip(axes, ("resnet18", "smallcnn")):
        s = summary_table(df)
        s = s[s.model == model]
        if s.empty:
            ax.set_visible(False)
            continue
        base = s[s.aug == "none"].set_index("frac_pct")["mean"]
        arms = [a for a in BASE_ARMS if a != "none"]
        fracs = sorted(s.frac_pct.unique())
        mat = np.full((len(arms), len(fracs)), np.nan)
        for i, arm in enumerate(arms):
            for j, f in enumerate(fracs):
                v = s[(s.aug == arm) & (s.frac_pct == f)]["mean"]
                if len(v) and f in base.index:
                    mat[i, j] = float(v.iloc[0] - base.loc[f])
        im = ax.imshow(mat * 100, cmap="RdBu_r", aspect="auto", vmin=-8, vmax=8)
        ax.set_xticks(range(len(fracs)), [f"{f}%" for f in fracs])
        ax.set_yticks(range(len(arms)), arms)
        for i in range(len(arms)):
            for j in range(len(fracs)):
                if not np.isnan(mat[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{mat[i, j] * 100:+.1f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
        ax.set_title(f"{MODEL_LABEL[model]}: gain over no-aug (pp)", fontsize=11, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    p = outdir / "fig2_gain_heatmap.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_invariance(df, outdir, model="resnet18"):
    s = conditions_table(df)
    s = s[s.model == model]
    if s.empty:
        return None
    arms = [a for a in ARM_ORDER if a in set(s.aug)]
    abs_mat = np.array(
        [s[s.aug == a][list(CONDITIONS)].iloc[0].to_numpy(float) for a in arms]
    )
    base = abs_mat[arms.index("none")] if "none" in arms else np.zeros(len(CONDITIONS))
    mat = (abs_mat - base) * 100  # percentage points relative to no augmentation
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    im = ax.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-5, vmax=5)
    ax.set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=35, ha="right")
    ax.set_yticks(range(len(arms)), arms)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=7.5,
                color="black",
            )
    ax.set_xlabel("test condition")
    ax.set_ylabel("training augmentation")
    ax.set_title(
        f"{MODEL_LABEL[model]} at 100% data: accuracy change vs no augmentation (pp)",
        fontsize=11,
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    p = outdir / "fig3_invariance_matrix.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_strength_sweep(df, outdir, model="resnet18"):
    full = summary_table(df)
    s = full[(full.model == model) & (full.aug.isin(SWEEP_ARMS))]
    if s.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    xs = np.arange(len(SWEEP_ARMS))
    for frac, color in ((5, "#d62728"), (100, "#1f77b4")):
        a = s[s.frac_pct == frac]
        if a.empty:
            continue
        base = full[
            (full.model == model) & (full.aug == "none") & (full.frac_pct == frac)
        ]["mean"]
        if len(base):
            ax.axhline(
                float(base.iloc[0]),
                color=color,
                ls="--",
                lw=1.0,
                alpha=0.55,
                label=f"no aug, {frac}%",
            )
        ys = [a[a.aug == arm]["mean"].mean() if len(a[a.aug == arm]) else np.nan for arm in SWEEP_ARMS]
        es = [a[a.aug == arm]["std"].mean() if len(a[a.aug == arm]) else 0 for arm in SWEEP_ARMS]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, color=color, label=f"{frac}% data")
    ax.set_xticks(xs, ["mild", "medium", "strong"])
    _style(ax, "Augmentation strength", "strength", "test accuracy (clean)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = outdir / "fig4_strength_sweep.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_overfitting_gap(df, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, model in zip(axes, ("smallcnn", "resnet18")):
        s = summary_table(df)
        s = s[s.model == model]
        if s.empty:
            ax.set_visible(False)
            continue
        for arm in BASE_ARMS:
            a = s[s.aug == arm].sort_values("frac_pct")
            if a.empty:
                continue
            ax.plot(a["frac_pct"], a["gap"], marker="o", ms=4, lw=1.6, color=ARM_COLORS[arm], label=arm)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 25, 100])
        ax.set_xticklabels(["5%", "10%", "25%", "100%"])
        _style(ax, MODEL_LABEL[model], "training data", "train acc - test acc (clean)")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    p = outdir / "fig5_overfitting_gap.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_equal_steps(df, outdir):
    d = df[(df.model == "resnet18") & (df.fraction == 0.05) & (df.aug.isin(["none", "all"]))]
    if d.empty:
        return None
    main = d[d.tag == ""].groupby("aug")["test_clean"].agg(["mean", "std"]).reindex(["none", "all"])
    ctrl = d[d.tag == "eqsteps"].groupby("aug")["test_clean"].agg(["mean", "std"]).reindex(["none", "all"])
    if ctrl["mean"].isna().all():
        return None
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    xs = np.arange(2)
    ax.bar(xs - 0.18, main["mean"], 0.34, yerr=main["std"], capsize=3, label="20 epochs (60 steps)", color="#9ecae1")
    ax.bar(xs + 0.18, ctrl["mean"], 0.34, yerr=ctrl["std"], capsize=3, label="347 epochs (1041 steps)", color="#08519c")
    ax.set_xticks(xs, ["no aug", "all aug"])
    _style(ax, "Equal-step control, 5% data", None, "test accuracy (clean)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = outdir / "fig6_equal_step_control.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_bn_recalibration(outdir):
    src = RESULTS / "bn_recal.json"
    if not src.exists():
        return None
    data = json.loads(src.read_text(encoding="utf-8"))
    if not data:
        return None
    labels, gains = [], []
    for key, v in data.items():
        parts = key.split("__")
        labels.append(f"{parts[1]}\n{int(parts[2][1:])}%")
        gains.append(100 * (v["after"]["acc"] - v["before"]["acc"]))
    fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(labels)), 3.8))
    xs = np.arange(len(labels))
    bars = ax.bar(xs, gains, 0.55, color="#31a354")
    for b, g in zip(bars, gains):
        y = g + 0.04 if g >= 0 else g - 0.12
        ax.text(b.get_x() + b.get_width() / 2, y, f"{g:+.1f}", ha="center", fontsize=9)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylim(min(0.0, min(gains) * 1.6), max(gains) * 1.25)
    _style(ax, "Recalibrating BN statistics on clean images", None, "clean accuracy recovered (pp)")
    fig.tight_layout()
    p = outdir / "fig7_bn_recalibration.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig_epoch_budget(df, outdir):
    d = df[
        (df.model == "smallcnn")
        & (df.aug.isin(["none", "all", "all-strong"]))
        & (df.fraction.isin([0.05, 1.0]))
    ]
    if d.empty or (d.tag == "ep60").sum() == 0:
        return None
    need = {"none", "all", "all-strong"}
    if set(d[d.tag == "ep60"].aug) != need:
        return None
    if not need <= set(d[d.tag == ""].aug):
        return None
    arms = ["none", "all", "all-strong"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, frac in zip(axes, (5, 100)):
        base = d[(d.frac_pct == frac) & (d.tag == "")]
        long = d[(d.frac_pct == frac) & (d.tag == "ep60")]
        xs = np.arange(len(arms))
        b1 = [base[base.aug == a]["test_clean"].mean() * 100 for a in arms]
        e1 = [base[base.aug == a]["test_clean"].std() * 100 for a in arms]
        b2 = [long[long.aug == a]["test_clean"].mean() * 100 for a in arms]
        e2 = [long[long.aug == a]["test_clean"].std() * 100 for a in arms]
        ax.bar(xs - 0.18, b1, 0.34, yerr=e1, capsize=3, label="30 epochs", color="#9ecae1")
        ax.bar(xs + 0.18, b2, 0.34, yerr=e2, capsize=3, label="60 epochs", color="#08519c")
        ax.set_xticks(xs, ["no aug", "all", "all-strong"])
        _style(ax, f"{frac}% data", None, "test accuracy (clean, %)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("SmallCNN: does a bigger budget remove the augmentation penalty?", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p = outdir / "fig10_epoch_budget.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def make_figures(df: pd.DataFrame, outdir: Path = FIGDIR) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fn in (
        lambda: fig_accuracy_vs_fraction(df, outdir),
        lambda: fig_gain_heatmap(df, outdir),
        lambda: fig_invariance(df, outdir),
        lambda: fig_strength_sweep(df, outdir),
        lambda: fig_overfitting_gap(df, outdir),
        lambda: fig_equal_steps(df, outdir),
        lambda: fig_epoch_budget(df, outdir),
        lambda: fig_bn_recalibration(outdir),
    ):
        p = fn()
        if p is not None:
            paths.append(p)
    return paths


def main() -> None:
    df = load_runs()
    if df.empty:
        raise SystemExit("results/runs.jsonl is empty; run the experiments first")
    RESULTS.mkdir(exist_ok=True)
    s = summary_table(df)
    s.to_csv(RESULTS / "summary.csv", index=False)
    conditions_table(df).to_csv(RESULTS / "conditions.csv", index=False)
    (RESULTS / "summary.md").write_text(table_markdown(s), encoding="utf-8")
    tdir = RESULTS / "tables"
    tdir.mkdir(exist_ok=True)
    for model in sorted(df.model.unique()):
        (tdir / f"accuracy_{model}.md").write_text(
            table_markdown(accuracy_matrix(df, model)), encoding="utf-8"
        )
        (tdir / f"conditions_{model}.md").write_text(
            table_markdown(conditions_matrix(df, model)), encoding="utf-8"
        )
    paths = make_figures(df)
    print(f"{len(df)} runs, {len(paths)} figures")
    for p in paths:
        print(" ", p)
    print(f"coverage: {df.groupby(['model'])['run_id'].count().to_dict()}")


if __name__ == "__main__":
    main()
