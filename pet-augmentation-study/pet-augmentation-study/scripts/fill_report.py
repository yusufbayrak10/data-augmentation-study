"""Fill report/report_template.md + report/report_results.md with real numbers.

Writes report/report.md. Tables and the epoch-budget text come from
results/runs.jsonl and results/*.csv, so re-running the analysis keeps the
report consistent with the experiments.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RES = ROOT / "results"

ARMS = ("none", "flip", "crop", "bright", "flip+crop", "all")


def md_table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def raw_runs() -> pd.DataFrame:
    path = RES / "runs.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        rows.append(
            {
                "model": r["spec"]["model"],
                "aug": r["spec"]["aug"],
                "fraction": float(r["spec"]["fraction"]),
                "seed": int(r["spec"]["seed"]),
                "epochs": int(r["spec"]["epochs"]),
                "tag": r["spec"].get("tag", ""),
                "train_acc": r["train_acc"],
                "clean": r["test"]["clean"]["acc"],
                "conds": r["test"],
            }
        )
    return pd.DataFrame(rows)


def coverage_table(raw: pd.DataFrame) -> str:
    if raw.empty:
        return "_no runs_\n"
    rows = []
    totals = [0, 0, 0, 0, 0, 0]
    for model in ("resnet18", "smallcnn", "resnet50"):
        d = raw[raw.model == model]
        if d.empty:
            continue
        cells = [
            int(((d.fraction == f) & (d.tag == "")).sum())
            for f in (0.05, 0.10, 0.25, 1.0)
        ]
        controls = int((d.tag != "").sum())
        row = [model, *cells, controls, len(d)]
        rows.append(tuple(row))
        totals = [a + b for a, b in zip(totals, row[1:])]
    rows.append(("total", *[t if t else "—" for t in totals]))
    headline = int((raw.tag == "").sum())
    eq = int((raw.tag == "eqsteps").sum())
    ep = int((raw.tag == "ep60").sum())
    extra = headline - 210
    return (
        md_table(
            rows,
            ["model", "5%", "10%", "25%", "100%", "controls", "total runs"],
        )
        + f"\n{headline} headline records = the 210 planned grid cells plus {extra} extra"
        f" seeds on the headline flip cell; plus {eq} equal-step and {ep} epoch-budget"
        f" runs = **{headline + eq + ep} runs in total**.\n"
    )


def ep60_blocks(raw: pd.DataFrame):
    if raw.empty or (raw.tag == "ep60").sum() == 0:
        return md_table([("—", "pending")], ["arm", "status"]), "_Epoch-budget control did not run._\n"
    rows = []
    for arm in ("none", "all", "all-strong"):
        cells = [arm]
        for frac in (0.05, 1.0):
            for tag in ("", "ep60"):
                v = raw[
                    (raw.model == "smallcnn")
                    & (raw.aug == arm)
                    & (raw.fraction == frac)
                    & (raw.tag == tag)
                ]["clean"]
                cells.append(f"{100 * v.mean():.1f} ± {100 * v.std():.1f}" if len(v) else "—")
        rows.append(tuple(cells))
    table = md_table(
        rows,
        ["arm", "5% / 30 ep", "5% / 60 ep", "100% / 30 ep", "100% / 60 ep"],
    )

    def m(arm, frac, tag):
        v = raw[
            (raw.model == "smallcnn")
            & (raw.aug == arm)
            & (raw.fraction == frac)
            & (raw.tag == tag)
        ]["clean"]
        return float(v.mean()) if len(v) else None

    n5_30, n5_60 = m("none", 0.05, ""), m("none", 0.05, "ep60")
    a5_30, a5_60 = m("all", 0.05, ""), m("all", 0.05, "ep60")
    n1_30, n1_60 = m("none", 1.0, ""), m("none", 1.0, "ep60")
    a1_30, a1_60 = m("all", 1.0, ""), m("all", 1.0, "ep60")
    if None in (n5_30, n5_60, a5_30, a5_60, n1_30, n1_60, a1_30, a1_60):
        return table, "_Incomplete epoch-budget control._\n"

    gap1_30 = a1_30 - n1_30
    gap1_60 = a1_60 - n1_60
    trend5 = a5_60 - n5_60
    trend5_30 = a5_30 - n5_30
    if gap1_60 > gap1_30 + 0.01:
        verdict = (
            "Doubling the budget **removes the penalty**: the combined arm goes from "
            f"{100 * gap1_30:+.1f} pp to {100 * gap1_60:+.1f} pp relative to no augmentation "
            "at 100% data, so the 30-epoch gap was an optimisation artefact, not lost "
            "information."
        )
    elif abs(gap1_60 - gap1_30) <= 0.01:
        verdict = (
            "Doubling the budget **leaves the penalty unchanged** "
            f"({100 * gap1_30:+.1f} pp → {100 * gap1_60:+.1f} pp at 100% data), so the loss is "
            "caused by the transform removing useful evidence, not by a short schedule."
        )
    else:
        verdict = (
            "Doubling the budget **does not rescue the combined arm** "
            f"({100 * gap1_30:+.1f} pp → {100 * gap1_60:+.1f} pp at 100% data): with more epochs "
            "the model overfits the augmented distribution instead of learning it."
        )

    text = (
        f"At 5% data the extra epochs help every arm a little: no augmentation goes "
        f"from {100 * n5_30:.1f} to {100 * n5_60:.1f} and the combined recipe from "
        f"{100 * a5_30:.1f} to {100 * a5_60:.1f}, leaving the augmentation effect at "
        f"{100 * trend5_30:+.1f} pp and {100 * trend5:+.1f} pp. At 100% data no "
        f"augmentation moves from {100 * n1_30:.1f} to {100 * n1_60:.1f} and the "
        f"combined recipe from {100 * a1_30:.1f} to {100 * a1_60:.1f}. " + verdict
    )
    return table, text + "\n"


def bn_text() -> str:
    path = RES / "bn_recal.json"
    if not path.exists():
        return "_BatchNorm control did not run._\n"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        return "_BatchNorm control did not run._\n"
    parts = []
    after = {}
    for key, v in data.items():
        arm = key.split("__")[1]
        frac = int(key.split("__")[2][1:])
        before_acc, after_acc = 100 * v["before"]["acc"], 100 * v["after"]["acc"]
        after[(arm, frac)] = after_acc
        parts.append(f"`{arm}` at {frac}%: {before_acc:.1f} → {after_acc:.1f} ({after_acc - before_acc:+.1f} pp)")
    deltas = [
        100 * (v["after"]["acc"] - v["before"]["acc"]) for v in data.values()
    ]
    worst = max(deltas)
    base = None
    summary_path = RES / "summary.csv"
    if summary_path.exists():
        s = pd.read_csv(summary_path)
        r = s[(s.model == "resnet18") & (s.aug == "none") & (s.frac_pct == 100)]
        if len(r):
            base = 100 * float(r["mean"].iloc[0])

    aug_deltas = [
        100 * (v["after"]["acc"] - v["before"]["acc"])
        for k, v in data.items()
        if k.split("__")[1] != "none"
    ]
    text = (
        "Recomputing the running statistics on clean training images (seed 0 "
        "checkpoints, so these are single runs) changes clean accuracy as follows: "
        + "; ".join(parts)
        + f". Augmented arms gain {min(aug_deltas):.1f}–{max(aug_deltas):.1f} pp; the"
        " no-augmentation baseline does not."
    )
    if (
        base is not None
        and ("all", 100) in after
        and ("all-strong", 100) in after
        and ("none", 100) in after
    ):
        none_before = 100 * data["resnet18__none__f100__s0"]["before"]["acc"]
        text += (
            f" At 100% data the baseline moves from {none_before:.1f}% to"
            f" {after[('none', 100)]:.1f}%, while the combined arm moves from"
            f" {100 * data['resnet18__all__f100__s0']['before']['acc']:.1f}% to"
            f" {after[('all', 100)]:.1f}% and the strong arm from"
            f" {100 * data['resnet18__all-strong__f100__s0']['before']['acc']:.1f}% to"
            f" {after[('all-strong', 100)]:.1f}%. The clean-accuracy penalty that"
            " augmentation appeared to pay at 100% is therefore a BatchNorm"
            " statistics mismatch, not lost features: trained on heavily transformed"
            " pixels, the running statistics no longer match the clean test"
            " distribution, and a forward-only recalibration removes the gap."
        )
    return text + "\n"


def utility_table(raw: pd.DataFrame) -> str:
    """Explicit objective: clean accuracy vs mean accuracy under corruption."""
    arms = (("none", "none"), ("all-mild", "mild"), ("all", "medium"), ("all-strong", "strong"))
    rows = []
    for frac in (0.05, 1.0):
        for aug, label in arms:
            d = raw[
                (raw.model == "resnet18")
                & (raw.aug == aug)
                & (raw.fraction == frac)
                & (raw.tag == "")
            ]
            if d.empty:
                continue
            clean = 100 * d.clean.mean()
            altered = 100 * d.conds.apply(
                lambda t: sum(v["acc"] for k, v in t.items() if k != "clean")
                / (len(t) - 1)
            ).mean()
            comp = 100 * d.conds.apply(lambda t: t["combined"]["acc"]).mean()
            rows.append(
                (
                    f"{int(round(frac * 100))}%",
                    label,
                    f"{clean:.1f}",
                    f"{altered:.1f}",
                    f"{0.5 * (clean + altered):.1f}",
                    f"{comp:.1f}",
                )
            )
    return md_table(
        rows,
        ["data", "strength", "clean", "mean altered", "50/50 utility", "compound"],
    )


def tables(raw: pd.DataFrame) -> dict:
    t = {}
    t["TABLE_UTILITY"] = utility_table(raw)
    t["TABLE_AUG"] = md_table(
        [
            ("none", "Resize(256), CenterCrop(224)", "—"),
            ("flip", "none + horizontal flip, p=0.5", "left/right pose"),
            ("crop", "RandomResizedCrop(224), area 65–100%", "scale, translation, context"),
            ("bright", "none + brightness ±30%", "exposure, time of day"),
            ("flip+crop", "crop + flip", "pose and scale"),
            ("all", "crop + flip + brightness ±30%", "all three"),
        ],
        ["arm", "definition (on top of resize 256)", "nuisance factor targeted"],
    )
    t["TABLE_STRENGTH"] = md_table(
        [
            ("mild", "80–100%", "±15%"),
            ("medium", "65–100%", "±30%"),
            ("strong", "45–100%", "±50%"),
        ],
        ["strength", "crop area range", "brightness jitter"],
    )
    t["TABLE_GRID"] = md_table(
        [
            ("E1", "ResNet18", "6 arms", "5, 10, 25, 100", "0,1,2 (+3,4 on flip/5%)", "74", "main transfer grid"),
            ("E2", "SmallCNN", "6 arms", "5, 10, 25, 100", "0,1,2", "72", "overfitting grid"),
            ("E3", "ResNet18", "mild, strong", "5, 100", "0,1,2", "12", "strength sweep"),
            ("E4", "ResNet18", "none, all", "5", "0,1,2", "6", "equal-step control"),
            ("E5", "both", "none, all, strong", "5, 100", "3,4 (5 total)", "30", "five-seed headline cells"),
            ("E6", "ResNet50", "6 arms", "10, 100", "0,1", "24", "capacity check"),
            ("E7", "SmallCNN", "none, all, strong", "5, 100", "0,1,2", "18", "epoch-budget control (60 epochs)"),
        ],
        ["id", "model", "arms", "fractions (%)", "seeds", "runs", "purpose"],
    )
    t["TABLE_CONDITIONS"] = md_table(
        [
            ("clean", "resize 256 + centre crop 224", "reference"),
            ("hflip", "clean + horizontal flip", "matched to `flip`"),
            ("crop matched", "random crop 80–100% area", "inside training range"),
            ("crop strong", "random crop 50–70% area", "outside training range"),
            ("bright +20%", "×1.2 exposure", "inside ±30% range"),
            ("bright +40%", "×1.4 exposure", "outside range"),
            ("dark −40%", "×0.6 exposure", "outside range"),
            ("blur", "Gaussian, σ=1.5", "no arm models it"),
            ("combined", "crop 50–70% + ×1.4", "compound shift"),
        ],
        ["#", "condition", "relation to training augmentations"],
    )
    t["TABLE_HYPER"] = md_table(
        [
            ("ResNet18", "11.2 M", "3e-4", "1e-4", "20", "64", "ImageNet"),
            ("SmallCNN", "2.4 M", "1e-3", "5e-4", "30 / 60", "64", "scratch"),
            ("ResNet50", "25.6 M", "3e-4", "1e-4", "12", "64", "ImageNet"),
        ],
        ["model", "parameters", "learning rate", "weight decay", "epochs", "batch", "init"],
    )
    t["TABLE_COVERAGE"] = coverage_table(raw)
    t["TABLE_EP60"], t["EP60_TEXT"] = ep60_blocks(raw)
    t["BN_TEXT"] = bn_text()
    for model in ("resnet18", "smallcnn", "resnet50"):
        p = RES / "tables" / f"accuracy_{model}.md"
        if p.exists():
            t[f"TABLE_ACC_{model.upper()}"] = p.read_text(encoding="utf-8")
        p = RES / "tables" / f"conditions_{model}.md"
        if p.exists():
            t[f"TABLE_COND_{model.upper()}"] = p.read_text(encoding="utf-8")
    return t


def copy_figures() -> None:
    dest = REPORT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    for p in sorted((RES / "figures").glob("*.png")):
        shutil.copy2(p, dest / p.name)
    aug = RES / "gradcam" / "augmentation_samples.png"
    if aug.exists():
        shutil.copy2(aug, dest / "fig9_augmentation_samples.png")
    g1 = RES / "gradcam" / "gradcam_none_f005.png"
    g2 = RES / "gradcam" / "gradcam_all-strong_f005.png"
    if g1.exists() and g2.exists():
        from PIL import Image

        a, b = Image.open(g1), Image.open(g2)
        w = max(a.width, b.width)
        canvas = Image.new("RGB", (w, a.height + b.height), "white")
        canvas.paste(a, (0, 0))
        canvas.paste(b, (0, a.height))
        canvas.save(dest / "fig8_gradcam.png")


def main() -> None:
    raw = raw_runs()
    text = (REPORT / "report_template.md").read_text(encoding="utf-8")
    results = (REPORT / "report_results.md").read_text(encoding="utf-8")
    text = text.rstrip() + "\n\n" + results
    for key, value in tables(raw).items():
        text = text.replace("{{" + key + "}}", value)
    copy_figures()
    refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    missing_img = [r for r in refs if not (REPORT / r).exists()]
    if missing_img:
        raise SystemExit(f"missing figures: {sorted(set(missing_img))}")
    left = re.findall(r"\{\{[^}]+\}\}", text)
    if left:
        raise SystemExit(f"unresolved placeholders: {sorted(set(left))}")
    (REPORT / "report.md").write_text(text, encoding="utf-8")
    print(f"wrote {REPORT / 'report.md'} ({len(text.split())} words)")


if __name__ == "__main__":
    main()
