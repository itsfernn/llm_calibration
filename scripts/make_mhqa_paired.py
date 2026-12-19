#!/usr/bin/env python3
"""Paired method differences and the level diagnostic for the black-box analysis.

Three outputs, all derived from ``results/tables/verb_metrics_full.csv``:

1. ``mhqa_paired_diffs.csv`` / ``.tex``: median paired difference between two methods
   over the 12 model--dataset cells, with a Wilcoxon signed-rank p-value per metric.
   Each dataset draws from the same 1,000-question pool, but per-run coverage differs
   (863--1,000 questions, because failed generations are dropped), so the comparison is
   paired at the level of model--dataset cells, not by question.

2. ``mhqa_level_diag.csv`` / ``.tex``: the level diagnostic. For each cell, each
   un-aggregated stream is rescaled by one multiplicative constant so that its mean
   equals the mean of the Multi-Step stream on the same cell (clipped to [0, 1]).
   Comparing the ECE before and after that single scalar shows how much of the
   aggregation's calibration gain is a level correction.

3. ``bb_level_vs_ece.png``: |mean confidence - accuracy| against ECE, one point per run,
   the identity line, and the reason the un-aggregated streams have no calibration
   signal beyond their level.

Usage:
    uv run python scripts/make_mhqa_paired.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import bootstrap_metrics  # noqa: E402

DATA = ROOT / "data" / "mhqa"
TABLE = ROOT / "results" / "tables" / "verb_metrics_full.csv"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
ASSETS = ROOT.parent / "thesis" / "assets"
ASSET_TABLES = ASSETS / "tables"

LABEL_COL = "gpt_eval"
N_BOOTSTRAP = 1000
SEED = 42

MS, COT, DIR, TOP = "Multistep", "Chain of Thought", "Direct", "Top-k"
DISPLAY = {DIR: "Direct", TOP: "Top-$k$", COT: "CoT", MS: "Multi-Step"}
METRICS = {
    "acc": ("Acc. (pts)", 100.0, "max"),
    "ece": ("ECE", 1.0, "min"),
    "d_ece": ("D-ECE", 1.0, "min"),
    "brier": ("Brier", 1.0, "min"),
    "auc_roc": ("AUROC", 1.0, "max"),
    "ap_errors_norm": ("AP", 1.0, "max"),
}
COMPARISONS = [(MS, DIR), (MS, TOP), (MS, COT), (COT, DIR), (TOP, DIR)]


def pivot(metric: str) -> pd.DataFrame:
    t = pd.read_csv(TABLE)
    return t.pivot_table(index=["model", "dataset"], columns="prompt", values=metric)


# ---------------------------------------------------------------------------
# 1. paired differences
# ---------------------------------------------------------------------------

def paired_diffs() -> pd.DataFrame:
    rows = []
    for a, b in COMPARISONS:
        row = {"comparison": f"{DISPLAY[a]} $-$ {DISPLAY[b]}", "n_cells": 12}
        for metric, (label, scale, _) in METRICS.items():
            w = pivot(metric)
            diff = (w[a] - w[b]) * scale
            p = stats.wilcoxon(w[a], w[b]).pvalue
            better = int((diff < 0).sum() if METRICS[metric][2] == "min" else (diff > 0).sum())
            row[f"{metric}_median"] = diff.median()
            row[f"{metric}_p"] = p
            row[f"{metric}_better"] = better
        rows.append(row)
    return pd.DataFrame(rows)


def write_paired_tex(df: pd.DataFrame, out: Path) -> None:
    cols = [m for m in METRICS]
    header = " & ".join(
        [r"\textbf{Comparison}"] + [f"\\textbf{{{METRICS[m][0]}}}" for m in cols]
    ) + r" \\"
    lines = [
        r"{\scriptsize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for m in cols:
            scale = METRICS[m][1]
            val = row[f"{m}_median"]
            p = row[f"{m}_p"]
            fmt = f"{val:+.1f}" if scale == 100.0 else f"{val:+.3f}"
            cells.append(f"{fmt} ({p:.3f})")
        lines.append(f"    {row['comparison']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}", ""]
    out.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# 2. level diagnostic
# ---------------------------------------------------------------------------

def level_diag() -> pd.DataFrame:
    runs = json.loads((DATA / "data.json").read_text())
    files = {(r["model"], r["dataset"], r["prompt"]): r["csv_file"] for r in runs}
    data = {}
    for key, f in files.items():
        df = pd.read_csv(DATA / f)
        data[key] = (df["confidence"].to_numpy(float), df[LABEL_COL].to_numpy(int))

    raw_names = {DIR: "direct", TOP: "top-k", COT: "cot", MS: "multistep"}
    rows = []
    for strategy in (DIR, TOP, COT, MS):
        raw_ece, matched_ece, conf, acc = [], [], [], []
        for (model, dataset, prompt) in files:
            if prompt != raw_names[strategy]:
                continue
            c, y = data[(model, dataset, prompt)]
            target = data[(model, dataset, raw_names[MS])][0].mean()
            scaled = np.clip(c * (target / c.mean()), 0.0, 1.0)
            raw_ece.append(bootstrap_metrics(y, c, ece="binned", n_bootstrap=N_BOOTSTRAP,
                                             seed=SEED)["ece"])
            matched_ece.append(bootstrap_metrics(y, scaled, ece="binned",
                                                 n_bootstrap=N_BOOTSTRAP, seed=SEED)["ece"])
            conf.append(c.mean())
            acc.append(y.mean())
        rows.append(
            {
                "method": DISPLAY[strategy],
                "mean_conf": np.mean(conf),
                "acc": np.mean(acc),
                "gap": np.mean(conf) - np.mean(acc),
                "ece_raw": np.mean(raw_ece),
                "ece_level_matched": np.mean(matched_ece),
            }
        )
    return pd.DataFrame(rows)


def write_level_tex(df: pd.DataFrame, out: Path) -> None:
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Stream} & \textbf{Mean conf.} & \textbf{Accuracy} & \textbf{Conf.\ $-$ Acc.} & "
        r"\textbf{ECE} & \textbf{ECE, level-matched} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"    {r['method']} & {r['mean_conf']:.3f} & {r['acc']:.3f} & "
            f"{r['gap']:+.3f} & {r['ece_raw']:.3f} & {r['ece_level_matched']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", "}", ""]
    out.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# 3. level vs ECE figure
# ---------------------------------------------------------------------------

def level_figure() -> None:
    t = pd.read_csv(TABLE)
    order = [DIR, TOP, COT, MS]
    colors = {DIR: "#4C72B0", TOP: "#DD8452", COT: "#55A868", MS: "#C44E52"}
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="0.45", zorder=1)
    for prompt in order:
        d = t[t.prompt == prompt]
        ax.scatter(d["conf_minus_acc"].abs(), d["ece"], s=34, alpha=0.8,
                   color=colors[prompt], label=DISPLAY[prompt], zorder=2)
    pooled = stats.pearsonr(t["conf_minus_acc"].abs(), t["ece"])
    ax.set_xlabel(r"$|$mean confidence $-$ accuracy$|$")
    ax.set_ylabel("ECE (equal-width bins)")
    ax.set_title(f"Calibration error versus the overconfidence offset\n"
                 f"48 runs, $r = {pooled[0]:.3f}$", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0, 0.75)
    ax.set_box_aspect(1)  # square plotting area
    fig.tight_layout()
    path = FIGURES / "bb_level_vs_ece.png"
    fig.savefig(path, dpi=130)
    (ASSETS / "bb_level_vs_ece.png").write_bytes(path.read_bytes())
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    ASSET_TABLES.mkdir(parents=True, exist_ok=True)

    paired = paired_diffs()
    paired.to_csv(TABLES / "mhqa_paired_diffs.csv", index=False)
    write_paired_tex(paired, ASSET_TABLES / "mhqa_paired_diffs.tex")
    print(paired[["comparison"] + [f"{m}_median" for m in METRICS]].round(3).to_string(index=False))
    print(paired[["comparison"] + [f"{m}_p" for m in METRICS]].round(4).to_string(index=False))

    level = level_diag()
    level.to_csv(TABLES / "mhqa_level_diag.csv", index=False)
    write_level_tex(level, ASSET_TABLES / "mhqa_level_diag.tex")
    print()
    print(level.round(3).to_string(index=False))

    level_figure()


if __name__ == "__main__":
    main()
