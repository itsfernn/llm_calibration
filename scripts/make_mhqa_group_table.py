#!/usr/bin/env python3
"""Strategy means within each model and each dataset.

Section 5.2 quotes per-model and per-dataset values (for example the ECE reduction on
GPT-4o-mini, or the sign change of the confidence-accuracy gap across datasets). Those
numbers have to be visible in the thesis, so this emits one appendix table with every
group mean: four models x four strategies, then three datasets x four strategies.

Columns are the reported confidence level, accuracy, their gap, and the calibration and
discrimination metrics. The gap column is what makes the direction of miscalibration
readable (positive = overconfident).

Usage:
    uv run python scripts/make_mhqa_group_table.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "tables" / "verb_metrics_full.csv"
OUT_CSV = ROOT / "results" / "tables" / "mhqa_group_means.csv"
OUT_TEX = ROOT.parent / "thesis" / "assets" / "tables" / "mhqa_group_means.tex"
SHAPE_TEX = ROOT.parent / "thesis" / "assets" / "tables" / "mhqa_shape.tex"

PROMPT_ORDER = ["Direct", "Top-k", "Chain of Thought", "Multistep"]
PROMPT_LABELS = {
    "Direct": "Direct",
    "Top-k": "Top-$k$",
    "Chain of Thought": "CoT",
    "Multistep": "Multi-Step",
}
MODEL_ORDER = ["DeepSeek-V3", "LLaMA-3.3-70B", "GPT-4o", "GPT-4o-mini"]
DATASET_ORDER = ["HotpotQA", "MuSiQue", "2WikiMultihopQA"]
METRICS = ["mean_conf", "acc", "conf_minus_acc", "ece", "d_ece", "brier", "auc_roc"]


def group_means(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, col, order in [
        ("By model", "model", MODEL_ORDER),
        ("By dataset", "dataset", DATASET_ORDER),
    ]:
        for value in order:
            sub = t[t[col] == value]
            for prompt in PROMPT_ORDER:
                d = sub[sub.prompt == prompt]
                if d.empty:
                    continue
                row = {"group": group, "cell": str(value), "strategy": PROMPT_LABELS[prompt],
                       "n_runs": len(d)}
                for m in METRICS:
                    row[m] = d[m].astype(float).mean()
                rows.append(row)
    return pd.DataFrame(rows)


def write_tex(df: pd.DataFrame) -> None:
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{llcccccc}",
        r"\caption{Strategy means within each model and each dataset, all 48 runs, with "
        r"correctness from exact match plus LLM-judge approval. \emph{Conf.~$-$ Acc.} is the "
        r"mean reported confidence minus the accuracy of the same runs, so a positive value "
        r"marks overconfidence; ECE is the equal-width binned calibration error and D-ECE the "
        r"discrete calibration error. Values are means over the runs of each cell, without "
        r"standard errors; Table~\ref{tab:verb_metrics_full} reports the per-run estimates.}",
        r"\label{tab:mhqa_group_means} \\",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{Mean conf.} & \textbf{Acc.} & \textbf{Conf.\ $-$ Acc.} & "
        r"\textbf{ECE} & \textbf{D-ECE} & \textbf{Brier} & \textbf{AUROC} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{Mean conf.} & \textbf{Acc.} & \textbf{Conf.\ $-$ Acc.} & "
        r"\textbf{ECE} & \textbf{D-ECE} & \textbf{Brier} & \textbf{AUROC} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    first = True
    for group, block in df.groupby("group", sort=False):
        if not first:
            lines.append(r"\cmidrule{1-8}")
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textbf{{\large {group}}}}} \\")
        lines.append(r"\cmidrule{1-8}")
        first = False
        for cell, block2 in block.groupby("cell", sort=False):
            lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{cell}}}}} \\")
            for _, r in block2.iterrows():
                lines.append(
                    f"    {r['strategy']} & {r['mean_conf']:.3f} & {r['acc']*100:.1f}\\% & "
                    f"{r['conf_minus_acc']:+.3f} & {r['ece']:.3f} & {r['d_ece']:.3f} & "
                    f"{r['brier']:.3f} & {r['auc_roc']:.3f} \\\\"
                )
            lines.append(r"\addlinespace")
    lines += [r"\end{longtable}", "}", ""]
    OUT_TEX.write_text("\n".join(lines))


def write_shape_tex(t: pd.DataFrame) -> None:
    """Level and resolution of the four streams, one row each."""
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{Mean conf.} & \textbf{Share at $1.0$} & "
        r"\textbf{Distinct values} & \textbf{Reasoning steps} \\",
        r"\midrule",
    ]
    for prompt in PROMPT_ORDER:
        d = t[t.prompt == prompt]
        label = PROMPT_LABELS[prompt]
        lines.append(
            f"    {label} & {d.mean_conf.mean():.3f} & {d.share_conf_1.mean()*100:.1f}\\% & "
            f"{d.n_unique_conf.mean():.0f} & "
            + ("--" if d.mean_steps.mean() < 0.1 else f"{d.mean_steps.mean():.1f}")
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", "}", ""]
    SHAPE_TEX.write_text("\n".join(lines))
    print(f"wrote thesis/assets/tables/{SHAPE_TEX.name}")


def main() -> None:
    t = pd.read_csv(TABLE)
    df = group_means(t)
    df.to_csv(OUT_CSV, index=False)
    write_tex(df)
    write_shape_tex(t)
    print(f"wrote {OUT_CSV.name} and thesis/assets/tables/{OUT_TEX.name} ({len(df)} rows)")
    print(df[["group", "cell", "strategy", "mean_conf", "acc", "conf_minus_acc", "ece"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
