#!/usr/bin/env python3
"""Pooled averages over the 48 MHQA runs, for the summary table in Section 5.2.

The black-box analysis quotes averages across runs ("Multi-Step attains an ECE of
0.16 against 0.36 for the baselines pooled"). Those aggregates must be visible in
the thesis, not just in a script, so this produces one CSV with three groups:

* by prompt strategy, plus a pooled row over the three non-aggregating strategies
* by model
* by dataset

Uncertainty is the standard error of the mean across runs (``std / sqrt(n)``), which
is the right quantity for "average over configurations". It is *not* the bootstrap
standard error of a single run, and the table caption has to say so.

Usage:
    uv run python scripts/mhqa_strategy_summary.py

Then (see thesis/AGENTS.md):
    uv run python scripts/csv_to_latex_table.py results/tables/mhqa_strategy_summary.csv \
        --section group --subgroup subgroup --label row --label-header "" \
        --columns acc ece d_ece brier auc_roc ap_errors_norm \
        --subgroup-order all --font footnotesize --tabcolsep 3 \
        --caption "..." --no-note -o ../thesis/assets/tables/mhqa_strategy_summary.tex
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "tables" / "verb_metrics_full.csv"
OUT = ROOT / "results" / "tables" / "mhqa_strategy_summary.csv"

METRICS = ["acc", "ece", "d_ece", "brier", "auc_roc", "ap_errors_norm"]
PROMPT_ORDER = ["Direct", "Top-k", "Chain of Thought", "Multistep"]
PROMPT_DISPLAY = {
    "Direct": "Direct",
    "Top-k": "Top-k",
    "Chain of Thought": "Chain of Thought",
    "Multistep": "Multi-Step",
}


def aggregate(df: pd.DataFrame, group: str, row: str) -> dict[str, object]:
    out: dict[str, object] = {"group": group, "subgroup": "all", "row": row, "n_runs": len(df)}
    for metric in METRICS:
        values = df[metric].astype(float)
        out[metric] = values.mean()
        out[f"{metric}_se"] = values.std(ddof=1) / np.sqrt(len(values))
    return out


def main() -> None:
    table = pd.read_csv(TABLE)
    rows: list[dict[str, object]] = []

    by_prompt = "By prompt strategy"
    for prompt in PROMPT_ORDER:
        rows.append(aggregate(table[table.prompt == prompt], by_prompt, PROMPT_DISPLAY[prompt]))
    rows.append(
        aggregate(table[table.prompt != "Multistep"], by_prompt, "Baselines pooled")
    )

    by_model = "By model"
    for model, df in table.groupby("model", sort=False):
        rows.append(aggregate(df, by_model, str(model)))

    by_dataset = "By dataset"
    for dataset, df in table.groupby("dataset", sort=False):
        rows.append(aggregate(df, by_dataset, str(dataset)))

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT, index=False)

    pd.set_option("display.width", 160)
    print(f"wrote {OUT} ({len(summary)} rows)\n")
    print(summary[["group", "row", "n_runs", *METRICS]].round(3).to_string(index=False))

    # a few paired deltas the prose leans on
    ms = summary.loc[summary.row == "Multi-Step", METRICS].iloc[0]
    base = summary.loc[summary.row == "Baselines pooled", METRICS].iloc[0]
    print("\nMulti-Step vs pooled baselines")
    for metric in ["ece", "d_ece", "brier"]:
        print(f"  {metric:6s} {base[metric]:.3f} -> {ms[metric]:.3f}"
              f"  ({100 * (1 - ms[metric] / base[metric]):+.1f}% relative)")


if __name__ == "__main__":
    main()
