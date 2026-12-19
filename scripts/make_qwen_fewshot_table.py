#!/usr/bin/env python3
"""Regenerate the thesis table for the GSM8K few-shot post-training comparison.

Reads ``results/tables/qwen_fewshot_metrics_long.csv`` (written by
``experiments/qwen/analyze_fewshot.py``) and writes the LaTeX longtable for
Section "Post-Training: Base vs. Aligned" (Table 4 of the thesis).

Layout: the two confidence channels (verbalized confidence / log probabilities)
are the italic blocks and the two checkpoints (Instruct / Base) are the rows, so
each block reads as a channel-internal comparison of the post-trained model
against its base counterpart.

Usage:
    uv run python scripts/make_qwen_fewshot_table.py
    uv run python scripts/make_qwen_fewshot_table.py -o /tmp/table.tex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from csv_to_latex_table import DEFAULT_METRICS, build_table  # noqa: E402

CSV = ROOT / "results" / "tables" / "qwen_fewshot_metrics_long.csv"
DEFAULT_OUTPUT = ROOT.parent / "thesis" / "assets" / "tables" / "qwen_fewshot_comp.tex"

# column order of the table, by CSV metric name
METRIC_NAMES = ["acc", "ece", "brier", "auc_roc", "ap_errors_norm"]

# italic block order (raw values from the CSV), i.e. the confidence channels
CHANNEL_ORDER = ["Verbalized Confidence", "Log Probabilities"]

CAPTION = (
    "GSM8K few-shot comparison (3 exemplars, strict protocol, thinking disabled) of "
    "the non-RLHF Qwen3-8B base model against its post-trained counterpart, grouped "
    "by confidence stream. Both checkpoints answer the same questions, so accuracy "
    "is shared within a block. ECE uses the measure appropriate to each "
    "stream (discrete for verbalized confidence, binned for log probabilities); AP "
    "is the normalized error-detection Average Precision, "
    "$(\\mathrm{AP}_{\\mathrm{err}} - (1 - \\mathrm{acc}))/\\mathrm{acc}$, whose random "
    "baseline is $0$. Values are Estimate (SE) from 1{,}000 bootstrap resamples; bold "
    "marks the preferred value per metric within each confidence stream."
)

NOTE = (
    "Values are Estimate (SE). Bold indicates the best value for each metric "
    "within each confidence stream."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=CSV,
                        help=f"long-format metrics CSV (default: {CSV})")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT,
                        help=f"output .tex file (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    by_name = {m.name: m for m in DEFAULT_METRICS}

    tex = build_table(
        df,
        metrics=[by_name[n] for n in METRIC_NAMES],
        section_col="dataset",
        subgroup_col="channel",
        prompt_col="model",
        prompt_order=["Base", "Post-trained"],
        prompt_labels={},
        subgroup_order=CHANNEL_ORDER,
        se_suffix="_se",
        caption=CAPTION,
        label=args.output.stem,
        note=NOTE,
        label_header="Model",
        font="footnotesize",
        tabcolsep=3.0,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tex)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
