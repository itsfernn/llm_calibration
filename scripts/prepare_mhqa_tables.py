#!/usr/bin/env python3
"""Rebuild the MHQA metrics table from the per-run CSV files.

Correctness convention
----------------------
A prediction counts as correct when it matches the reference exactly **or** when the
LLM judge accepted it. The per-run files store this in ``gpt_eval`` (verified: the
column is a superset of ``em``; 4 of 47,798 predictions differ in the other
direction). The thesis defines correctness this way in the experimental setup and
in the judge validation, so every metric below is computed against ``gpt_eval``.

Earlier revisions of this script patched a single column onto a table whose
metrics had been computed from exact match only, which understated accuracy and
therefore inflated the calibration error of every run. The full suite is now
recomputed here; the exact-match variant is kept next to the new table as
``verb_metrics_full_em.csv`` for comparison only.

Reported quantities
-------------------
Per run: accuracy, equal-width binned ECE, discrete ECE (the definition suited to
the tie-heavy verbalized support), Brier score, AUROC and normalized error-detection
AP, each with the standard error from 1,000 bootstrap resamples over questions
(seed 42). Descriptive columns (mean confidence, its gap to accuracy, share of
predictions at exactly 1.0, number of distinct confidence values, mean reasoning
steps) are added for the distribution analysis.

Usage:
    uv run python scripts/prepare_mhqa_tables.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import bootstrap_metrics  # noqa: E402

DATA = ROOT / "data" / "mhqa"
TABLE = ROOT / "results" / "tables" / "verb_metrics_full.csv"
LEGACY_LABEL_TABLE = ROOT / "results" / "tables" / "verb_metrics_full_em.csv"

LABEL_COL = "gpt_eval"
N_BOOTSTRAP = 1000
SEED = 42

# Display names, in the order the thesis table shows them.
MODEL_NAMES = {
    "DeepSeek-V3": "DeepSeek-V3",
    "Llama-3.3-70B": "LLaMA-3.3-70B",
    "gpt-4o": "GPT-4o",
    "gpt-4o-mini": "GPT-4o-mini",
}
# prompt values as stored in data.json -> values the table builder maps to display labels
PROMPT_NAMES = {
    "direct": "Direct",
    "top-k": "Top-k",
    "cot": "Chain of Thought",
    "multistep": "Multistep",
}
DATASET_ORDER = ["HotpotQA", "MuSiQue", "2WikiMultihopQA"]
MODEL_ORDER = ["DeepSeek-V3", "LLaMA-3.3-70B", "GPT-4o", "GPT-4o-mini"]

STEP_RE = re.compile(r"Step\s*\d+\s*:", re.IGNORECASE)


def shape_stats(df: pd.DataFrame) -> dict[str, float]:
    """Descriptive statistics of one run's confidence distribution."""
    conf = df["confidence"].astype(float)
    n_steps = df["response"].fillna("").map(lambda s: len(STEP_RE.findall(s)))
    return {
        "mean_conf": conf.mean(),
        "conf_minus_acc": conf.mean() - df[LABEL_COL].mean(),
        "share_conf_1": float((conf == 1.0).mean()),
        "share_conf_ge_0_99": float((conf >= 0.99).mean()),
        "n_unique_conf": int(conf.nunique()),
        "mean_steps": n_steps.mean(),
    }


def main() -> None:
    runs = json.loads((DATA / "data.json").read_text())

    if TABLE.exists() and not LEGACY_LABEL_TABLE.exists():
        shutil.copy(TABLE, LEGACY_LABEL_TABLE)
        print(f"kept the previous (exact-match) table as {LEGACY_LABEL_TABLE.name}")

    rows = []
    for i, run in enumerate(runs, 1):
        df = pd.read_csv(DATA / run["csv_file"])
        y_true = df[LABEL_COL].to_numpy().astype(int)
        y_conf = df["confidence"].to_numpy().astype(float)

        m = bootstrap_metrics(
            y_true,
            y_conf,
            ece="both",
            n_bootstrap=N_BOOTSTRAP,
            seed=SEED,
        )
        rows.append(
            {
                "ID": run["ID"],
                "dataset": run["dataset"],
                "model": MODEL_NAMES.get(run["model"], run["model"]),
                # display values; csv_to_latex_table maps "Multistep" -> Multi-Step etc.
                "prompt": PROMPT_NAMES.get(run["prompt"], run["prompt"]),
                "csv_file": run["csv_file"],
                **m,
                **shape_stats(df),
            }
        )
        print(f"[{i}/{len(runs)}] {run['model']:14s} {run['dataset']:16s} {run['prompt']:10s}"
              f" acc={m['acc']:.3f} ece={m['ece']:.3f} d_ece={m['d_ece']:.3f}")

    table = pd.DataFrame(rows)
    table["model"] = pd.Categorical(table["model"], MODEL_ORDER, ordered=True)
    table["dataset"] = pd.Categorical(table["dataset"], DATASET_ORDER, ordered=True)
    table = table.sort_values(["dataset", "model", "prompt"]).reset_index(drop=True)

    # column order: metadata, then metrics with their CIs/SEs, then descriptive stats
    meta = ["ID", "dataset", "model", "prompt", "csv_file"]
    metrics = ["acc", "ece", "d_ece", "brier", "auc_roc", "ap_errors_norm"]
    metric_cols = [
        col
        for name in metrics
        for col in (name, f"{name}_ci_lower", f"{name}_ci_upper", f"{name}_se")
        if col in table.columns
    ]
    extra = ["ap_errors", "ap_errors_ci_lower", "ap_errors_ci_upper", "ap_errors_se"]
    shape = ["mean_conf", "conf_minus_acc", "share_conf_1", "share_conf_ge_0_99",
             "n_unique_conf", "mean_steps"]
    table = table[[c for c in meta + metric_cols + extra + shape if c in table.columns]]

    table.to_csv(TABLE, index=False)
    print(f"\nwrote {TABLE} ({len(table)} runs, labels = {LABEL_COL})")
    print(table.groupby("prompt", observed=True)[["acc", "ece", "d_ece", "brier", "auc_roc",
                                                  "ap_errors_norm"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
