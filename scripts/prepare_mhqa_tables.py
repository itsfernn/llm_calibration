#!/usr/bin/env python3
"""Add the normalized error-detection AP to the MHQA metrics table.

``results/tables/verb_metrics_full.csv`` predates the normalized-AP definition
in ``src.metrics`` and only carries the raw ``ap_errors`` / ``ap_success``.
This script recomputes the bootstrap metric suite for every MHQA run using the
same inputs the table was built from (the exact-match label ``em`` and the
verbalized ``confidence``, 1{,}000 resamples, seed 42) and writes the
``ap_errors_norm`` and ``ap_errors_norm_se`` columns back into the CSV. All
other columns are left untouched, so the table stays comparable to the thesis
numbers generated from it before the normalization change.

Usage:
    uv run python scripts/prepare_mhqa_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import bootstrap_metrics  # noqa: E402

DATA = ROOT / "data" / "mhqa"
TABLE = ROOT / "results" / "tables" / "verb_metrics_full.csv"
N_BOOTSTRAP = 1000
SEED = 42


def main() -> None:
    runs = json.loads((DATA / "data.json").read_text())
    table = pd.read_csv(TABLE)

    norm_se: dict[str, float] = {}
    for run in runs:
        df = pd.read_csv(DATA / run["csv_file"])
        y_true = df["em"].to_numpy().astype(int)
        y_conf = df["confidence"].to_numpy().astype(float)
        m = bootstrap_metrics(
            y_true,
            y_conf,
            ece="binned",
            n_bootstrap=N_BOOTSTRAP,
            seed=SEED,
        )
        norm_se[run["ID"]] = m["ap_errors_norm_se"]

    # Point estimate derived from the table's own raw error AP and accuracy, so
    # each row stays internally consistent with the values already reported.
    table["ap_errors_norm"] = (
        table["ap_errors"] - (1.0 - table["acc"])
    ) / table["acc"]
    table["ap_errors_norm_se"] = table["ID"].map(norm_se)

    # keep the normalized columns next to the raw error AP for readability
    cols = list(table.columns)
    for col in ["ap_errors_norm", "ap_errors_norm_se"]:
        cols.remove(col)
    insert_at = cols.index("ap_errors_se") + 1
    cols[insert_at:insert_at] = ["ap_errors_norm", "ap_errors_norm_se"]
    table = table[cols]

    table.to_csv(TABLE, index=False)
    print(f"wrote {TABLE} with ap_errors_norm for {len(table)} runs")


if __name__ == "__main__":
    main()
