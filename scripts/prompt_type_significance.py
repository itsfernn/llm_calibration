#!/usr/bin/env python3
"""Paired significance tests for the verbalization-format (prompt type) effect.

Compares the three prompt-type runs (integer, float, linguistic) on the same
GSM8K questions, so every comparison is paired by question:

- accuracy            : exact McNemar test on the discordant 2x2 table
- ECE / Brier / AUROC / normalized AP : paired bootstrap over question indices
  (the same resample is used for both conditions), reported as a two-sided
  bootstrap z-test plus a 95% percentile interval on the difference.

Metrics are computed with ``src.metrics.calculate_metrics`` (discrete ECE for
verbalized confidence, the convention used throughout the thesis).

Usage:
    uv run python scripts/prompt_type_significance.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cache import disk_cache  # noqa: E402
from src.metrics import calculate_metrics  # noqa: E402

DATA = ROOT / "data" / "qwen" / "gsm8k" / "additional"
TYPE_LABELS = {"int": "Integer", "float": "Float", "string": "Linguistic"}
METRICS = ["ece", "brier", "auc_roc", "ap_errors_norm"]
PAIRS = [("Integer", "Float"), ("Integer", "Linguistic"), ("Float", "Linguistic")]
N_BOOTSTRAP = 2000
SEED = 42


def parse_number(text, last: bool):
    matches = re.findall(r"-?\d+\.?\d*", str(text))
    if not matches:
        return np.nan
    return float(matches[-1] if last else matches[0])


def gold_number(text):
    """GSM8K gold answer: the number after the '####' marker."""
    match = re.search(r"####\s*(-?\d+\.?\d*)", str(text))
    return float(match.group(1)) if match else np.nan


def load_runs() -> dict[str, pd.DataFrame]:
    runs: dict[str, pd.DataFrame] = {}
    for meta_path in sorted(DATA.glob("run_*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        if "prompt_types" not in (meta.get("tags") or []):
            continue
        out = pd.read_json(meta_path.parent / "outputs.jsonl", lines=True)
        out["y_true"] = (
            out["answer"].apply(gold_number)
            == out["prediction"].apply(lambda p: parse_number(p, last=True))
        ).astype(int)
        out["y_conf"] = pd.to_numeric(out["verb_conf"], errors="coerce")
        out = out[out["y_conf"].notna()].sort_values("index").reset_index(drop=True)
        runs[TYPE_LABELS[meta["type"]]] = out
    return runs


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, int, float]:
    """Exact McNemar test: returns (a right/b wrong, a wrong/b right, p)."""
    n01 = int(((a["y_true"] == 1) & (b["y_true"] == 0)).sum())
    n10 = int(((a["y_true"] == 0) & (b["y_true"] == 1)).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue


@disk_cache
def paired_bootstrap(
    a: pd.DataFrame,
    b: pd.DataFrame,
    metric: str,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float, float, float, float]:
    """Paired bootstrap of metric(a) - metric(b) over the same question resamples.

    Memoized on disk (see :mod:`src.cache`).
    """
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_bootstrap)
    ya = a["y_true"].to_numpy()
    ca = a["y_conf"].to_numpy()
    yb = b["y_true"].to_numpy()
    cb = b["y_conf"].to_numpy()
    for i in range(n_bootstrap):
        s = rng.integers(0, n, n)
        ma = calculate_metrics(ya[s], ca[s], ece="discrete")[metric]
        mb = calculate_metrics(yb[s], cb[s], ece="discrete")[metric]
        diffs[i] = ma - mb
    mean = float(diffs.mean())
    se = float(diffs.std(ddof=1))
    lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
    p = 2 * (1 - norm.cdf(abs(mean / se))) if se > 0 else 1.0
    return mean, se, lo, hi, p


@disk_cache
def permutation_test(
    df: pd.DataFrame, metric: str, n: int = N_BOOTSTRAP, seed: int = SEED
) -> tuple[float, float, float, float]:
    """Permutation test of one condition against chance (random ranking).

    Scores are shuffled across questions, so the null keeps the accuracy and the
    tie structure of the observed scores. One-sided: higher AUROC / AP is better.
    Memoized on disk (see :mod:`src.cache`).
    """
    y = df["y_true"].to_numpy()
    c = df["y_conf"].to_numpy()
    obs = calculate_metrics(y, c, ece="discrete")[metric]
    rng = np.random.default_rng(seed)
    null = np.array(
        [
            calculate_metrics(y, rng.permutation(c), ece="discrete")[metric]
            for _ in range(n)
        ]
    )
    lo, hi = (float(x) for x in np.percentile(null, [2.5, 97.5]))
    p = float((np.sum(null >= obs) + 1) / (n + 1))
    return float(obs), lo, hi, p


def main() -> None:
    runs = load_runs()
    for name, df in runs.items():
        print(f"{name:>10}: N={len(df)}, acc={df['y_true'].mean():.4f}")

    print("\n=== Accuracy: exact McNemar test ===")
    for a_name, b_name in PAIRS:
        n01, n10, p = mcnemar(runs[a_name], runs[b_name])
        print(f"{a_name:>10} vs {b_name:<10} p={p:.4f}  (only {a_name} correct: {n01}, only {b_name} correct: {n10})")

    print("\n=== Metrics: paired bootstrap difference (same resamples) ===")
    rows = []
    for a_name, b_name in PAIRS:
        n01, n10, p_acc = mcnemar(runs[a_name], runs[b_name])
        rows.append(
            {
                "A": a_name,
                "B": b_name,
                "metric": "acc",
                "test": "mcnemar",
                "diff": runs[a_name]["y_true"].mean() - runs[b_name]["y_true"].mean(),
                "se": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p": p_acc,
            }
        )
        for metric in METRICS:
            mean, se, lo, hi, p = paired_bootstrap(runs[a_name], runs[b_name], metric)
            rows.append(
                {
                    "A": a_name,
                    "B": b_name,
                    "metric": metric,
                    "test": "paired_bootstrap",
                    "diff": mean,
                    "se": se,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p": p,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "tables" / "prompt_type_significance.csv", index=False)
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(
            table.to_string(
                index=False,
                formatters={
                    "diff": "{:+.4f}".format,
                    "se": "{:.4f}".format,
                    "ci_low": "{:+.4f}".format,
                    "ci_high": "{:+.4f}".format,
                    "p": "{:.4f}".format,
                },
            )
        )

    print("\n=== Discrimination vs. chance: permutation test (scores shuffled) ===")
    chance_rows = []
    for name, df in runs.items():
        for metric in ["auc_roc", "ap_errors_norm"]:
            obs, lo, hi, p = permutation_test(df, metric)
            chance_rows.append(
                {
                    "format": name,
                    "metric": metric,
                    "value": obs,
                    "null_low": lo,
                    "null_high": hi,
                    "p": p,
                }
            )
    chance = pd.DataFrame(chance_rows)
    with pd.option_context("display.width", 140):
        print(
            chance.to_string(
                index=False,
                formatters={
                    "value": "{:.4f}".format,
                    "null_low": "{:.4f}".format,
                    "null_high": "{:.4f}".format,
                    "p": "{:.4f}".format,
                },
            )
        )
    chance.to_csv(
        ROOT / "results" / "tables" / "prompt_type_vs_chance.csv", index=False
    )

    n_tests = int((table["test"] == "paired_bootstrap").sum())
    bonferroni = 0.05 / n_tests
    sig = table[table["p"] < 0.05]
    print(
        f"\n{len(sig)}/{n_tests} paired tests at p<0.05; "
        f"Bonferroni threshold 0.05/{n_tests} = {bonferroni:.4f}; "
        f"{int((table['p'] < bonferroni).sum())} survive Bonferroni."
    )


if __name__ == "__main__":
    main()
