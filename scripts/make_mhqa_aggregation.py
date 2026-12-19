#!/usr/bin/env python3
"""Aggregation-function and reasoning-depth analysis for the Multi-Step runs.

Re-parses the per-step confidences from the raw ``response`` text and recombines the
same set of T+1 values three ways:

* product      ``c_final * prod(c_t)``   (the stream used in the thesis tables)
* arithmetic mean  ``mean(c)``
* geometric mean   ``exp(mean(log c))``

Because the three streams differ only in the combination function, they isolate the
effect of the aggregation from the effect of the underlying step scores.

Also reports calibration restricted to reasoning-depth bins, so the question "does a
longer chain calibrate better or worse" is answered per run rather than by pooling
predictions across runs.

Outputs
-------
``results/tables/mhqa_agg_function.csv``   metrics per run for the three functions
``results/tables/mhqa_agg_depth.csv``      ECE per run and depth bin
``thesis/assets/tables/mhqa_agg_function.tex``  (written by a companion call)
``results/figures/bb_aggregation.png``     ECE / Brier by function, and ECE vs depth

Usage:
    uv run python scripts/make_mhqa_aggregation.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import bootstrap_metrics, calculate_metrics  # noqa: E402

DATA = ROOT / "data" / "mhqa"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
THESIS_ASSETS = ROOT.parent / "thesis" / "assets"

LABEL_COL = "gpt_eval"
N_BOOTSTRAP = 1000
SEED = 42
CONF_RE = re.compile(r"Confidence:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)

MODEL_NAMES = {
    "DeepSeek-V3": "DeepSeek-V3",
    "Llama-3.3-70B": "LLaMA-3.3-70B",
    "gpt-4o": "GPT-4o",
    "gpt-4o-mini": "GPT-4o-mini",
}
DEPTH_BINS = [(1, 3), (4, 5), (6, 99)]


def parse_confidences(response: str) -> list[float]:
    """All confidence values in one response, in order (steps first, final last).

    Values are clipped to [0, 1]. One response in the LLaMA/2Wiki run writes
    "Confidence: 08", which the regex reads as 8.0; clipping keeps that single
    prediction at certainty instead of letting it dominate the product.
    """
    return [float(np.clip(float(x), 0.0, 1.0)) for x in CONF_RE.findall(response or "")]


def aggregate(functions: dict[str, float], how: str) -> float:
    values = np.array(functions["values"], dtype=float)
    if values.size == 0:
        return np.nan
    if how == "product":
        return float(np.prod(values))
    if how == "mean":
        return float(values.mean())
    if how == "geometric":
        return float(np.exp(np.log(np.clip(values, 1e-6, 1.0)).mean()))
    raise ValueError(how)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    runs = [r for r in json.loads((DATA / "data.json").read_text()) if r["prompt"] == "multistep"]

    metric_rows: list[dict] = []
    depth_rows: list[dict] = []

    for i, run in enumerate(runs, 1):
        df = pd.read_csv(DATA / run["csv_file"])
        y = df[LABEL_COL].to_numpy(int)
        parsed = [parse_confidences(s) for s in df["response"].fillna("")]
        values = [p for p in parsed if p]
        n_steps = np.array([max(len(p) - 1, 0) for p in parsed])

        for how in ("product", "mean", "geometric"):
            conf = np.array(
                [aggregate({"values": p}, how) if p else np.nan for p in parsed], dtype=float
            )
            ok = ~np.isnan(conf)
            m = bootstrap_metrics(
                y[ok], conf[ok], ece="both", n_bootstrap=N_BOOTSTRAP, seed=SEED
            )
            metric_rows.append(
                {
                    "model": MODEL_NAMES.get(run["model"], run["model"]),
                    "dataset": run["dataset"],
                    "function": how,
                    **m,
                    "mean_conf": float(conf[ok].mean()),
                }
            )

        # calibration by realised reasoning depth, computed within the run
        prod_conf = np.array(
            [np.prod(p) if p else np.nan for p in parsed], dtype=float
        )
        stored = df["confidence"].to_numpy(float)
        both = ~np.isnan(prod_conf)
        n_diff = int((np.abs(prod_conf[both] - stored[both]) > 0.01).sum())
        print(
            f"[{i}/{len(runs)}] {run['model']:14s} {run['dataset']:16s}"
            f" re-parsed {len(values)} responses, {n_diff} differ from the stored product"
        )
        for lo, hi in DEPTH_BINS:
            mask = (n_steps >= lo) & (n_steps <= hi) & ~np.isnan(prod_conf)
            if mask.sum() < 30:
                continue
            m = calculate_metrics(y[mask], prod_conf[mask], ece="binned")
            depth_rows.append(
                {
                    "model": MODEL_NAMES.get(run["model"], run["model"]),
                    "dataset": run["dataset"],
                    "depth_bin": f"{lo}--{hi}" if hi < 99 else f"{lo}+",
                    "n_pred": int(mask.sum()),
                    "acc": m["acc"],
                    "mean_conf": float(prod_conf[mask].mean()),
                    "ece": m["ece"],
                }
            )

    agg = pd.DataFrame(metric_rows)
    depth = pd.DataFrame(depth_rows)
    agg.to_csv(TABLES / "mhqa_agg_function.csv", index=False)
    depth.to_csv(TABLES / "mhqa_agg_depth.csv", index=False)

    print("\naggregation functions (mean over 12 runs)")
    print(
        agg.groupby("function")[["mean_conf", "acc", "ece", "d_ece", "brier", "auc_roc",
                                  "ap_errors_norm"]]
        .mean()
        .round(3)
        .to_string()
    )
    print("\ndepth bins (mean over contributing runs)")
    print(depth.groupby("depth_bin")[["acc", "mean_conf", "ece"]].mean().round(3).to_string())
    print("\nruns per depth bin:", depth.groupby("depth_bin").size().to_dict())

    # figure: calibration and sharpness of the three aggregation functions
    order = ["product", "mean", "geometric"]
    tick_labels = {"product": "product", "mean": "arithmetic\nmean", "geometric": "geometric\nmean"}
    colors = {"product": "#4C72B0", "geometric": "#55A868", "mean": "#C44E52"}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5))
    for ax, metric, name in [(axes[0], "ece", "ECE"), (axes[1], "brier", "Brier score")]:
        for j, fn in enumerate(order):
            vals = agg[agg.function == fn][metric].to_numpy()
            ax.scatter(j + rng.uniform(-0.08, 0.08, vals.size), vals, s=22, alpha=0.8,
                       color=colors[fn], zorder=2)
            ax.plot([j - 0.25, j + 0.25], [vals.mean()] * 2, color="black", lw=2, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([tick_labels[f] for f in order])
        ax.set_ylabel(name)
        ax.set_title(name, fontsize=10)
        ax.set_box_aspect(1)
        ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Aggregation function", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "bb_aggregation.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    (THESIS_ASSETS / "bb_aggregation.png").write_bytes((FIGURES / "bb_aggregation.png").read_bytes())
    plt.close(fig)
    print("\nwrote", FIGURES / "bb_aggregation.png")

    write_agg_tex(agg, THESIS_ASSETS / "tables" / "mhqa_agg_function.tex")
    write_depth_tex(depth, THESIS_ASSETS / "tables" / "mhqa_agg_depth.tex")


def write_agg_tex(agg: pd.DataFrame, out: Path) -> None:
    """One tabular for the three aggregation functions."""
    order = [("product", "Product"), ("mean", "Arithmetic mean"), ("geometric", "Geometric mean")]
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Aggregation} & \textbf{Mean conf.} & \textbf{Acc.} & \textbf{ECE} & "
        r"\textbf{D-ECE} & \textbf{Brier} & \textbf{AUROC} \\",
        r"\midrule",
    ]
    for key, label in order:
        row = agg[agg.function == key].mean(numeric_only=True)
        lines.append(
            f"    {label} & {row['mean_conf']:.3f} & {row['acc']*100:.1f}\\% & "
            f"{row['ece']:.3f} & {row['d_ece']:.3f} & {row['brier']:.3f} & {row['auc_roc']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", "}", ""]
    out.write_text("\n".join(lines))


def write_depth_tex(depth: pd.DataFrame, out: Path) -> None:
    """One tabular for calibration by realised reasoning depth."""
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Reasoning steps} & \textbf{Runs} & \textbf{Mean conf.} & "
        r"\textbf{Acc.} & \textbf{ECE} \\",
        r"\midrule",
    ]
    for bin_label, d in depth.groupby("depth_bin", sort=True):
        lines.append(
            f"    {bin_label} & {len(d)} & {d.mean_conf.mean():.3f} & "
            f"{d.acc.mean()*100:.1f}\\% & {d.ece.mean():.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", "}", ""]
    out.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
