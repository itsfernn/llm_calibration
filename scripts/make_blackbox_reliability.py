#!/usr/bin/env python3
"""Reliability diagrams for the black-box multi-hop runs.

Grid of one panel per (model, prompt) pair for a single dataset: equal-width
confidence bins, bar height = accuracy in the bin, bar opacity proportional to the
number of predictions in the bin, diagonal = perfect calibration. Correctness comes
from the union of exact match and LLM-judge approval, matching the metrics tables.

Unlike the single-run plots inherited from the legacy pipeline, every cell here is
produced from the same label convention as ``results/tables/verb_metrics_full.csv``
and the panels are directly comparable.

Usage:
    uv run python scripts/make_blackbox_reliability.py                 # all three datasets
    uv run python scripts/make_blackbox_reliability.py --dataset MuSiQue
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "mhqa"
FIGURES = ROOT / "results" / "figures"
THESIS_ASSETS = ROOT.parent / "thesis" / "assets"

LABEL_COL = "gpt_eval"
N_BINS = 10

MODEL_ORDER = ["DeepSeek-V3", "LLaMA-3.3-70B", "GPT-4o", "GPT-4o-mini"]
# model names as stored in data.json -> display names, identical to prepare_mhqa_tables.py
MODEL_MAPPING = {
    "DeepSeek-V3": "DeepSeek-V3",
    "Llama-3.3-70B": "LLaMA-3.3-70B",
    "gpt-4o": "GPT-4o",
    "gpt-4o-mini": "GPT-4o-mini",
}
PROMPT_MAPPING = {
    "direct": "Direct",
    "top-k": "Top-$k$",
    "cot": "CoT",
    "multistep": "Multi-Step",
}
PROMPT_ORDER = ["Direct", "Top-$k$", "CoT", "Multi-Step"]


def bin_stats(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-width bin statistics: mean confidence, accuracy, and bin occupancy."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin_left": edges[b],
                "bin_right": edges[b + 1],
                "mean_conf": float(conf[mask].mean()),
                "accuracy": float(correct[mask].mean()),
                "share": float(mask.mean()),
            }
        )
    return pd.DataFrame(rows)


def panel(ax, bins: pd.DataFrame, title: str, subtitle: str | None = None) -> None:
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="0.45", zorder=1)
    if bins.empty:
        ax.set_axis_off()
        return
    width = (bins["bin_right"] - bins["bin_left"]).mean() * 0.9
    alphas = (0.25 + 0.75 * bins["share"] / bins["share"].max()).to_numpy()
    for x, y, a in zip(bins["mean_conf"], bins["accuracy"], alphas):
        ax.bar(
            x,
            y,
            width=width,
            alpha=float(a),
            color="#4C72B0",
            edgecolor="black",
            linewidth=0.4,
            zorder=2,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)  # square plotting area
    ax.set_title(title, fontsize=9)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=8)
    ax.tick_params(labelsize=7)


def build(dataset: str, runs: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(
        len(MODEL_ORDER), len(PROMPT_ORDER),
        figsize=(9.6, 10.2), sharex=True, sharey=True,
    )
    for r, model in enumerate(MODEL_ORDER):
        for c, prompt in enumerate(PROMPT_ORDER):
            ax = axes[r, c]
            run = next(
                (
                    x
                    for x in runs
                    if x["dataset"] == dataset
                    and MODEL_MAPPING.get(x["model"], x["model"]) == model
                    and PROMPT_MAPPING.get(x["prompt"], x["prompt"]) == prompt
                ),
                None,
            )
            if run is None:
                ax.set_axis_off()
                continue
            df = pd.read_csv(DATA / run["csv_file"])
            bins = bin_stats(
                df["confidence"].to_numpy(float),
                df[LABEL_COL].to_numpy(int),
            )
            acc = df[LABEL_COL].mean()
            ece = float((bins["share"] * (bins["accuracy"] - bins["mean_conf"]).abs()).sum())
            panel(
                ax,
                bins,
                f"{prompt}  |  acc {acc:.2f}  ECE {ece:.2f}",
            )
    for r, model in enumerate(MODEL_ORDER):
        axes[r, 0].set_ylabel(model, fontsize=9)
    for c in range(len(PROMPT_ORDER)):
        axes[-1, c].set_xlabel("reported confidence", fontsize=8)
    fig.suptitle(
        f"Reliability on {dataset}: accuracy per equal-width confidence bin "
        f"(bar opacity = bin occupancy), correctness = exact match $\\cup$ judge",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="one dataset, default: all three")
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    THESIS_ASSETS.mkdir(parents=True, exist_ok=True)

    import json

    runs = json.loads((DATA / "data.json").read_text())
    datasets = [args.dataset] if args.dataset else ["HotpotQA", "MuSiQue", "2WikiMultihopQA"]

    for dataset in datasets:
        stem = f"bb_reliability_{dataset.lower().replace('-', '_')}"
        path = FIGURES / f"{stem}.png"
        build(dataset, runs, path)
        (THESIS_ASSETS / f"{stem}.png").write_bytes(path.read_bytes())
        print(f"wrote {path.name} and thesis/assets/{stem}.png")


if __name__ == "__main__":
    main()
