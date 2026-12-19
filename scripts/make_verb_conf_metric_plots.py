#!/usr/bin/env python3
"""Bubble plots for the MHQA verbalized-confidence metrics used in the thesis.

One panel per metric, one point per run (jittered within its prompt), point area
proportional to the bootstrap standard error of that run.

The values are read from ``results/tables/verb_metrics_full.csv`` rather than
recomputed, so the figures and the thesis table cannot drift apart. Regenerate the
table first:

    uv run python scripts/prepare_mhqa_tables.py
    uv run python scripts/make_verb_conf_metric_plots.py

Correctness labels come from the table (exact match plus LLM-judge approval).

Usage:
    uv run python scripts/make_verb_conf_metric_plots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLE = ROOT / "results" / "tables" / "verb_metrics_full.csv"
FIGURES = ROOT / "results" / "figures"
THESIS_ASSETS = ROOT.parent / "thesis" / "assets"

# CSV value -> label shown in the figure and used in the thesis prose
PROMPT_MAPPING = {
    "Direct": "Direct",
    "Top-k": "Top-$k$",
    "Chain of Thought": "CoT",
    "Multistep": "Multi-Step",
}
PROMPT_ORDER = ["Direct", "Top-$k$", "CoT", "Multi-Step"]

# metric column -> (figure file stem, axis label)
METRICS = {
    "ece": ("verb_conf_ece", "Expected Calibration Error (binned)"),
    "d_ece": ("verb_conf_d_ece", "Discrete Calibration Error"),
    "brier": ("verb_conf_brier", "Brier Score"),
    "auc_roc": ("verb_conf_auroc", "AUROC"),
    "ap_errors_norm": ("verb_conf_ap_errors", "Normalized AP (Errors)"),
}


def load_metrics() -> pd.DataFrame:
    """Read the run-level metrics table produced by prepare_mhqa_tables.py."""
    if not TABLE.exists():
        sys.exit(f"missing {TABLE}; run scripts/prepare_mhqa_tables.py first")
    df = pd.read_csv(TABLE)
    df["prompt"] = df["prompt"].map(PROMPT_MAPPING)
    missing = set(PROMPT_ORDER) - set(df["prompt"])
    if missing:
        sys.exit(f"unmapped prompt values in {TABLE}: {sorted(missing)}")
    return df


def bubble_plot(metrics_df: pd.DataFrame, metric: str, label: str, out: Path) -> None:
    """One jittered bubble plot per metric, sized by the bootstrap SE."""
    df_plot = metrics_df.copy()
    prompt_map = {p: i for i, p in enumerate(PROMPT_ORDER)}
    df_plot["x_pos"] = df_plot["prompt"].map(prompt_map)

    rng = np.random.default_rng(42)  # deterministic jitter, independent of run order
    df_plot["x_jittered"] = df_plot["x_pos"] + rng.uniform(
        -0.1, 0.1, size=len(df_plot)
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    sns.scatterplot(
        data=df_plot,
        x="x_jittered",
        y=metric,
        hue="prompt",
        hue_order=PROMPT_ORDER,
        legend=False,
        alpha=0.6,
        size=f"{metric}_se",
        sizes=(20, 200),
        ax=ax,
    )

    ax.set_xticks(range(len(PROMPT_ORDER)))
    ax.set_xticklabels(PROMPT_ORDER)
    ax.set_xlabel("")
    ax.set_ylabel(label)
    ax.set_title(label)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def bubble_grid(metrics_df: pd.DataFrame, out: Path) -> None:
    """One 2x2 grid with all four metrics, sized for the printed page."""
    matplotlib.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "figure.dpi": 300,
        }
    )
    short = {"Direct": "Direct", "Top-$k$": "Top-$k$", "CoT": "CoT", "Multi-Step": "Multi-Step"}
    colors = {"Direct": "#4C72B0", "Top-$k$": "#DD8452", "CoT": "#55A868", "Multi-Step": "#C44E52"}
    panels = [
        ("ece", "(a) ECE", 0.0, 0.65),
        ("brier", "(b) Brier score", 0.15, 0.57),
        ("auc_roc", "(c) AUROC", 0.60, 0.80),
        ("ap_errors_norm", "(d) normalized error AP", 0.00, 0.58),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.2))
    rng = np.random.default_rng(42)
    size_ref = 0.012
    for ax, (metric, title, lo, hi) in zip(axes.ravel(), panels):
        for j, prompt in enumerate(PROMPT_ORDER):
            d = metrics_df[metrics_df.prompt == prompt]
            se = d[f"{metric}_se"].to_numpy(float)
            ax.scatter(
                j + rng.uniform(-0.12, 0.12, len(d)),
                d[metric].to_numpy(float),
                s=8 + 900 * se,
                alpha=0.75,
                color=colors[prompt],
                linewidths=0.4,
                edgecolors="white",
                zorder=3,
            )
            ax.plot([j - 0.28, j + 0.28], [d[metric].mean()] * 2, color="black", lw=1.8, zorder=4)
        ax.set_xticks(range(len(PROMPT_ORDER)))
        ax.set_xticklabels([short[p] for p in PROMPT_ORDER])
        ax.set_title(title)
        ax.set_ylim(lo, hi)
        ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_box_aspect(1)
    axes[0, 0].set_ylabel("lower is better")
    axes[0, 1].set_ylabel("lower is better")
    axes[1, 0].set_ylabel("higher is better")
    axes[1, 1].set_ylabel("higher is better")
    handles = [
        plt.scatter([], [], s=8 + 900 * v, color="0.55", alpha=0.75, edgecolors="white",
                    linewidths=0.4, label=f"{v:.3f}")
        for v in (0.010, 0.030, 0.060)
    ]
    fig.legend(
        handles,
        ["SE 0.010", "SE 0.030", "SE 0.060"],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        handletextpad=1.2,
        columnspacing=2.0,
    )
    fig.suptitle("Per-run metrics with bootstrap standard error", fontsize=10)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.91, bottom=0.12, wspace=0.28, hspace=0.28)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    THESIS_ASSETS.mkdir(parents=True, exist_ok=True)

    metrics_df = load_metrics()
    print(f"read {len(metrics_df)} runs from {TABLE.name}")

    for metric, (stem, label) in METRICS.items():
        figure_path = FIGURES / f"{stem}.png"
        bubble_plot(metrics_df, metric, label, figure_path)
        (THESIS_ASSETS / f"{stem}.png").write_bytes(figure_path.read_bytes())
        print(f"wrote {figure_path.name} and thesis/assets/{stem}.png")

    bubble_grid(metrics_df, FIGURES / "bb_metric_bubbles.png")
    (THESIS_ASSETS / "bb_metric_bubbles.png").write_bytes(
        (FIGURES / "bb_metric_bubbles.png").read_bytes()
    )
    print("wrote bb_metric_bubbles.png and thesis/assets/bb_metric_bubbles.png")

    # the thesis table quotes these; keep them on screen for a quick cross-check
    print()
    print(
        metrics_df.groupby("prompt")[["acc", "ece", "d_ece", "brier", "auc_roc",
                                      "ap_errors_norm"]]
        .mean()
        .reindex(PROMPT_ORDER)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
