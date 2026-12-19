#!/usr/bin/env python3
"""ECDF of the reported confidence for the four prompt strategies.

One panel per strategy, one line per dataset, pooled over the four models (the same
aggregation the marimo notebook uses for its "all models" view). The curve is drawn as
a step function, which is the honest shape for a score that takes few distinct values.

Figure size and font sizes are chosen for the printed width (the thesis includes it at
``\\textwidth``), so the labels come out at roughly 9pt instead of shrinking.

Usage:
    uv run python scripts/make_bb_ecdf.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mhqa"
FIGURES = ROOT / "results" / "figures"
ASSETS = ROOT.parent / "thesis" / "assets"

PROMPT_MAPPING = {
    "direct": "Direct",
    "top-k": "Top-$k$",
    "cot": "CoT",
    "multistep": "Multi-Step",
}
PROMPT_ORDER = ["Direct", "Top-$k$", "CoT", "Multi-Step"]
DATASET_ORDER = ["HotpotQA", "MuSiQue", "2WikiMultihopQA"]
DATASET_COLORS = {
    "HotpotQA": "#55A868",
    "MuSiQue": "#DD8452",
    "2WikiMultihopQA": "#4C72B0",
}

matplotlib.rcParams.update(
    {
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.9,
        "figure.dpi": 300,
    }
)


def ecdf_step(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values)
    y = np.arange(1, x.size + 1) / x.size
    return np.concatenate(([0.0], x)), np.concatenate(([0.0], y))


def main() -> None:
    runs = json.loads((DATA / "data.json").read_text())

    pooled: dict[tuple[str, str], list[np.ndarray]] = {}
    for run in runs:
        df = pd.read_csv(DATA / run["csv_file"])
        key = (PROMPT_MAPPING[run["prompt"]], run["dataset"])
        pooled.setdefault(key, []).append(df["confidence"].to_numpy(float))

    fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.95), sharex=True, sharey=True)

    for ax, prompt in zip(axes, PROMPT_ORDER):
        ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=1.0, color="0.55", zorder=1)
        for dataset in DATASET_ORDER:
            values = np.concatenate(pooled[(prompt, dataset)])
            x, y = ecdf_step(values)
            ax.step(x, y, where="post", lw=1.5, color=DATASET_COLORS[dataset], label=dataset)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(prompt)
        ax.set_xlabel("reported confidence")
        ax.grid(True, ls=":", lw=0.6, alpha=0.6)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_box_aspect(1)  # square plotting area, not just square data limits
    axes[0].set_ylabel("cumulative probability")

    fig.suptitle("Reported confidence by strategy and dataset", fontsize=10.5, y=0.975)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls=(0, (4, 3)), lw=1.0, color="0.55"))
    labels.append("uniform")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.045),
        handlelength=1.8,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.80, bottom=0.27, wspace=0.16)

    FIGURES.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "verb_conf_ecdf.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    (ASSETS / path.name).write_bytes(path.read_bytes())
    plt.close(fig)
    print(f"wrote {path} and thesis/assets/{path.name}")


if __name__ == "__main__":
    main()
