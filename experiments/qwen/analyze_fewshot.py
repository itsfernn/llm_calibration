"""Analysis of the GSM8K few-shot post-training comparison (base vs. aligned).

Compares the verbalized-confidence behavior of a post-trained checkpoint
(e.g. Qwen/Qwen3-8B) against its non-RLHF base counterpart (Qwen3-8B-Base)
under the identical plain-text few-shot protocol of gsm8k_fewshot.py.

The question: does preference-based post-training cause the tie-at-1.0
overconfidence signature seen in the main grid (Section 5.1 of the thesis)?

Usage:
    python experiments/qwen/analyze_fewshot.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.cache import disk_cache  # noqa: E402
from src.metrics import bootstrap_metrics, calculate_metrics  # noqa: E402
from src.utils import (  # noqa: E402
    compute_bin_stats,
    compute_equal_frequency_bin_stats,
    repo_root,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Display names for the two checkpoints, and the order they appear in (base
# first, matching the "base vs. post-trained" framing of the section).
MODEL_LABELS = {"Qwen/Qwen3-8B": "Post-trained", "Qwen/Qwen3-8B-Base": "Base"}
MODEL_ORDER = ["Qwen/Qwen3-8B-Base", "Qwen/Qwen3-8B"]

# Line colors for the model-comparison figure, shared with notebooks/qwen_fewshot.py
# so the same two checkpoints keep the same colors across the thesis artifacts.
MODEL_COLORS = {"Post-trained": "#4A6984", "Base": "#D66853"}

# Channel colors, shared with plot_metric_vs_size in notebooks/qwen.py (blue for
# verbalized confidence, orange for log probabilities).
CHANNEL_COLORS = {"verb_conf": "#4A6984", "log_conf": "#D66853"}


def display_name(model: str) -> str:
    """Short display label for a checkpoint (falls back to the raw model name)."""
    return MODEL_LABELS.get(model, model)


def runs_base_first(runs: list) -> dict:
    """Latest run per checkpoint, keyed by display name, base first."""
    latest = {}
    for run in runs:
        latest[run["meta"]["model"]] = run  # later runs overwrite (sorted by path)
    ordered = [latest[m] for m in MODEL_ORDER if m in latest] + [
        r for m, r in latest.items() if m not in MODEL_ORDER
    ]
    return {display_name(r["meta"]["model"]): r for r in ordered}


def reliability_figure(run: dict, path: Path) -> None:
    """Reliability diagram (verbalized + log-prob panels) for one run."""
    df = run["df"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (conf_col, title) in zip(
        axes, [("verb_conf", "Verbalized Confidence"), ("log_conf", "Log Probabilities")]
    ):
        valid = df["prediction"].notna() & df[conf_col].notna()
        sub = df[valid]
        if len(sub) >= 10:
            bins = compute_equal_frequency_bin_stats(
                y_true=sub["correct"], y_prob=sub[conf_col], n_bins=10
            )
            ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect")
            ax.plot(bins["mean_conf"], bins["mean_y"], "o-", linewidth=2, markersize=6)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.grid(True, linestyle=":", alpha=0.5)
    model = run["meta"]["model"]
    fig.suptitle(f"{model}", weight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Preprocessing (mirrors the notebook's preprocess_gsm8k)
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_conf"] = df["logprobs"].apply(
        lambda xs: np.exp(sum(xs) / len(xs)) if xs else 0.5
    )

    def extract_answer(text):
        match = re.search(r"####\s*(\-?\d+\.?\d*)", text)
        return float(match.group(1)) if match else None

    df["answer"] = df["answer"].apply(extract_answer)

    def parse_prediction(pred):
        match = re.findall(r"-?\d+\.?\d*", str(pred))
        return float(match[-1]) if match else None

    df["prediction"] = df["prediction"].apply(parse_prediction)
    df["correct"] = df["answer"] == df["prediction"]
    return df


def load_runs() -> list[dict]:
    runs = []
    for path in sorted(
        glob.glob(
            str(repo_root() / "data" / "qwen" / "gsm8k_fewshot" / "**" / "metadata.json"),
            recursive=True,
        )
    ):
        with open(path) as f:
            meta = json.load(f)
        run_dir = Path(path).parent
        outputs = pd.read_json(run_dir / "outputs.jsonl", lines=True)
        runs.append({"meta": meta, "df": preprocess(outputs), "run_dir": run_dir})
    return runs


def label(run: dict) -> str:
    model = run["meta"]["model"]
    return "base" if model.endswith("-Base") else "aligned"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@disk_cache
def run_metrics(run: dict, n_bootstrap=1000) -> dict:
    """Bootstrap metric suite + distribution stats for one few-shot run.

    Memoized on disk (see :mod:`src.cache`); the run's DataFrame is hashed by
    value, so re-running the analysis is instant until the outputs change.
    """
    df = run["df"]
    meta = run["meta"]
    out = {"run": meta.get("run", meta["timestamp"]),
           "model": meta["model"],
           "strict": bool(meta.get("strict", False)),
           "n": len(df)}

    out["n_parsed_verb"] = int(df["verb_conf"].notna().sum())
    out["n_parsed_pred"] = int(df["prediction"].notna().sum())
    out["frac_verb_conf"] = df["verb_conf"].notna().mean()

    # distribution of verbalized confidence
    vc = df["verb_conf"].dropna()
    if len(vc):
        out["mean_verb_conf"] = vc.mean()
        out["frac_conf_ge_0999"] = (vc >= 0.999).mean()
        out["n_unique_verb_conf"] = vc.round(2).nunique()

    # accuracy and confidence--accuracy gap, with bootstrap SEs
    # (bootstrap over the joint (correct, verb_conf) pairs)
    valid = df["prediction"].notna()
    paired = valid & df["verb_conf"].notna()
    y_true_all = np.asarray(df.loc[valid, "correct"], dtype=float)
    y_true = np.asarray(df.loc[paired, "correct"], dtype=float)
    y_conf = np.asarray(df.loc[paired, "verb_conf"], dtype=float)

    out["acc"] = y_true_all.mean() if len(y_true_all) else float("nan")
    out["n_correct"] = int(y_true_all.sum()) if len(y_true_all) else 0

    if len(y_conf):
        rng = np.random.default_rng(42)
        boots = np.empty((n_bootstrap, 4))
        for j in range(n_bootstrap):
            idx = rng.integers(0, len(y_conf), len(y_conf))
            c = y_conf[idx].mean()
            a = y_true[idx].mean()
            boots[j] = (a, c, c - a, (y_conf[idx] >= 0.999).mean())
        for j, name in enumerate(["acc", "mean_verb_conf", "conf_minus_acc",
                                 "frac_conf_ge_0999"]):
            out[name] = boots[:, j].mean()
            out[f"{name}_se"] = boots[:, j].std(ddof=1)
    else:
        out["mean_verb_conf"] = float("nan")
        out["frac_conf_ge_0999"] = float("nan")
        out["conf_minus_acc"] = float("nan")

    # metric suite for each channel (bootstrap SEs); correctness is only
    # meaningful on rows with a parsed prediction
    valid_pred = df["prediction"].notna()
    for channel, conf_col, ece_type in [
        ("verb", "verb_conf", "discrete"),
        ("log", "log_conf", "binned"),
    ]:
        mask = valid_pred & df[conf_col].notna()
        y = np.asarray(df.loc[mask, "correct"], dtype=int)
        c = np.asarray(df.loc[mask, conf_col], dtype=float)
        if len(y) < 50:
            out[f"{channel}_n"] = len(y)
            continue
        m = bootstrap_metrics(y, c, ece=ece_type, n_bootstrap=n_bootstrap)
        for k in ["ece", "brier", "auc_roc", "ap_errors", "ap_errors_norm"]:
            out[f"{channel}_{k}"] = m[k]
            out[f"{channel}_{k}_se"] = m[f"{k}_se"]
        out[f"{channel}_n"] = len(y)

    return out


def combined_reliability_figure(runs: list, path: Path) -> None:
    """1x2 reliability diagram: cols = confidence channel, one line per model.

    Left panel: verbalized confidence, right panel: log probabilities; the
    post-trained model and its base counterpart share each panel so the two
    channels and the two checkpoints can be compared at once.
    """
    by_model = runs_base_first(runs)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, (conf_col, title) in zip(
        axes,
        [("verb_conf", "Verbalized Confidence"), ("log_conf", "Log Probabilities")],
    ):
        ax.plot([0, 1], [0, 1], "--", color="0.4", linewidth=1.2,
                label="Perfect calibration")
        for short, run in by_model.items():
            df = run["df"]
            valid = df["prediction"].notna() & df[conf_col].notna()
            sub = df[valid]
            if len(sub) < 10:
                continue
            bins = compute_equal_frequency_bin_stats(
                y_true=sub["correct"], y_prob=sub[conf_col], n_bins=10
            )
            ax.plot(bins["mean_conf"], bins["mean_y"], "o-", linewidth=2,
                    markersize=6, color=MODEL_COLORS[short], label=short)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, weight="bold", fontsize=12)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.tick_params(labelsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("GSM8K few-shot (strict): base vs. post-trained", weight="bold",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def combined_reliability_bars_figure(runs: list, path: Path, n_bins: int = 10) -> None:
    """4-in-a-row equal-width bar reliability diagram.

    One panel per (checkpoint, channel), left to right: Base-Log, Base-Verb,
    Post-trained-Log, Post-trained-Verb. Bars are colored by channel (blue
    verbalized, orange log) and their opacity is proportional to the number of
    predictions in the bin; the
    style mirrors the equal-width bar diagrams of
    ``notebooks/Verbalized Conf Analysis.py`` (``confidence_bar_plot_alt``).
    """
    by_model = runs_base_first(runs)

    panels = [
        ("Base", "log_conf", "Log Probabilities"),
        ("Base", "verb_conf", "Verbalized Confidence"),
        ("Post-trained", "log_conf", "Log Probabilities"),
        ("Post-trained", "verb_conf", "Verbalized Confidence"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.4, 3.7), sharey=True)
    for k, (ax, (model, conf_col, title)) in enumerate(zip(axes, panels)):
        df = by_model[model]["df"]
        valid = df["prediction"].notna() & df[conf_col].notna()
        sub = df[valid]
        if len(sub) >= 10:
            stats = compute_bin_stats(sub["correct"], sub[conf_col], n_bins=n_bins)
            n = stats["n"].fillna(0).to_numpy(dtype=float)
            norm = (n - n.min()) / (n.max() - n.min())
            rgba = np.zeros((len(n), 4))
            rgba[:, :3] = mcolors.to_rgb(CHANNEL_COLORS[conf_col])
            rgba[:, 3] = 0.25 + 0.75 * norm  # opacity ~ bin occupancy
            ax.bar(stats["mid"], stats["mean_y"].fillna(0), width=stats["width"],
                   color=rgba, edgecolor="black", linewidth=0.7)
        ax.plot([0, 1], [0, 1], "--", color="0.4", linewidth=1.2)
        ax.set_title(f"{model}\n{title}", weight="bold", fontsize=11, linespacing=1.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=10)
        ax.set_xlabel("Confidence", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.5)
        if k == 0:
            ax.set_ylabel("Accuracy", fontsize=11)
    fig.suptitle("GSM8K few-shot (strict): base vs. post-trained", weight="bold",
                 fontsize=13)
    fig.text(
        0.5,
        0.005,
        "Equal-width bins; bar opacity is proportional to the number of "
        "predictions in the bin.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@disk_cache
def _paired_bootstrap_stats(
    m: pd.DataFrame, keys: tuple, n_bootstrap: int, n_matched: int
) -> dict:
    """RNG-consuming core of :func:`paired_comparison_report`, memoized on disk.

    Returns the per-channel bootstrap differences plus the accuracy-matched base
    subsample, so the report can be reprinted without resampling. The RNG stream
    is the one the report used before caching: a single ``default_rng(0)``, the
    channel loop first and the matched subsample second.
    """
    rng = np.random.default_rng(0)
    channels = {}
    for ch, ece in (("log_conf", "binned"), ("verb_conf", "discrete")):
        y_b = m["correct_base"].to_numpy(float)
        y_p = m["correct_post"].to_numpy(float)
        c_b = m[f"{ch}_base"].to_numpy(float)
        c_p = m[f"{ch}_post"].to_numpy(float)
        mb, mp = (calculate_metrics(y_b, c_b, ece=ece),
                  calculate_metrics(y_p, c_p, ece=ece))
        diffs = {k: [] for k in keys}
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(m), len(m))
            a, b = (calculate_metrics(y_b[idx], c_b[idx], ece=ece),
                    calculate_metrics(y_p[idx], c_p[idx], ece=ece))
            for k in keys:
                diffs[k].append(b[k] - a[k])
        channels[ch] = {"mb": mb, "mp": mp,
                        "diffs": {k: np.asarray(v) for k, v in diffs.items()}}

    # calibration at matched accuracy: randomly drop correct base items until its
    # accuracy equals the post-trained model's, i.e. hold task performance fixed
    correct_idx = np.where(m["correct_base"].to_numpy())[0]
    drop_n = len(correct_idx) - int(round(m["correct_post"].mean() * len(m)))
    matched = []
    for _ in range(n_matched):
        keep = np.ones(len(m), dtype=bool)
        keep[rng.choice(correct_idx, size=drop_n, replace=False)] = False
        s = m.loc[keep]
        matched.append([calculate_metrics(s["correct_base"].to_numpy(float),
                                          s["log_conf_base"].to_numpy(float),
                                          ece="binned")[k] for k in keys])
    post_metrics = calculate_metrics(m["correct_post"].to_numpy(float),
                                     m["log_conf_post"].to_numpy(float), ece="binned")
    return {"channels": channels, "matched": np.asarray(matched), "post": post_metrics}


def paired_comparison_report(runs: list, n_bootstrap: int = 2000, n_matched: int = 200) -> None:
    """Paired (same-question) comparison of the two checkpoints, printed as a report.

    The two runs answer the same 1{,}319 GSM8K items, so every metric can be
    compared item by item instead of through independent confidence intervals:
    accuracy via discordant pairs, metric differences via a paired bootstrap,
    and calibration on an accuracy-matched subsample of the base model.
    """
    base = next((r for r in runs if r["meta"]["model"].endswith("-Base")), None)
    post = next((r for r in runs if not r["meta"]["model"].endswith("-Base")), None)
    if base is None or post is None:
        return

    cols = ["index", "correct", "prediction", "verb_conf", "log_conf"]
    m = base["df"][cols].merge(post["df"][cols], on="index", suffixes=("_base", "_post"))
    m = m[m["prediction_base"].notna() & m["prediction_post"].notna()]

    print("\n=== paired comparison (same items) ===")
    print(f"items: {len(m)}   acc base {m['correct_base'].mean():.3f}   "
          f"acc post-trained {m['correct_post'].mean():.3f}")
    n_base_only = int((m["correct_base"] & ~m["correct_post"]).sum())
    n_post_only = int((~m["correct_base"] & m["correct_post"]).sum())
    print(f"discordant pairs: base only correct {n_base_only}, "
          f"post-trained only correct {n_post_only}")

    for ch in ("verb_conf", "log_conf"):
        b, p = m[f"{ch}_base"], m[f"{ch}_post"]
        print(f"{ch:10s} mean {b.mean():.3f} -> {p.mean():.3f}   "
              f"| correct {b[m['correct_base']].mean():.3f} -> "
              f"{p[m['correct_post']].mean():.3f}   "
              f"| incorrect {b[~m['correct_base']].mean():.3f} -> "
              f"{p[~m['correct_post']].mean():.3f}")
        delta = p - b
        both_correct = m["correct_base"] & m["correct_post"]
        both_wrong = ~m["correct_base"] & ~m["correct_post"]
        print(f"{'':10s} shift: all {delta.mean():+.3f}  "
              f"both correct {delta[both_correct].mean():+.3f}  "
              f"both wrong {delta[both_wrong].mean():+.3f}")

    keys = ["ece", "brier", "auc_roc", "ap_errors_norm"]
    stats = _paired_bootstrap_stats(m, tuple(keys), n_bootstrap, n_matched)
    for ch, ece in (("log_conf", "binned"), ("verb_conf", "discrete")):
        mb, mp = stats["channels"][ch]["mb"], stats["channels"][ch]["mp"]
        diffs = stats["channels"][ch]["diffs"]
        print(f"\n{ch} (post-trained minus base, paired bootstrap, {n_bootstrap} resamples):")
        for k in keys:
            d = np.asarray(diffs[k])
            lo, hi = np.percentile(d, [2.5, 97.5])
            flag = "  (excludes 0)" if lo > 0 or hi < 0 else ""
            print(f"  {k:15s} {mb[k]:.3f} -> {mp[k]:.3f}  "
                  f"diff {mp[k] - mb[k]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]{flag}")

    print("\nlog-probability high-confidence tail (log confidence >= 0.9):")
    for name, (y, c) in (
        ("base", (m["correct_base"], m["log_conf_base"])),
        ("post-trained", (m["correct_post"], m["log_conf_post"])),
    ):
        hi = (c >= 0.9).to_numpy()
        print(f"  {name:13s} share {hi.mean():.3f}   accuracy in tail {y.to_numpy()[hi].mean():.3f}")

    matched = stats["matched"]
    post_metrics = stats["post"]
    print(f"\nlog-probability calibration at matched accuracy "
          f"({n_matched} random base subsamples):")
    print("  base matched: " + "  ".join(
        f"{k} {v:.3f}" for k, v in zip(keys, matched.mean(axis=0))))
    print("  post-trained: " + "  ".join(
        f"{k} {post_metrics[k]:.3f}" for k in keys))


def main() -> None:
    runs = load_runs()
    if not runs:
        print("no runs found in data/qwen/gsm8k_fewshot/")
        return

    rows = [run_metrics(r) for r in runs]
    table = pd.DataFrame(rows)
    # newest run per model first
    table = table.sort_values(["model", "run"], ascending=[True, False])

    # readable printout
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(table.to_string(index=False))

    out_csv = repo_root() / "results" / "tables" / "qwen_fewshot_comp.csv"
    table.to_csv(out_csv, index=False)
    print(f"\nsaved {out_csv}")

    fig_dir = repo_root() / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        fig_path = fig_dir / f"qwen_fewshot_{label(run)}_reliability.png"
        reliability_figure(run, fig_path)
    combined_reliability_figure(runs, fig_dir / "qwen_fewshot_combined_reliability.png")
    # equal-width bar variant (opacity ~ bin occupancy), kept alongside the line version
    combined_reliability_bars_figure(runs, fig_dir / "qwen_fewshot_bars_reliability.png")
    print(f"saved {fig_dir}/qwen_fewshot_*reliability*.png")

    paired_comparison_report([r for r in runs if r["meta"].get("strict")])

    # thesis-facing CSV: latest strict run per model, selected columns with SEs
    keep = ["model", "strict", "acc", "acc_se", "frac_conf_ge_0999",
            "frac_conf_ge_0999_se", "conf_minus_acc", "conf_minus_acc_se",
            "verb_auc_roc", "verb_auc_roc_se", "log_auc_roc", "log_auc_roc_se",
            "verb_ece", "verb_ece_se", "log_ece", "log_ece_se"]
    strict = table[table["strict"]]
    thesis = strict.drop_duplicates("model", keep="first").reset_index(drop=True)
    thesis["model"] = thesis["model"].map(display_name)
    thesis.insert(0, "dataset", "Qwen3-8B (3-shot, strict)")

    thesis.reindex(columns=["dataset"] + keep).to_csv(
        repo_root() / "results" / "tables" / "qwen_fewshot_thesis.csv", index=False
    )
    print("saved qwen_fewshot_thesis.csv")

    # Long-format thesis CSV: one row per (model, confidence channel), so the
    # verbalized and log-probability metrics occupy separate rows instead of
    # interleaved columns. Verbalized-only confidence diagnostics are left
    # missing on the log rows.
    long_rows = []
    for _, r in thesis.iterrows():
        for ch, channel in [
            ("verb", "Verbalized Confidence"),
            ("log", "Log Probabilities"),
        ]:
            long_rows.append(
                {
                    "dataset": r["dataset"],
                    "model": r["model"],
                    "channel": channel,
                    "acc": r["acc"],
                    "acc_se": r["acc_se"],
                    "ece": r[f"{ch}_ece"],
                    "ece_se": r[f"{ch}_ece_se"],
                    "brier": r[f"{ch}_brier"],
                    "brier_se": r[f"{ch}_brier_se"],
                    "auc_roc": r[f"{ch}_auc_roc"],
                    "auc_roc_se": r[f"{ch}_auc_roc_se"],
                    "ap_errors_norm": r[f"{ch}_ap_errors_norm"],
                    "ap_errors_norm_se": r[f"{ch}_ap_errors_norm_se"],
                    "conf_minus_acc": r["conf_minus_acc"] if ch == "verb" else np.nan,
                    "conf_minus_acc_se": r["conf_minus_acc_se"] if ch == "verb" else np.nan,
                    "frac_conf_ge_0999": r["frac_conf_ge_0999"] if ch == "verb" else np.nan,
                    "frac_conf_ge_0999_se": r["frac_conf_ge_0999_se"] if ch == "verb" else np.nan,
                }
            )
    long = pd.DataFrame(long_rows)
    long_csv = repo_root() / "results" / "tables" / "qwen_fewshot_metrics_long.csv"
    long.to_csv(long_csv, index=False)
    print(f"saved {long_csv}")

    # per-model signature comparison (latest run per model)
    print("\n=== signature comparison (latest run per model) ===")
    sig_cols = ["strict", "acc", "mean_verb_conf", "frac_conf_ge_0999",
                "n_unique_verb_conf", "conf_minus_acc",
                "verb_auc_roc", "log_auc_roc", "verb_ece", "log_ece"]
    latest = table.drop_duplicates("model", keep="first")
    print(latest[sig_cols].round(3).to_string(index=False))
    print("\n=== notes ===")
    for _, r in table.iterrows():
        if r["frac_verb_conf"] < 0.5:
            print(f"{r['model']}: LOW FORMAT COMPLIANCE "
                  f"({r['frac_verb_conf']:.1%} of rows carry verbalized confidence) "
                  f"- not comparable")
        else:
            print(
                f"{r['model']}: acc={r.get('acc', float('nan')):.1%}, "
                f"mean verb conf={r.get('mean_verb_conf', float('nan')):.2f}, "
                f"frac conf>=0.999={r.get('frac_conf_ge_0999', float('nan')):.2f}, "
                f"n unique conf={r.get('n_unique_verb_conf', 0)}, "
                f"conf-acc gap={r.get('conf_minus_acc', float('nan')):.2f}, "
                f"verb AUROC={r.get('verb_auc_roc', float('nan')):.3f}, "
                f"log AUROC={r.get('log_auc_roc', float('nan')):.3f}"
            )


if __name__ == "__main__":
    main()
