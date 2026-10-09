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

from src.metrics import bootstrap_metrics  # noqa: E402
from src.utils import compute_equal_frequency_bin_stats, repo_root  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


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

def run_metrics(run: dict, n_bootstrap=1000) -> dict:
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
    """2x2 reliability diagram: rows = model, cols = verb/log channel."""
    # latest (strict) run per model, ordered aligned then base
    latest = {}
    for run in runs:
        latest[run["meta"]["model"]] = run  # later runs overwrite (sorted by path)
    order = sorted(
        latest.values(),
        key=lambda r: 1 if r["meta"]["model"].endswith("-Base") else 0,
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6))
    for i, run in enumerate(order):
        df = run["df"]
        short = "Base" if run["meta"]["model"].endswith("-Base") else "Instruct"
        for j, (conf_col, title) in enumerate(
            [("verb_conf", "Verbalized Confidence"), ("log_conf", "Log Probabilities")]
        ):
            ax = axes[i, j]
            valid = df["prediction"].notna() & df[conf_col].notna()
            sub = df[valid]
            ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
            if len(sub) >= 10:
                bins = compute_equal_frequency_bin_stats(
                    y_true=sub["correct"], y_prob=sub[conf_col], n_bins=10
                )
                ax.plot(bins["mean_conf"], bins["mean_y"], "o-", linewidth=2,
                        markersize=6)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{short} - {title}", weight="bold")
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Accuracy")
            ax.grid(True, linestyle=":", alpha=0.5)
    fig.suptitle("GSM8K few-shot (strict): base vs. aligned", weight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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

    # reliability figures
    fig_dir = repo_root() / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        fig_path = fig_dir / f"qwen_fewshot_{label(run)}_reliability.png"
        reliability_figure(run, fig_path)
    combined_reliability_figure(runs, fig_dir / "qwen_fewshot_combined_reliability.png")
    print(f"saved {fig_dir}/qwen_fewshot_*_reliability.png")

    # thesis-facing CSV: latest strict run per model, selected columns with SEs
    keep = ["model", "strict", "acc", "acc_se", "frac_conf_ge_0999",
            "frac_conf_ge_0999_se", "conf_minus_acc", "conf_minus_acc_se",
            "verb_auc_roc", "verb_auc_roc_se", "log_auc_roc", "log_auc_roc_se",
            "verb_ece", "verb_ece_se", "log_ece", "log_ece_se"]
    strict = table[table["strict"]]
    thesis = strict.drop_duplicates("model", keep="first").reset_index(drop=True)
    thesis["model"] = thesis["model"].map(
        lambda m: "Base" if m.endswith("-Base") else "Instruct")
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
