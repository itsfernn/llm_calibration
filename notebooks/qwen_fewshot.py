import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")

with app.setup:
    import glob
    import json
    import re
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd

    import matplotlib.pyplot as plt
    import seaborn as sns

    from src.metrics import bootstrap_metrics
    from src.utils import compute_equal_frequency_bin_stats, repo_root

    CUSTOM_PALETTE = ["#4A6984", "#D66853", "#619B8A", "#D9A05B"]
    sns.set_theme(
        style="whitegrid",
        palette=CUSTOM_PALETTE,
        rc={
            "axes.edgecolor": "#D3D3D3",
            "grid.color": "#EAEAEA",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        },
    )


@app.function
def preprocess_gsm8k(df):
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


@app.function
def load_runs():
    """Load and preprocess all runs in data/qwen/gsm8k_fewshot/."""
    runs = []
    for path in sorted(
        glob.glob(
            str(repo_root() / "data" / "qwen" / "gsm8k_fewshot" / "**" / "metadata.json"),
            recursive=True,
        )
    ):
        with open(path) as f:
            meta = json.load(f)
        outputs = pd.read_json(Path(path).parent / "outputs.jsonl", lines=True)
        preprocess_gsm8k(outputs)
        runs.append({"meta": meta, "df": outputs})
    return runs


@app.function
def compute_metrics(runs, n_bootstrap=1000):
    """Bootstrap metric suite per run (mirrors experiments/qwen/analyze_fewshot.py)."""
    rows = []
    for run in runs:
        df = run["df"]
        meta = run["meta"]
        row = {
            "timestamp": meta["timestamp"],
            "model": meta["model"],
            "strict": bool(meta.get("strict", False)),
            "n": len(df),
        }

        row["frac_verb_conf"] = df["verb_conf"].notna().mean()

        valid = df["prediction"].notna()
        paired = valid & df["verb_conf"].notna()
        yt_all = df.loc[valid, "correct"].astype(float).to_numpy()
        yt = df.loc[paired, "correct"].astype(float).to_numpy()
        yc = df.loc[paired, "verb_conf"].astype(float).to_numpy()

        row["acc"] = yt_all.mean() if len(yt_all) else float("nan")
        row["n_correct"] = int(yt_all.sum()) if len(yt_all) else 0
        if len(yc):
            row["mean_verb_conf"] = yc.mean()
            row["frac_conf_ge_0999"] = (yc >= 0.999).mean()
            row["conf_minus_acc"] = yc.mean() - yt.mean()
            row["n_unique_verb_conf"] = len(np.unique(np.round(yc, 2)))
            rng = np.random.default_rng(42)
            boots = np.empty((n_bootstrap, 4))
            for j in range(n_bootstrap):
                idx = rng.integers(0, len(yc), len(yc))
                a = yt[idx].mean()
                c = yc[idx].mean()
                boots[j] = (a, c, c - a, (yc[idx] >= 0.999).mean())
            for j, name in enumerate(
                ["acc", "mean_verb_conf", "conf_minus_acc", "frac_conf_ge_0999"]
            ):
                row[f"{name}_se"] = boots[:, j].std(ddof=1)
        else:
            for name in ["mean_verb_conf", "frac_conf_ge_0999", "conf_minus_acc"]:
                row[name] = float("nan")

        for channel, conf_col, ece_type in [
            ("verb", "verb_conf", "discrete"),
            ("log", "log_conf", "binned"),
        ]:
            mask = valid & df[conf_col].notna()
            y = df.loc[mask, "correct"].astype(int).to_numpy()
            c = df.loc[mask, conf_col].astype(float).to_numpy()
            if len(y) >= 50:
                m = bootstrap_metrics(y, c, ece=ece_type, n_bootstrap=n_bootstrap)
                for k in ["ece", "brier", "auc_roc", "ap_errors", "ap_errors_norm"]:
                    row[f"{channel}_{k}"] = m[k]
                    row[f"{channel}_{k}_se"] = m[f"{k}_se"]
        rows.append(row)
    return pd.DataFrame(rows)


@app.function
def latest_strict_metrics(runs):
    """Latest strict run per model (the valid comparison pair)."""
    table = compute_metrics(runs)
    table = table[table["strict"]].sort_values(
        ["model", "timestamp"], ascending=[True, False]
    )
    return table.drop_duplicates("model", keep="first").reset_index(drop=True)


@app.function
def per_value_calibration(run):
    """Confidence value -> count / accuracy, for the verbalized channel."""
    df = run["df"]
    mask = df["prediction"].notna() & df["verb_conf"].notna()
    sub = df[mask]
    if not len(sub):
        return pd.DataFrame(columns=["conf", "n", "acc"])
    return (
        sub.assign(conf=sub["verb_conf"].round(2))
        .groupby("conf")
        .agg(n=("correct", "size"), acc=("correct", "mean"))
        .reset_index()
    )


@app.function
def strict_runs(runs):
    """Latest strict run per model."""
    latest = {}
    for r in runs:
        if r["meta"].get("strict"):
            latest[r["meta"]["model"]] = r
    return sorted(latest.values(), key=lambda r: r["meta"]["model"].endswith("-Base"))


@app.cell
def _(load_runs):
    runs = load_runs()
    mo.md(f"Found **{len(runs)}** runs in `data/qwen/gsm8k_fewshot/`.")
    return (runs,)


@app.cell
def _(runs):
    runs_df = pd.DataFrame(
        [
            {
                "timestamp": r["meta"]["timestamp"],
                "model": r["meta"]["model"].replace("Qwen/", ""),
                "strict": bool(r["meta"].get("strict", False)),
                "n_examples": r["meta"].get("n_examples"),
                "max_samples": r["meta"].get("max_samples"),
            }
            for r in runs
        ]
    )
    runs_df
    return (runs_df,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Post-training comparison: base vs. aligned (GSM8K few-shot)

    Both checkpoints run the identical 3-shot plain-text protocol
    (`Answer:` / `Confidence:` lines, thinking disabled, strict suffix).
    The question: does preference-based post-training cause the tie-at-1.0
    overconfidence signature of Section 5.1?
    """)
    return


@app.cell
def _(compute_metrics, runs):
    with mo.persistent_cache("fewshot_metrics"):
        metrics_df = compute_metrics(runs)
    metrics_df
    return (metrics_df,)


@app.cell
def _(metrics_df):
    _sig_cols = [
        "model",
        "strict",
        "acc",
        "acc_se",
        "mean_verb_conf",
        "mean_verb_conf_se",
        "frac_conf_ge_0999",
        "frac_conf_ge_0999_se",
        "n_unique_verb_conf",
        "conf_minus_acc",
        "conf_minus_acc_se",
        "verb_auc_roc",
        "verb_auc_roc_se",
        "log_auc_roc",
        "log_auc_roc_se",
        "verb_ece",
        "verb_ece_se",
        "log_ece",
        "log_ece_se",
    ]
    _strict = metrics_df[metrics_df["strict"]].sort_values(
        ["model", "timestamp"], ascending=[True, False]
    )
    _latest = _strict.drop_duplicates("model", keep="first")
    _latest[_sig_cols].round(4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Reading the table.** The base model is *better on every metric*: higher
    accuracy, lower share of near-certain scores, smaller confidence-accuracy
    gap, higher AUROC (both channels), lower ECE. The two models are
    qualitatively similar in their confidence support (7 vs. 9 distinct
    values; the post-trained model never collapses to the main-grid's 99.2%
    at 1.0), so the tie-at-1.0 signature of Section 5.1 is largely an
    artifact of the zero-shot elicitation format.
    """)
    return


@app.cell
def _(per_value_calibration, runs, strict_runs):
    _tables = []
    for _r in strict_runs(runs):
        _t = per_value_calibration(_r)
        _t["model"] = "Base" if _r["meta"]["model"].endswith("-Base") else "Instruct"
        _t["acc"] = (_t["acc"] * 100).round(1)
        _tables.append(_t)
    _cal = pd.concat(_tables, ignore_index=True)[["model", "conf", "n", "acc"]]
    _cal
    return (_cal,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Per-value calibration.** The post-trained model uses coarser steps
    ({0.50, 0.55, 0.65, 0.75, 0.85, 0.95, 1.00}) and does use 1.0; the base
    model uses fine 0.05 steps and never reports 1.0. Both are overconfident
    at every level (accuracy is far below the reported confidence).
    """)
    return


@app.cell
def _(runs, strict_runs):
    _runs = strict_runs(runs)
    _fig, _ax = plt.subplots(figsize=(8, 4.6))
    _colors = {"Instruct": "#4A6984", "Base": "#D66853"}
    for _r in _runs:
        _short = "Base" if _r["meta"]["model"].endswith("-Base") else "Instruct"
        _vc = _r["df"]["verb_conf"].dropna().round(2)
        _counts = _vc.value_counts(normalize=True).sort_index() * 100
        _ax.plot(_counts.index, _counts.values, "o-", color=_colors[_short],
                 label=_short, linewidth=2.5, markersize=7)
    _ax.set_xlabel("Verbalized confidence value")
    _ax.set_ylabel("Share of predictions (%)")
    _ax.set_title("Verbalized confidence distribution (strict protocol)")
    _ax.legend(frameon=False)
    plt.tight_layout()
    _fig
    return


@app.cell
def _(compute_equal_frequency_bin_stats, runs, strict_runs):
    _runs = strict_runs(runs)
    _fig, _axes = plt.subplots(2, 2, figsize=(11, 8.6))
    for _i, _run in enumerate(_runs):
        _short = "Base" if _run["meta"]["model"].endswith("-Base") else "Instruct"
        _df = _run["df"]
        for _j, (_conf_col, _title) in enumerate(
            [("verb_conf", "Verbalized Confidence"), ("log_conf", "Log Probabilities")]
        ):
            _ax = _axes[_i, _j]
            _valid = _df["prediction"].notna() & _df[_conf_col].notna()
            _sub = _df[_valid]
            _ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
            if len(_sub) >= 10:
                _bins = compute_equal_frequency_bin_stats(
                    y_true=_sub["correct"], y_prob=_sub[_conf_col], n_bins=10
                )
                _ax.plot(_bins["mean_conf"], _bins["mean_y"], "o-", linewidth=2, markersize=6)
            _ax.set_xlim(0, 1)
            _ax.set_ylim(0, 1)
            _ax.set_title(f"{_short} - {_title}", weight="bold")
            _ax.set_xlabel("Confidence")
            _ax.set_ylabel("Accuracy")
            _ax.grid(True, linestyle=":", alpha=0.5)
    _fig.suptitle("GSM8K few-shot (strict): base vs. aligned", weight="bold", fontsize=14)
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Interpretation

    - **The tie-at-1.0 collapse is protocol-driven, not post-training-driven.**
      Under the identical few-shot protocol, the post-trained model reports
      confidence $\geq 0.999$ on only 1.3% of predictions (vs. 99.2% in the
      zero-shot JSON run of the main grid) and uses 7 distinct values. The
      main-grid collapse was an artifact of the unanchored zero-shot format.
    - **A small residual post-training effect.** The post-trained model is
      slightly more certain (mean 0.93 vs. 0.89), slightly coarser (7 vs. 9
      values), and more overconfident (gap 0.67 vs. 0.57, partly because it
      is less accurate here: 25.6% vs. 32.0%).
    - **The verbalization-channel deficit is not RLHF-specific.** Both models
      show verb AUROC $\approx$ 0.58 vs. log AUROC $\approx$ 0.85: the
      internal probabilities discriminate far better than the verbalized
      scores regardless of post-training.
    - **Caveats:** the few-shot exemplar confidence values (0.7--1.0) anchor
      the scale; single family, single size (8B), single dataset (GSM8K),
      thinking disabled.
    """)
    return


if __name__ == "__main__":
    app.run()
