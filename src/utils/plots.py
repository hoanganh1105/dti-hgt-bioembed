"""
Publication-quality plot helpers for DTI link-prediction evaluation.

Design principles:
    - Legend never overlaps data (placed outside when needed)
    - Value labels above bars/points with adaptive offset
    - Colorblind-friendly palette (Wong 2011)
    - Times New Roman, IEEE-style axis conventions
    - Both PDF (vector) and PNG (300 DPI) output
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
)


# ---------------------------------------------------------------------------
# Color palette (Wong 2011, colorblind-safe)
# ---------------------------------------------------------------------------
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#F0E442",  # yellow
    "#56B4E9",  # sky
]


def set_paper_style():
    """Apply IEEE-style rcParams. Returns pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "axes.linewidth": 0.8,
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.6",
        "legend.borderpad": 0.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _save(fig, out_path: Path):
    """Save and close, ensuring bbox is tight so legend never gets cut."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


# ---------------------------------------------------------------------------
# Bootstrap CI bands
# ---------------------------------------------------------------------------
def _bootstrap_curve(y_true, y_prob, curve_fn, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    grid = np.linspace(0, 1, 200)
    curves = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            x, y, _ = curve_fn(yt, yp)
            curves.append(np.interp(grid, x, y))
        except Exception:
            continue

    if not curves:
        return grid, None, None, None

    curves = np.array(curves)
    return (
        grid,
        curves.mean(axis=0),
        np.percentile(curves, 2.5, axis=0),
        np.percentile(curves, 97.5, axis=0),
    )


# ---------------------------------------------------------------------------
# 1. ROC with CI
# ---------------------------------------------------------------------------
def plot_roc_with_ci(
    all_preds: dict,
    out_path: Path,
    title: str = "ROC Curve",
    n_boot: int = 300,
    show_ci: bool = True,
    figsize: tuple = (5.5, 5.0),
):
    plt = set_paper_style()
    fig, ax = plt.subplots(figsize=figsize)

    for i, (name, (yt, yp)) in enumerate(all_preds.items()):
        color = _color(i)
        fpr, tpr, _ = roc_curve(yt, yp)
        auroc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=1.8,
                label=f"{name} (AUROC = {auroc:.3f})")

        if show_ci:
            grid, mean_y, lo, hi = _bootstrap_curve(yt, yp, roc_curve, n_boot=n_boot)
            if mean_y is not None:
                ax.fill_between(grid, lo, hi, color=color, alpha=0.12, linewidth=0)

    ax.plot([0, 1], [0, 1], "--", color="0.5", lw=0.9, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)

    # Legend outside, bottom-right
    ax.legend(loc="lower right", framealpha=0.95)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 2. PR with CI
# ---------------------------------------------------------------------------
def plot_pr_with_ci(
    all_preds: dict,
    out_path: Path,
    title: str = "Precision-Recall Curve",
    n_boot: int = 300,
    show_ci: bool = True,
    figsize: tuple = (5.5, 5.0),
):
    plt = set_paper_style()
    fig, ax = plt.subplots(figsize=figsize)

    first_yt = next(iter(all_preds.values()))[0]
    base = float(np.mean(first_yt))
    ax.axhline(base, linestyle="--", color="0.5", lw=0.9,
               label=f"Baseline (pos rate = {base:.2f})")

    for i, (name, (yt, yp)) in enumerate(all_preds.items()):
        color = _color(i)
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = auc(rec, prec)
        ax.plot(rec, prec, color=color, linewidth=1.8,
                label=f"{name} (AUPRC = {ap:.3f})")

        if show_ci:
            grid, mean_y, lo, hi = _bootstrap_curve(yt, yp, precision_recall_curve, n_boot=n_boot)
            if mean_y is not None:
                ax.fill_between(grid, lo, hi, color=color, alpha=0.12, linewidth=0)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="upper right", framealpha=0.95)

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 3. Grouped bar chart (single scenario, multiple models)
# ---------------------------------------------------------------------------
def plot_metric_comparison(
    all_results: dict,
    out_path: Path,
    metrics: tuple[str, ...] = ("auroc", "auprc", "f1_best"),
    title: str = "Metric Comparison",
    figsize: tuple = (7.5, 4.5),
):
    """
    Grouped bar chart - IEEE paper style.
    Legend INSIDE plot (upper right), adaptive ylim, value labels above bars.
    """
    plt = set_paper_style()
    names = list(all_results.keys())
    metrics = [m for m in metrics if m in all_results[names[0]]["test"]]
    if not metrics:
        print("[Plot] No metrics to compare, skipping")
        return

    # -------- Collect data + find global max for adaptive ylim --------
    data = {n: [] for n in names}
    errs = {n: [] for n in names}
    global_max = 0.0
    for n in names:
        for m in metrics:
            v = all_results[n]["test"].get(m, np.nan)
            data[n].append(v)
            ci = all_results[n]["test"].get(f"{m}_ci95")
            e = v - ci[0] if isinstance(ci, (list, tuple)) and len(ci) == 2 else 0.0
            errs[n].append(e)
            if not np.isnan(v):
                global_max = max(global_max, v + e)

    # Adaptive ylim: 15% headroom above data + error bars
    ylim_top = min(1.05, global_max * 1.18)

    # -------- Plot --------
    x = np.arange(len(metrics))
    total_w = 0.72
    w = total_w / len(names)

    fig, ax = plt.subplots(figsize=figsize)

    for i, n in enumerate(names):
        offset = (i - (len(names) - 1) / 2) * w
        bars = ax.bar(
            x + offset, data[n], w,
            yerr=errs[n], capsize=3,
            color=_color(i), edgecolor="black", linewidth=0.6,
            label=n, error_kw={"elinewidth": 0.9, "ecolor": "0.2"},
        )
        # Put numeric values inside narrow bars so six-model comparisons remain readable.
        for b, v, e in zip(bars, data[n], errs[n]):
            if not np.isnan(v):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v * 0.55,
                    f"{v:.3f}",
                    ha="center", va="center", rotation=90,
                    fontsize=8, fontweight="bold",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.8},
                )

    # -------- Axis labels & ticks --------
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics], fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, ylim_top)

    # Y ticks only at clean values (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    yticks = np.arange(0, ylim_top + 0.05, 0.2)
    ax.set_yticks(yticks)

    # Title at top, normal position
    ax.set_title(title, fontsize=12, pad=12)

    # Legend INSIDE plot, upper right - compact
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        fontsize=10,
        borderpad=0.5,
        handlelength=1.5,
        columnspacing=1.0,
    )

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 4. Radar chart
# ---------------------------------------------------------------------------
def plot_radar(
    all_results: dict,
    out_path: Path,
    metrics: tuple[str, ...] = ("auroc", "auprc", "f1_best", "mrr", "hits@5"),
    title: str = "Multi-Metric Comparison",
    figsize: tuple = (6.5, 5.5),
):
    plt = set_paper_style()
    names = list(all_results.keys())
    metrics = [m for m in metrics if m in all_results[names[0]]["test"]]
    if len(metrics) < 3:
        print("[Plot] Need >=3 metrics for radar, skipping")
        return

    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    for i, name in enumerate(names):
        vals = [all_results[name]["test"].get(m, 0.0) for m in metrics]
        vals += vals[:1]
        color = _color(i)
        ax.plot(angles, vals, color=color, linewidth=1.8, label=name)
        ax.fill(angles, vals, color=color, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.upper() for m in metrics], fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    ax.set_title(title, pad=25)

    # Legend outside on the right
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.15, 1.05),
        framealpha=0.95,
    )

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 5. Heatmap
# ---------------------------------------------------------------------------
def plot_heatmap(
    all_results: dict,
    out_path: Path,
    metrics: tuple[str, ...] = ("auroc", "auprc", "f1_best", "mrr",
                                 "hits@1", "hits@5", "hits@10"),
    title: str = "Metric Heatmap (Test Set)",
    figsize: tuple = None,
):
    plt = set_paper_style()
    names = list(all_results.keys())
    metrics = [m for m in metrics if m in all_results[names[0]]["test"]]

    M = np.zeros((len(names), len(metrics)))
    for i, name in enumerate(names):
        for j, m in enumerate(metrics):
            M[i, j] = all_results[name]["test"].get(m, np.nan)

    # Auto-size: taller if many rows
    if figsize is None:
        figsize = (max(6.5, len(metrics) * 1.0), max(3.0, len(names) * 0.55))

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([m.upper() for m in metrics], rotation=0)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)

    for i in range(len(names)):
        for j in range(len(metrics)):
            v = M[i, j]
            ax.text(
                j, i, f"{v:.3f}",
                ha="center", va="center",
                color="white" if v < 0.55 else "black",
                fontsize=8, fontweight="bold",
            )

    ax.set_title(title, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ax.grid(False)

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 6. Learning curves
# ---------------------------------------------------------------------------
def plot_learning_curves(
    histories: dict,
    out_path: Path,
    metric: str = "val_auroc",
    title: str | None = None,
    figsize: tuple = (6.0, 4.0),
):
    plt = set_paper_style()
    fig, ax = plt.subplots(figsize=figsize)

    for i, (name, hist) in enumerate(histories.items()):
        epochs = [h["epoch"] for h in hist if metric in h]
        vals = [h[metric] for h in hist if metric in h]
        if not epochs:
            continue
        ax.plot(epochs, vals, color=_color(i), linewidth=1.6, label=name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.replace("_", " ").upper())
    ax.set_title(title or f"Validation {metric.upper()} over Training", pad=8)
    ax.legend(loc="lower right", framealpha=0.95)

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 7. Score distribution
# ---------------------------------------------------------------------------
def plot_score_dist(
    all_preds: dict,
    out_path: Path,
    title: str = "Score Distribution (Test Set)",
    figsize: tuple = None,
):
    plt = set_paper_style()
    n = len(all_preds)
    if figsize is None:
        figsize = (3.5 * n, 3.2)

    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False, sharey=True)

    for ax, (name, (yt, yp)) in zip(axes[0], all_preds.items()):
        pos = yp[yt == 1]
        neg = yp[yt == 0]
        if len(neg) > 1:
            ax.hist(neg, bins=25, alpha=0.55, color="#D55E00",
                    label="Negative", density=True, edgecolor="black", linewidth=0.3)
        if len(pos) > 1:
            ax.hist(pos, bins=25, alpha=0.55, color="#0072B2",
                    label="Positive", density=True, edgecolor="black", linewidth=0.3)
        ax.set_title(name, fontsize=10, pad=6)
        ax.set_xlabel("Predicted probability")
        ax.legend(fontsize=8, loc="upper center", framealpha=0.95)

    axes[0][0].set_ylabel("Density")
    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 8. Calibration
# ---------------------------------------------------------------------------
def plot_calibration(
    all_preds: dict,
    out_path: Path,
    n_bins: int = 10,
    title: str = "Calibration Plot",
    figsize: tuple = (5.5, 4.5),
):
    plt = set_paper_style()
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot([0, 1], [0, 1], "--", color="0.5", lw=0.9, label="Perfect")

    for i, (name, (yt, yp)) in enumerate(all_preds.items()):
        bins = np.linspace(0, 1, n_bins + 1)
        ids = np.clip(np.digitize(yp, bins) - 1, 0, n_bins - 1)
        accs, confs = [], []
        for b in range(n_bins):
            m = ids == b
            if m.sum() == 0:
                continue
            accs.append(yt[m].mean())
            confs.append(yp[m].mean())
        ax.plot(confs, accs, "o-", color=_color(i), markersize=4,
                linewidth=1.4, label=name)

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical positive rate")
    ax.set_title(title, pad=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", framealpha=0.95)

    _save(fig, out_path)


# ---------------------------------------------------------------------------
# 9. LaTeX table export
# ---------------------------------------------------------------------------
def save_latex_table(
    all_results: dict,
    out_path: Path,
    metrics: tuple[str, ...] = ("auroc", "auprc", "f1_best", "mrr", "hits@10"),
    caption: str = "Baseline results on the test set.",
    label: str = "tab:baseline-results",
):
    names = list(all_results.keys())
    metrics = [m for m in metrics if m in all_results[names[0]]["test"]]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{l" + "c" * len(metrics) + "}",
        r"\toprule",
        "Model & " + " & ".join([m.upper().replace("_", r"\_") for m in metrics]) + r" \\",
        r"\midrule",
    ]

    for name in names:
        vals = []
        for m in metrics:
            v = all_results[name]["test"].get(m, float("nan"))
            vals.append(f"{v:.3f}" if isinstance(v, float) and not np.isnan(v) else "-")
        lines.append(name + " & " + " & ".join(vals) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Save] LaTeX table → {out_path}")


def save_latex_table_pm(
    agg_results: dict,
    out_path: Path,
    metrics: tuple[str, ...] = ("auroc", "auprc", "f1_at_val_thr", "mrr", "hits@10"),
    caption: str = "Test results, mean $\\pm$ std over seeds.",
    label: str = "tab:results-pm",
):
    """agg_results: {model: {metric: {"mean","std","n"}}} (test split)."""
    names = list(agg_results.keys())
    metrics = [m for m in metrics if m in agg_results[names[0]]]
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule",
        "Model & " + " & ".join(m.upper().replace("_", r"\_") for m in metrics) + r" \\",
        r"\midrule",
    ]
    for name in names:
        cells = []
        for m in metrics:
            d = agg_results[name].get(m)
            cells.append(f"{d['mean']:.3f} $\\pm$ {d['std']:.3f}" if d else "-")
        lines.append(name.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Save] LaTeX table (mean+-std) -> {out_path}")
