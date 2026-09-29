"""
Baseline link-prediction experiments for DTI across 3 scenarios.

Scenarios:
    S1 - Warm-start      : random edge split
    S2 - Drug cold-start : 20% drugs held out, their edges only in val/test
    S3 - Target cold     : 20% proteins held out, their edges only in val/test

Usage (from project root):
    python -m experiments.baselines.run --config experiments/configs/baselines.yaml
    python -m experiments.baselines.run --config experiments/configs/baselines.yaml --scenarios S1
    python -m experiments.baselines.run --config experiments/configs/baselines.yaml --models HGT --hgt_hidden 96
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.data import HeteroData

from src.models.baselines import MLPBaseline, RGCNBaseline, HANBaseline
from src.models.hgt import HeteroGraphTransformer
from src.utils.metrics import (
    compute_link_pred_metrics,
    bootstrap_ci,
    print_metrics,
)
from src.utils.plots import (
    plot_roc_with_ci,
    plot_pr_with_ci,
    plot_metric_comparison,
    plot_radar,
    plot_heatmap,
    plot_learning_curves,
    plot_score_dist,
    plot_calibration,
    save_latex_table,
    set_paper_style,
    _color,
)
from sklearn.metrics import roc_auc_score, average_precision_score


# ===========================================================================
# Config
# ===========================================================================
def load_config(path: str, cli_overrides: dict) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, val in cli_overrides.items():
        if val is None:
            continue
        parts = key.split(".")
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


# ===========================================================================
# Data
# ===========================================================================
def load_data(path: str, device: torch.device) -> HeteroData:
    p = PROJECT_ROOT / path
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    data = torch.load(p, weights_only=False)
    print(f"[Data] Loaded {p}")
    print(f"[Data] node types: {data.node_types}")
    print(f"[Data] edge types: {data.edge_types}")
    return data.to(device)


def get_dti_edges(data: HeteroData, edge_type, device):
    key = tuple(edge_type) if isinstance(edge_type, list) else edge_type
    assert key in data.edge_types, f"Missing edge type {key}"
    ei = data[key].edge_index
    if hasattr(data[key], "edge_label") and data[key].edge_label is not None:
        el = data[key].edge_label.float().to(device)
    else:
        el = torch.ones(ei.size(1), device=device)
        print("[Data] No edge_label -> all edges treated as positive")
    return ei.to(device), el


# ===========================================================================
# Splits - S1 / S2 / S3
# ===========================================================================
def _split_random(ei, el, val_ratio, test_ratio, seed):
    g = torch.Generator().manual_seed(seed)
    E = ei.size(1)
    perm = torch.randperm(E, generator=g)
    n_test = int(E * test_ratio)
    n_val = int(E * val_ratio)
    return {
        "train": (ei[:, perm[:E - n_test - n_val]], el[perm[:E - n_test - n_val]]),
        "val":   (ei[:, perm[E - n_test - n_val:E - n_test]], el[perm[E - n_test - n_val:E - n_test]]),
        "test":  (ei[:, perm[E - n_test:]], el[perm[E - n_test:]]),
    }


def _split_cold(ei, el, endpoint_idx, num_endpoints,
                cold_ratio, val_ratio, test_ratio, seed):
    """endpoint_idx: 0=drug (source), 1=protein (target)."""
    g = torch.Generator().manual_seed(seed)

    node_perm = torch.randperm(num_endpoints, generator=g)
    n_cold = int(num_endpoints * cold_ratio)
    cold_nodes = node_perm[:n_cold]

    is_cold = torch.isin(ei[endpoint_idx], cold_nodes)
    warm_ei, warm_el = ei[:, ~is_cold], el[~is_cold]
    cold_ei, cold_el = ei[:, is_cold], el[is_cold]

    E_cold = cold_ei.size(1)
    perm = torch.randperm(E_cold, generator=g)
    ratio_sum = val_ratio + test_ratio
    n_val = int(E_cold * (val_ratio / ratio_sum))

    return {
        "train": (warm_ei, warm_el),
        "val":   (cold_ei[:, perm[:n_val]], cold_el[perm[:n_val]]),
        "test":  (cold_ei[:, perm[n_val:]], cold_el[perm[n_val:]]),
    }


def make_splits(scenario: str, ei, el, data, cfg):
    d = cfg["data"]
    seed = cfg["training"]["seed"]

    if scenario == "S1":
        return _split_random(ei, el, d["val_ratio"], d["test_ratio"], seed)
    if scenario == "S2":
        return _split_cold(ei, el, endpoint_idx=0,
                           num_endpoints=data["drug"].x.size(0),
                           cold_ratio=d["cold_ratio"],
                           val_ratio=d["val_ratio"], test_ratio=d["test_ratio"],
                           seed=seed)
    if scenario == "S3":
        return _split_cold(ei, el, endpoint_idx=1,
                           num_endpoints=data["protein"].x.size(0),
                           cold_ratio=d["cold_ratio"],
                           val_ratio=d["val_ratio"], test_ratio=d["test_ratio"],
                           seed=seed)
    raise ValueError(f"Unknown scenario: {scenario}")


# ===========================================================================
# Train / eval
# ===========================================================================
@torch.no_grad()
def evaluate(model, data, split_dict, split: str):
    model.eval()
    ei, el = split_dict[split]
    logits = model(data.x_dict, data.edge_index_dict, ei)
    metrics = compute_link_pred_metrics(el, logits, ei[0], ei[1])
    y_prob = torch.sigmoid(logits).detach().cpu()
    return metrics, el.detach().cpu(), y_prob


def train_baseline(name, model, data, splits, cfg, device):
    tcfg = cfg["training"]
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"],
                                  weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    train_ei, train_el = splits["train"]
    best_val_auroc, best_state = 0.0, None
    history = []

    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict, train_ei)
        loss = F.binary_cross_entropy_with_logits(logits, train_el)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        val_metrics, _, _ = evaluate(model, data, splits, "val")
        history.append({
            "epoch": epoch, "loss": loss.item(),
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
        })

        if val_metrics["auroc"] > best_val_auroc:
            best_val_auroc = val_metrics["auroc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch % tcfg["log_every"] == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d} | loss={loss.item():.4f} "
                  f"| val_auroc={val_metrics['auroc']:.4f} "
                  f"| val_auprc={val_metrics['auprc']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    results, preds = {}, {}
    for split in ["train", "val", "test"]:
        metrics, y_true, y_prob = evaluate(model, data, splits, split)
        if split == "test":
            n_boot = cfg["evaluation"]["n_bootstrap"]
            _, lo, hi = bootstrap_ci(y_true, y_prob, roc_auc_score, n_boot=n_boot)
            metrics["auroc_ci95"] = [lo, hi]
            _, lo, hi = bootstrap_ci(y_true, y_prob, average_precision_score, n_boot=n_boot)
            metrics["auprc_ci95"] = [lo, hi]
        results[split] = metrics
        preds[split] = (y_true.numpy(), y_prob.numpy())

    print_metrics(results["test"], title=f"{name} - TEST")
    return model, results, preds, history


def build_model(name: str, data: HeteroData, cfg: dict):
    metadata = data.metadata()
    in_dims = {nt: data[nt].x.size(-1) for nt in data.node_types}
    mcfg = cfg["models"][name]
    if name == "MLP":
        return MLPBaseline(in_dims["drug"], in_dims["protein"], **mcfg)
    if name == "RGCN":
        return RGCNBaseline(metadata, in_dims, **mcfg)
    if name == "HAN":
        return HANBaseline(metadata, in_dims, **mcfg)
    if name == "HGT":
        return HeteroGraphTransformer(data=data, **mcfg)
    raise ValueError(f"Unknown model: {name}")


# ===========================================================================
# Cross-scenario plots (inline)
# ===========================================================================
def plot_scenario_comparison(all_results, metric, out_path):
    """
    Bar chart: scenario (x-group) x model (bar).
    Legend placed OUTSIDE the plot area on the right to avoid overlap.
    """
    plt = set_paper_style()
    scenarios = list(all_results.keys())
    models = list(all_results[scenarios[0]].keys())

    x = np.arange(len(scenarios))
    w = 0.75 / len(models)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))

    for i, m in enumerate(models):
        vals, errs = [], []
        for s in scenarios:
            v = all_results[s][m]["test"].get(metric, np.nan)
            vals.append(v)
            ci = all_results[s][m]["test"].get(f"{metric}_ci95")
            errs.append(v - ci[0] if isinstance(ci, (list, tuple)) and len(ci) == 2 else 0.0)

        offset = (i - (len(models) - 1) / 2) * w
        bars = ax.bar(
            x + offset, vals, w,
            yerr=errs, capsize=3,
            color=_color(i), edgecolor="black", linewidth=0.5,
            label=m, error_kw={"elinewidth": 0.8, "ecolor": "0.3"},
        )
        for b, v, e in zip(bars, vals, errs):
            if not np.isnan(v):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + e + 0.015,
                    f"{v:.3f}",
                    ha="center", va="bottom",
                    fontsize=8, fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel(metric.upper())
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{metric.upper()} across scenarios - Test Set", pad=10)

    ax.legend(
        title="Model",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        framealpha=0.95,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def flatten_for_heatmap(all_results):
    """{scenario:{model:{...}}} -> {model (scenario): {...}}"""
    flat = {}
    for s, models in all_results.items():
        for m, res in models.items():
            flat[f"{m} ({s})"] = res
    return flat


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/baselines.yaml")
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--scenarios", nargs="+", default=None,
                    help="Subset of S1 S2 S3. Default: from config.")
    ap.add_argument("--ckpt_dir", type=str, default=None,
                    help="Override checkpoint output dir")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Subset of models to train (e.g. --models HGT)")
    ap.add_argument("--hgt_hidden", type=int, default=None,
                    help="Override HGT hidden_channels")
    args = ap.parse_args()

    overrides = {
        "data.path": args.data,
        "training.epochs": args.epochs,
        "training.lr": args.lr,
        "training.dropout": args.dropout,
        "training.seed": args.seed,
        "training.device": args.device,
    }
    cfg = load_config(args.config, overrides)

    scenarios = args.scenarios or cfg["data"].get("scenarios", ["S1"])
    print(f"[Config] Scenarios: {scenarios}")

    if args.models:
        cfg["models"] = {k: v for k, v in cfg["models"].items() if k in args.models}
        print(f"[Config] Models filtered: {list(cfg['models'].keys())}")

    if args.hgt_hidden and "HGT" in cfg["models"]:
        cfg["models"]["HGT"]["hidden_channels"] = args.hgt_hidden
        print(f"[Config] HGT hidden_channels = {args.hgt_hidden}")

    dev = cfg["training"].get("device", "auto")
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)

    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    exp_dir = Path(__file__).resolve().parent
    fig_dir = exp_dir / cfg["output"]["figures_dir"]
    if args.ckpt_dir:
        ckpt_dir = Path(args.ckpt_dir)
    else:
        ckpt_dir = exp_dir / cfg["output"]["checkpoints_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data
    data = load_data(cfg["data"]["path"], device)
    ei, el = get_dti_edges(data, cfg["data"]["edge_type"], device)
    print(f"[Data] DTI edges: {ei.size(1)}, positives: {int(el.sum())}")

    # 2. Loop
    all_results = {}
    all_preds = {}
    histories = {}

    for scenario in scenarios:
        print(f"\n{'#' * 60}")
        print(f"#  SCENARIO: {scenario}")
        print(f"{'#' * 60}")

        splits = make_splits(scenario, ei, el, data, cfg)
        print(f"[Split {scenario}] train={splits['train'][0].size(1)} "
              f"val={splits['val'][0].size(1)} "
              f"test={splits['test'][0].size(1)}")

        all_results[scenario] = {}
        all_preds[scenario] = {}
        histories[scenario] = {}

        for name in cfg["models"].keys():
            print(f"\n{'=' * 60}")
            print(f"  TRAINING: {scenario} / {name}")
            print(f"{'=' * 60}")

            model = build_model(name, data, cfg)
            model, results, preds, hist = train_baseline(
                name, model, data, splits, cfg, device
            )
            all_results[scenario][name] = results
            all_preds[scenario][name] = preds["test"]
            histories[scenario][name] = hist
            torch.save(
                {"model_state": model.state_dict(), "config": cfg,
                 "scenario": scenario, "model": name},
                ckpt_dir / f"{scenario}_{name.lower()}.pt",
            )

    # 3. Per-scenario figures
    print(f"\n{'=' * 60}")
    print(f"  GENERATING FIGURES -> {fig_dir}")
    print(f"{'=' * 60}")
    n_boot = cfg["evaluation"]["n_bootstrap"]

    for scenario in scenarios:
        sdir = fig_dir / scenario
        sdir.mkdir(parents=True, exist_ok=True)

        plot_roc_with_ci(all_preds[scenario], sdir / "fig_roc.pdf",
                         title=f"ROC - {scenario}", n_boot=n_boot)
        plot_roc_with_ci(all_preds[scenario], sdir / "fig_roc.png",
                         title=f"ROC - {scenario}", n_boot=n_boot)
        plot_pr_with_ci(all_preds[scenario], sdir / "fig_pr.pdf",
                        title=f"PR - {scenario}", n_boot=n_boot)
        plot_pr_with_ci(all_preds[scenario], sdir / "fig_pr.png",
                        title=f"PR - {scenario}", n_boot=n_boot)
        plot_metric_comparison(all_results[scenario], sdir / "fig_bars.pdf",
                               metrics=("auroc", "auprc", "f1_best"),
                               title=f"Baseline Comparison - {scenario}")
        plot_metric_comparison(all_results[scenario], sdir / "fig_bars.png",
                               metrics=("auroc", "auprc", "f1_best"),
                               title=f"Baseline Comparison - {scenario}")
        plot_radar(all_results[scenario], sdir / "fig_radar.pdf",
                   metrics=("auroc", "auprc", "f1_best", "mrr", "hits@5"),
                   title=f"Multi-Metric - {scenario}")
        plot_heatmap(all_results[scenario], sdir / "fig_heatmap.pdf",
                     title=f"Metric Heatmap - {scenario}")
        plot_learning_curves(histories[scenario], sdir / "fig_learning_auroc.pdf",
                             metric="val_auroc",
                             title=f"Val AUROC - {scenario}")
        plot_score_dist(all_preds[scenario], sdir / "fig_score_dist.pdf",
                        title=f"Score Distribution - {scenario}")
        plot_calibration(all_preds[scenario], sdir / "fig_calibration.pdf",
                         title=f"Calibration - {scenario}")
        save_latex_table(all_results[scenario], sdir / "table.tex",
                         caption=f"Baseline results - {scenario}.",
                         label=f"tab:baselines-{scenario.lower()}")

    # 4. Cross-scenario comparison
    if len(scenarios) > 1:
        cdir = fig_dir / "comparison"
        cdir.mkdir(parents=True, exist_ok=True)

        for metric in ("auroc", "auprc"):
            plot_scenario_comparison(all_results, metric,
                                     cdir / f"fig_{metric}_by_scenario.pdf")
            plot_scenario_comparison(all_results, metric,
                                     cdir / f"fig_{metric}_by_scenario.png")

        flat = flatten_for_heatmap(all_results)
        plot_heatmap(flat, cdir / "fig_heatmap_all.pdf",
                     title="All scenarios x models")

    # 5. Save metrics
    metrics_json = exp_dir / cfg["output"]["metrics_json"]
    metrics_md = exp_dir / cfg["output"]["metrics_md"]

    with open(metrics_json, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    keys = ["auroc", "auprc", "f1_best", "mrr", "hits@1", "hits@5", "hits@10"]
    lines = ["# Baseline Results by Scenario\n"]
    for scenario in scenarios:
        lines.append(f"\n## Scenario {scenario}\n")
        lines.append("| Model | " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * (len(keys) + 1))
        for name, r in all_results[scenario].items():
            row = [f"{r['test'].get(k, float('nan')):.4f}"
                   if isinstance(r['test'].get(k), float) else "-" for k in keys]
            lines.append(f"| {name} | " + " | ".join(row) + " |")
    metrics_md.write_text("\n".join(lines))

    print(f"\n{'=' * 60}")
    print(f"  DONE")
    print(f"  Metrics    -> {metrics_json}")
    print(f"  Figures    -> {fig_dir}")
    print(f"  Checkpoints-> {ckpt_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()