"""
Baseline + ablation link-prediction experiments for DTI (protocol v4).

Scenarios
    S1 - Warm-start        : stratified random split of labelled DTI pairs
    S2 - Drug cold-start   : drugs of val/test never appear in train
    S3 - Target cold-start : proteins of val/test never appear in train

Protocol (shared with src/train.py -- the splits, the message-passing graph and
the training loop are the SAME code / the SAME rules):
    * split           : train.build_split (dedup, 70/15/15, pair-leak check)
    * message passing : only unsupervised TRAIN-positive DTI edges (+ aux
                        relations in v2); supervised positives are masked in
                        both DTI directions for every training step;
                        an explicit assertion verifies that no val/test pair and
                        no observed negative is ever present in the graph
    * loss            : weighted BCE, pos_weight = n_neg / n_pos (train)
    * model selection : best validation AUPRC (tie-break AUROC), early stopping
    * threshold       : max-F1 on VALIDATION, applied unchanged to test
                        (f1_best on test is reported only as an oracle number)
    * repeats         : multiple seeds -> mean +- std (seed drives split + init)

Ablations (see `ablations:` in the config; deltas are paired by seed)
    A1  HGT-noESM2 : protein features zeroed (ESM-2 information removed)
    A2  GCN        : type-agnostic GCN instead of HGT (same projection/decoder)

Usage (from project root):
    python -m experiments.baselines.run --config experiments/configs/baselines.yaml
    python -m experiments.baselines.run --scenarios S1 --models HGT GCN HGT-noESM2 --seeds 42 43 44
    python -m experiments.baselines.run --epochs 3 --seeds 42 43 --scenarios S1 --no-figures   # smoke test
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))   # same import style as train.py / evaluate.py
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from graph_builder import build_message_passing_graph, mask_supervised_dti_edges
from models import (
    GCNBaseline,
    HANBaseline,
    HeteroGraphTransformer,
    PairMLPBaseline,
    RGCNBaseline,
)
from train import build_split, make_supervised_edges, sample_train_supervision, set_seed
from utils.metrics import (
    aggregate_seeds,
    bootstrap_ci,
    compute_link_pred_metrics,
    select_threshold,
    threshold_metrics,
)
from utils.plots import (
    plot_calibration,
    plot_heatmap,
    plot_learning_curves,
    plot_metric_comparison,
    plot_pr_with_ci,
    plot_radar,
    plot_roc_with_ci,
    plot_score_dist,
    save_latex_table_pm,
    set_paper_style,
    _color,
)

SCENARIO_TO_SPLIT = {"S1": "random", "S2": "cold_drug", "S3": "cold_protein"}
DTI_EDGE = ("drug", "binds", "protein")


# ===========================================================================
# Config / data
# ===========================================================================
def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_data_path(cfg: dict) -> Path:
    cands = [
        PROJECT_ROOT / cfg["data"]["path"],
        PROJECT_ROOT / "data" / "processed" / cfg["graph"]["version"] / "real_hetero_data.pt",
        PROJECT_ROOT / "data" / "processed" / "real_hetero_data.pt",
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Graph file not found. Looked in:\n  " + "\n  ".join(str(c) for c in cands)
        + "\nCopy real_hetero_data.pt to data/processed/."
    )


def load_data(cfg: dict):
    p = resolve_data_path(cfg)
    data = torch.load(p, weights_only=False)
    if "edge_label" not in data[DTI_EDGE]:
        raise KeyError(f"{DTI_EDGE} has no edge_label - regenerate dataset.py")
    print(f"[Data] {p}\n[Data] nodes={data.node_types}\n[Data] edges={data.edge_types}")
    return data


# ===========================================================================
# Protocol guards
# ===========================================================================
def _pair_keys(ei: torch.Tensor, n_prot: int) -> torch.Tensor:
    return ei[0].long().cpu() * n_prot + ei[1].long().cpu()


def assert_no_leakage(mp_graph: dict, splits: tuple, n_prot: int) -> dict:
    """The message-passing graph must contain NO val/test pair and NO observed
    negative; its DTI edges must be exactly the train positives."""
    train_pos, train_neg, val_pos, val_neg, test_pos, test_neg = splits
    mp_keys = _pair_keys(mp_graph[DTI_EDGE], n_prot)

    forbidden = {
        "val_pos": val_pos, "val_neg": val_neg,
        "test_pos": test_pos, "test_neg": test_neg, "train_neg": train_neg,
    }
    for name, ei in forbidden.items():
        n = int(torch.isin(_pair_keys(ei, n_prot), mp_keys).sum())
        if n:
            raise RuntimeError(f"LEAKAGE: {n} {name} pairs are in the message-passing graph")

    rev = mp_graph.get(("protein", "rev_binds", "drug"))
    if rev is not None:
        rev_keys = _pair_keys(torch.stack([rev[1], rev[0]]), n_prot)
        if not torch.equal(torch.sort(rev_keys)[0], torch.sort(mp_keys)[0]):
            raise RuntimeError("LEAKAGE: rev_binds is not the mirror of the train-positive DTI edges")
    if mp_graph[DTI_EDGE].size(1) != train_pos.size(1):
        raise RuntimeError("Message-passing DTI edges != train positives")
    return {"mp_dti_edges": int(mp_graph[DTI_EDGE].size(1)), "checked": sorted(forbidden)}


# ===========================================================================
# Model factory (all models share the PairwiseDecoder)
# ===========================================================================
def build_model(spec: dict, data, cfg: dict) -> nn.Module:
    spec = dict(spec)
    kind = spec.pop("type")
    spec.pop("drop_features", None)
    kw = {**cfg["model_defaults"], **spec}
    if kind == "mlp":
        return PairMLPBaseline(data, hidden_channels=kw["hidden_channels"],
                               dropout=kw["dropout"], decoder_type=kw["decoder_type"])
    if kind == "rgcn":
        return RGCNBaseline(data, **kw)
    if kind == "han":
        return HANBaseline(data, **kw)
    if kind == "gcn":
        return GCNBaseline(data, **kw)
    if kind == "hgt":
        return HeteroGraphTransformer(data, **kw)
    raise ValueError(f"Unknown model type: {kind}")


def prepare_x(x_dict: dict, spec: dict) -> dict:
    """Feature ablation: zero the listed node types (their input info is removed)."""
    drop = spec.get("drop_features") or []
    if not drop:
        return x_dict
    return {nt: (torch.zeros_like(x) if nt in drop else x) for nt, x in x_dict.items()}


def forward(model, kind, x_dict, mp, eli):
    if kind == "mlp":
        return model(x_dict, eli)
    return model(x_dict, mp, eli)


# ===========================================================================
# Train / evaluate one (scenario, model, seed)
# ===========================================================================
@torch.no_grad()
def predict(model, kind, x_dict, mp, pos, neg):
    model.eval()
    eli, y = make_supervised_edges(pos, neg)
    logits = forward(model, kind, x_dict, mp, eli)
    return eli, y, logits


def run_one(name, spec, data, splits, mp, x_dict_full, cfg, device, seed, ckpt_path):
    t = cfg["training"]
    kind = spec["type"]
    train_pos, train_neg, val_pos, val_neg, test_pos, test_neg = splits
    x_dict = prepare_x(x_dict_full, spec)

    set_seed(seed)
    model = build_model(spec, data, cfg).to(device)
    pos_weight = torch.tensor([train_neg.size(1) / max(train_pos.size(1), 1)],
                              dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])

    best_pr, best_roc, best_ep, best_state, bad = -1.0, -1.0, 0, None, 0
    history = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        epoch_pos, epoch_neg = sample_train_supervision(
            train_pos, train_neg, t["sup_ratio"], seed, epoch,
        )
        epoch_mp = mask_supervised_dti_edges(
            mp, epoch_pos.to(device), data["protein"].num_nodes,
        )
        train_eli, train_y = make_supervised_edges(epoch_pos, epoch_neg)
        train_eli, train_y = train_eli.to(device), train_y.to(device)
        loss = crit(forward(model, kind, x_dict, epoch_mp, train_eli), train_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()

        v_eli, v_y, v_logit = predict(model, kind, x_dict, mp, val_pos.to(device), val_neg.to(device))
        v_prob = v_logit.sigmoid().cpu().numpy()
        v_lab = v_y.long().cpu().numpy()
        v_roc = float(roc_auc_score(v_lab, v_prob))
        v_pr = float(average_precision_score(v_lab, v_prob))
        history.append({"epoch": epoch, "loss": loss.item(), "val_auroc": v_roc, "val_auprc": v_pr})

        if epoch == 1 or epoch % t["log_every"] == 0:
            print(f"    ep {epoch:03d} loss={loss.item():.4f} val_auroc={v_roc:.4f} val_auprc={v_pr:.4f}")

        if v_pr > best_pr + 1e-6 or (abs(v_pr - best_pr) <= 1e-6 and v_roc > best_roc):
            best_pr, best_roc, best_ep, bad = v_pr, v_roc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= t["patience"]:
                print(f"    early stop @ {epoch} (best epoch {best_ep}, val_auprc={best_pr:.4f})")
                break

    model.load_state_dict(best_state)

    # Report train metrics on a deterministic held-out training subset with
    # each positive label removed from both DTI message-passing directions.
    eval_pos, eval_neg = sample_train_supervision(
        train_pos, train_neg, t["sup_ratio"], seed, best_ep,
    )
    eval_mp = mask_supervised_dti_edges(
        mp, eval_pos.to(device), data["protein"].num_nodes,
    )

    # ---- final predictions ----
    out, preds = {}, {}
    for split, (pos, neg) in {"train": (eval_pos, eval_neg),
                              "val": (val_pos, val_neg),
                              "test": (test_pos, test_neg)}.items():
        split_mp = eval_mp if split == "train" else mp
        eli, y, logit = predict(model, kind, x_dict, split_mp, pos.to(device), neg.to(device))
        m = compute_link_pred_metrics(y, logit, eli[0], eli[1])
        out[split] = m
        preds[split] = (y.cpu().numpy(), logit.sigmoid().cpu().numpy())

    # ---- threshold: selected on VALIDATION, applied to test ----
    thr = select_threshold(*preds["val"])
    for split in ("val", "test"):
        out[split].update(threshold_metrics(*preds[split], thr))
    out["test"]["f1_oracle_test"] = out["test"].pop("f1_best", float("nan"))
    out["val"].pop("f1_best", None)
    out["train"].pop("f1_best", None)

    n_boot = cfg["evaluation"]["n_bootstrap"]
    y_t, p_t = preds["test"]
    _, lo, hi = bootstrap_ci(y_t, p_t, roc_auc_score, n_boot=n_boot, seed=seed)
    out["test"]["auroc_ci95"] = [lo, hi]
    _, lo, hi = bootstrap_ci(y_t, p_t, average_precision_score, n_boot=n_boot, seed=seed)
    out["test"]["auprc_ci95"] = [lo, hi]
    out["meta"] = {"best_epoch": best_ep, "best_val_auprc": best_pr, "best_val_auroc": best_roc,
                   "threshold": thr, "pos_weight": float(pos_weight)}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "model": name, "spec": spec, "seed": seed,
                "threshold": thr, "graph_version": cfg["graph"]["version"],
                "model_defaults": cfg["model_defaults"]}, ckpt_path)
    out["meta"]["checkpoint_sha256"] = sha256_file(ckpt_path)
    print(f"    TEST auroc={out['test']['auroc']:.4f} auprc={out['test']['auprc']:.4f} "
          f"f1@valthr={out['test']['f1_at_val_thr']:.4f} (thr={thr:.2f})")
    return out, preds["test"], history


# ===========================================================================
# Aggregation / reporting
# ===========================================================================
def summarize(runs: dict) -> dict:
    """runs[scenario][model][seed] -> summary[scenario][model][split][metric]={mean,std,n}"""
    summary = {}
    for sc, models in runs.items():
        summary[sc] = {}
        for m, by_seed in models.items():
            summary[sc][m] = {}
            for split in ("train", "val", "test"):
                summary[sc][m][split] = aggregate_seeds([r[split] for r in by_seed.values()])
    return summary


def paired_deltas(runs: dict, ref: str, variants: list, metrics=("auroc", "auprc")) -> dict:
    """Delta = variant - reference on TEST, paired by seed."""
    out = {}
    for sc, models in runs.items():
        if ref not in models:
            continue
        out[sc] = {}
        for v in variants:
            if v not in models:
                continue
            seeds = sorted(set(models[ref]) & set(models[v]))
            out[sc][v] = {}
            for met in metrics:
                d = np.array([models[v][s]["test"][met] - models[ref][s]["test"][met] for s in seeds])
                out[sc][v][met] = {
                    "mean_delta": float(d.mean()),
                    "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                    "n": int(len(d)),
                    "wins": int((d > 0).sum()),
                }
    return out


def fmt(d, nd=4):
    return "-" if not d else f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def write_markdown(path, summary, deltas, cfg, seeds):
    keys = cfg["evaluation"]["main_metrics"]
    L = ["# Results - protocol v4 (mean ± std over seeds)\n",
         f"- seeds: {seeds}  (n = {len(seeds)}; seed controls split + init)",
         f"- message-passing graph: **{cfg['graph']['version']}**; each epoch's sampled positive supervision pairs are removed from both DTI directions",
         f"- supervision fraction: **{cfg['training']['sup_ratio']:.2f}** per class per epoch; training metrics use a held-out masked subset",
         "- threshold for F1/precision/recall chosen on **validation**; "
         "`f1_oracle_test` is NOT a deployment metric\n"]
    for sc, models in summary.items():
        L += [f"\n## {sc} ({SCENARIO_TO_SPLIT[sc]})\n",
              "| Model | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for m, r in models.items():
            L.append(f"| {m} | " + " | ".join(fmt(r["test"].get(k)) for k in keys) + " |")
    if deltas:
        L += ["\n## Ablations (test, Δ = variant − HGT, paired by seed)\n",
              "| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |", "|---|---|---|---|---|"]
        for sc, vs in deltas.items():
            for v, r in vs.items():
                a, p = r["auroc"], r["auprc"]
                L.append(f"| {sc} | {v} | {a['mean_delta']:+.4f} ± {a['std']:.4f} | "
                         f"{p['mean_delta']:+.4f} ± {p['std']:.4f} | {p['wins']}/{p['n']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_scenario_comparison(summary, metric, out_path):
    plt = set_paper_style()
    scs = list(summary)
    models = list(summary[scs[0]])
    x = np.arange(len(scs))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for i, m in enumerate(models):
        vals = [summary[s][m]["test"][metric]["mean"] for s in scs]
        errs = [summary[s][m]["test"][metric]["std"] for s in scs]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, yerr=errs, capsize=2,
                      color=_color(i), edgecolor="black", linewidth=0.5, label=m)
        for bar, value, error in zip(bars, vals, errs):
            ax.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, value + error),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7,
            )
    ax.set_xticks(x); ax.set_xticklabels(scs)
    ax.set_ylabel(metric.upper()); ax.set_ylim(0, 1.22)
    ax.set_title(f"{metric.upper()} across scenarios (mean ± std over seeds)", pad=10)
    ax.legend(title="Model", loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)
    print(f"[Plot] {out_path}")


def to_plot_format(summary_sc: dict) -> dict:
    """{model:{split:{metric:{mean,std}}}} -> {model:{"test":{metric: mean, metric_ci95:[m-s,m+s]}}}"""
    out = {}
    for m, r in summary_sc.items():
        d = {}
        for k, v in r["test"].items():
            d[k] = v["mean"]
            d[f"{k}_ci95"] = [v["mean"] - v["std"], v["mean"] + v["std"]]
        d["f1_best"] = d.get("f1_at_val_thr", float("nan"))
        out[m] = {"test": d}
    return out


def make_figures(summary, preds, hist, fig_dir, n_boot, scenarios):
    for sc in scenarios:
        sdir = fig_dir / sc
        sdir.mkdir(parents=True, exist_ok=True)
        pf = to_plot_format(summary[sc])
        for ext in ("pdf", "png"):
            plot_roc_with_ci(preds[sc], sdir / f"fig_roc.{ext}", title=f"ROC - {sc} (first seed)", n_boot=n_boot)
            plot_pr_with_ci(preds[sc], sdir / f"fig_pr.{ext}", title=f"PR - {sc} (first seed)", n_boot=n_boot)
            plot_metric_comparison(pf, sdir / f"fig_bars.{ext}", metrics=("auroc", "auprc", "f1_best"),
                                   title=f"{sc}: mean +/- std over seeds (F1 @ val-threshold)")
        plot_radar(pf, sdir / "fig_radar.pdf", metrics=("auroc", "auprc", "f1_best", "mrr", "hits@5"),
                   title=f"Multi-Metric - {sc}")
        plot_heatmap(pf, sdir / "fig_heatmap.pdf", title=f"Metric Heatmap - {sc}")
        plot_learning_curves(hist[sc], sdir / "fig_learning_auroc.pdf", metric="val_auroc",
                             title=f"Val AUROC - {sc} (first seed)")
        plot_score_dist(preds[sc], sdir / "fig_score_dist.pdf", title=f"Score Distribution - {sc}")
        plot_calibration(preds[sc], sdir / "fig_calibration.pdf", title=f"Calibration - {sc}")
    if len(scenarios) > 1:
        cdir = fig_dir / "comparison"
        for met in ("auroc", "auprc"):
            for ext in ("pdf", "png"):
                plot_scenario_comparison(summary, met, cdir / f"fig_{met}_by_scenario.{ext}")
        flat = {f"{m} ({s})": v for s in scenarios for m, v in to_plot_format(summary[s]).items()}
        plot_heatmap(flat, cdir / "fig_heatmap_all.pdf", title="All scenarios x models")


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/baselines.yaml")
    ap.add_argument("--data", default=None)
    ap.add_argument("--graph", choices=("v1", "v2"), default=None)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-bootstrap", type=int, default=None)
    ap.add_argument("--tag", default=None, help="Output file tag")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    cfg = load_config(str((PROJECT_ROOT / args.config) if not Path(args.config).exists() else args.config))
    if args.data: cfg["data"]["path"] = args.data
    if args.graph: cfg["graph"]["version"] = args.graph
    if args.epochs: cfg["training"]["epochs"] = args.epochs
    if args.patience: cfg["training"]["patience"] = args.patience
    if args.device: cfg["training"]["device"] = args.device
    if args.n_bootstrap: cfg["evaluation"]["n_bootstrap"] = args.n_bootstrap
    if args.tag:
        cfg["output"]["tag"] = args.tag
        # Keep tagged runs' plots and weights isolated from existing outputs.
        cfg["output"]["figures_dir"] = f"figures_{args.tag}"
        cfg["output"]["checkpoints_dir"] = f"checkpoints_{args.tag}"
    seeds = args.seeds or cfg["training"]["seeds"]
    scenarios = args.scenarios or cfg["data"]["scenarios"]
    if args.models:
        cfg["models"] = {k: v for k, v in cfg["models"].items() if k in args.models}
        missing = set(args.models) - set(cfg["models"])
        if missing:
            raise SystemExit(f"Unknown models: {sorted(missing)}")

    dev = cfg["training"].get("device", "auto")
    device = torch.device("cuda" if dev == "auto" and torch.cuda.is_available() else
                          "cpu" if dev == "auto" else dev)
    print(f"[Config] scenarios={scenarios} models={list(cfg['models'])} seeds={seeds} "
          f"graph={cfg['graph']['version']} device={device}")

    exp_dir = Path(__file__).resolve().parent
    tag = cfg["output"]["tag"]
    fig_dir = exp_dir / cfg["output"]["figures_dir"]
    ckpt_dir = exp_dir / cfg["output"]["checkpoints_dir"]

    data = load_data(cfg)                       # kept on CPU; split + graph built on CPU
    n_prot = data["protein"].x.size(0)
    x_full = {nt: data[nt].x.to(device) for nt in data.node_types}

    runs, preds, hist, guards = {}, {}, {}, {}
    t0 = time.time()
    for sc in scenarios:
        runs[sc], preds[sc], hist[sc], guards[sc] = {}, {}, {}, {}
        for seed in seeds:
            splits = build_split(data, SCENARIO_TO_SPLIT[sc], cfg["data"]["train_ratio"],
                                 cfg["data"]["val_ratio"], seed)
            mp_cpu = build_message_passing_graph(data, splits[0], cfg["graph"]["version"])
            guards[sc][seed] = assert_no_leakage(mp_cpu, splits, n_prot)
            mp = {k: v.to(device) for k, v in mp_cpu.items()}
            print(f"\n{'#' * 70}\n# {sc} | seed {seed} | train={splits[0].size(1)}+{splits[1].size(1)} "
                  f"val={splits[2].size(1)}+{splits[3].size(1)} test={splits[4].size(1)}+{splits[5].size(1)} "
                  f"| leakage check OK\n{'#' * 70}")
            for name, spec in cfg["models"].items():
                print(f"  [{sc}/seed{seed}] {name}")
                res, p_test, h = run_one(name, spec, data, splits, mp, x_full, cfg, device, seed,
                                         ckpt_dir / f"seed{seed}" / f"{sc}_{name.lower()}.pt")
                runs[sc].setdefault(name, {})[seed] = res
                if seed == seeds[0]:
                    preds[sc][name] = p_test
                    hist[sc][name] = h
        print(f"[Time] elapsed {time.time() - t0:.0f}s")

    summary = summarize(runs)
    abl = cfg.get("ablations", {})
    deltas = paired_deltas(runs, abl.get("reference", "HGT"), abl.get("variants", [])) if abl else {}

    out_json = exp_dir / f"metrics_{tag}.json"
    out_json.write_text(json.dumps({
        "protocol": {"version": "v4", "graph": cfg["graph"]["version"], "seeds": seeds, "split": cfg["data"],
                     "training": cfg["training"], "model_defaults": cfg["model_defaults"],
                     "positive_label_edge_masking": True,
                     "leakage_guard": guards},
        "runs": {sc: {m: {str(s): r for s, r in bs.items()} for m, bs in ms.items()}
                 for sc, ms in runs.items()},
        "summary": summary, "ablation_deltas": deltas}, indent=2, default=str), encoding="utf-8")
    write_markdown(exp_dir / f"metrics_{tag}.md", summary, deltas, cfg, seeds)
    for sc in scenarios:
        save_latex_table_pm({m: r["test"] for m, r in summary[sc].items()},
                            fig_dir / sc / "table_mean_std.tex",
                            caption=f"Test results {sc}, mean $\\pm$ std over {len(seeds)} seeds.",
                            label=f"tab:{tag}-{sc.lower()}")
    if not args.no_figures:
        make_figures(summary, preds, hist, fig_dir, cfg["evaluation"]["n_bootstrap"], scenarios)

    print(f"\n[DONE] {out_json}\n       {exp_dir / f'metrics_{tag}.md'}")


if __name__ == "__main__":
    main()
