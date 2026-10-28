"""
Link prediction metrics for DTI (Drug-Target Interaction).

Primary metrics:
    - AUROC  (area under ROC curve)
    - AUPRC  (area under PR curve) - main metric, DTI is imbalanced
Secondary:
    - MRR, Hits@K  (per-drug ranking)
    - Best-threshold F1
    - Bootstrap 95% CI
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------
def compute_link_pred_metrics(
    y_true: torch.Tensor,
    y_logits: torch.Tensor,
    drug_ids: torch.Tensor | None = None,
    protein_ids: torch.Tensor | None = None,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Compute AUROC, AUPRC, best-F1, MRR, Hits@K."""
    yt = y_true.detach().cpu().numpy().astype(int)
    yp = torch.sigmoid(y_logits).detach().cpu().numpy()
    has_both = len(np.unique(yt)) > 1

    metrics = {
        "auroc": float(roc_auc_score(yt, yp)) if has_both else float("nan"),
        "auprc": float(average_precision_score(yt, yp)) if has_both else float("nan"),
        "n_samples": int(len(yt)),
        "n_pos": int(yt.sum()),
    }

    # Best-threshold F1 chosen ON THE SAME SET (oracle, reporting only).
    # Do NOT use it as a deployment metric: use f1_at_val_thr from
    # threshold_metrics(), whose threshold is selected on validation.
    if has_both:
        best_f1 = 0.0
        for t in np.linspace(0.05, 0.95, 19):
            f1 = f1_score(yt, (yp >= t).astype(int), zero_division=0)
            best_f1 = max(best_f1, f1)
        metrics["f1_best"] = float(best_f1)

    # MRR / Hits@K (per-drug ranking)
    if drug_ids is not None and protein_ids is not None:
        mrr, hits = _mrr_hits(yt, yp, drug_ids.cpu().numpy(), ks=ks)
        metrics["mrr"] = mrr
        for k, v in hits.items():
            metrics[f"hits@{k}"] = v

    return metrics


def _mrr_hits(y_true, y_prob, drug_ids, ks=(1, 5, 10)):
    """For each drug, rank all its protein candidates."""
    ranks = []
    hits = {k: [] for k in ks}

    for d in np.unique(drug_ids):
        m = drug_ids == d
        yt, yp = y_true[m], y_prob[m]
        if yt.sum() == 0:
            continue
        order = np.argsort(-yp)
        pos_pos = np.where(yt[order] == 1)[0]
        if len(pos_pos) == 0:
            continue
        first = pos_pos[0]
        ranks.append(first + 1)
        for k in ks:
            hits[k].append(float(first < k))

    mrr = float(np.mean(1.0 / np.array(ranks))) if ranks else float("nan")
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in hits.items()}
    return mrr, out


# ---------------------------------------------------------------------------
# Validation-selected threshold
# ---------------------------------------------------------------------------
def select_threshold(y_true, y_prob, grid=None) -> float:
    """Return the probability threshold maximising F1 on (y_true, y_prob).

    Call it on the VALIDATION split only, then apply it unchanged to test
    with threshold_metrics().
    """
    yt = y_true.detach().cpu().numpy().astype(int) if torch.is_tensor(y_true) else np.asarray(y_true).astype(int)
    yp = y_prob.detach().cpu().numpy() if torch.is_tensor(y_prob) else np.asarray(y_prob)
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(yt, (yp >= t).astype(int), zero_division=0)
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(t)
    return best_t


def threshold_metrics(y_true, y_prob, threshold: float) -> dict:
    """Precision / recall / F1 / accuracy at a FIXED (validation-chosen) threshold."""
    yt = y_true.detach().cpu().numpy().astype(int) if torch.is_tensor(y_true) else np.asarray(y_true).astype(int)
    yp = y_prob.detach().cpu().numpy() if torch.is_tensor(y_prob) else np.asarray(y_prob)
    pred = (yp >= threshold).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "threshold": float(threshold),
        "f1_at_val_thr": float(f1),
        "precision_at_val_thr": float(prec),
        "recall_at_val_thr": float(rec),
        "acc_at_val_thr": float((tp + tn) / max(len(yt), 1)),
    }


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------
def aggregate_seeds(per_seed: list[dict]) -> dict:
    """Mean / sample-std (ddof=1) of every scalar metric over seeds.

    per_seed: list of flat metric dicts. Returns {key: {"mean","std","n"}}.
    List-valued entries (e.g. CI bounds) are skipped.
    """
    keys = sorted({k for d in per_seed for k, v in d.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)})
    out = {}
    for k in keys:
        vals = np.array([d[k] for d in per_seed if isinstance(d.get(k), (int, float))], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "n": int(len(vals)),
        }
    return out


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------
def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=500, alpha=0.95, seed=42):
    """Percentile bootstrap CI. metric_fn: (y_true_np, y_prob_np) -> float."""
    yt = y_true.detach().cpu().numpy().astype(int) if torch.is_tensor(y_true) else np.asarray(y_true)
    yp = y_prob.detach().cpu().numpy() if torch.is_tensor(y_prob) else np.asarray(y_prob)

    rng = np.random.default_rng(seed)
    n = len(yt)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = yt[idx], yp[idx]
        if len(np.unique(yb)) < 2:
            continue
        try:
            scores.append(metric_fn(yb, pb))
        except Exception:
            continue

    scores = np.array(scores)
    if len(scores) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(metric_fn(yt, yp))
    lo = float(np.percentile(scores, (1 - alpha) / 2 * 100))
    hi = float(np.percentile(scores, (1 + alpha) / 2 * 100))
    return point, lo, hi


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------
def print_metrics(metrics: dict, title: str = "METRICS"):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    for k, v in metrics.items():
        if isinstance(v, float):
            if np.isnan(v):
                print(f"  {k:<15}: -")
            else:
                print(f"  {k:<15}: {v:.4f}")
        else:
            print(f"  {k:<15}: {v}")
    print(f"{'=' * 60}")