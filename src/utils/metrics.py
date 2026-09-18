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

    # Best-threshold F1 (reporting only)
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