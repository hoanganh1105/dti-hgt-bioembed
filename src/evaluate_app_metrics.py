"""Regenerate the held-out test reports that the demo app shows on its Evaluation tab.

The app refuses to display a metric whose report does not name a checkpoint whose
bytes still hash to the recorded SHA-256, so these reports cannot be hand-edited
into agreement with a model. Run this script once per clone:

    python src/evaluate_app_metrics.py

It writes one report per scenario into data/processed/ (git-tracked), evaluating
each bilinear checkpoint through the same code path the app uses for inference.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from utils.xai import (  # noqa: E402
    align_data_to_checkpoint,
    build_inference_context,
    load_hetero_data,
    load_real_checkpoint,
    split_labeled_pairs,
)

SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
GRAPH_VERSION = "v1"
# Architecture of the shipped bilinear checkpoints; load_real_checkpoint verifies it.
HIDDEN_CHANNELS, NUM_HEADS, NUM_LAYERS, DROPOUT = 96, 4, 2, 0.40
SCENARIOS = {
    "random": ("best_hgt_random_bilinear.pt", "app_random_bilinear_test_metrics.json"),
    "cold_drug": ("best_hgt_cold_drug_bilinear.pt", "app_cold_drug_bilinear_test_metrics.json"),
    "cold_protein": ("best_hgt_cold_protein_bilinear.pt", "app_cold_protein_bilinear_test_metrics.json"),
}


@torch.no_grad()
def scores_for(model, data, edge_index):
    model.eval()
    logits = model(data.x_dict, data.edge_index_dict, edge_index)
    return torch.sigmoid(logits.view(-1)).numpy()


def summarize(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    return {
        "n": int(len(labels)),
        "positive": int(labels.sum()),
        "positive_fraction": float(labels.mean()),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc_average_precision": float(average_precision_score(labels, probabilities)),
        "threshold": float(threshold),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "true_positive": int(((predicted == 1) & (labels == 1)).sum()),
        "true_negative": int(((predicted == 0) & (labels == 0)).sum()),
        "false_positive": int(((predicted == 1) & (labels == 0)).sum()),
        "false_negative": int(((predicted == 0) & (labels == 1)).sum()),
    }


def best_f1_threshold(scores, labels):
    """Maximise validation F1 over every distinct score, without rounding.

    Rounding the sweep to a grid loses the exact threshold the app then prints,
    so the cut is taken between distinct scores and checked against sklearn.
    """
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    true_positives = np.cumsum(sorted_labels)
    predicted_positives = np.arange(1, len(sorted_labels) + 1)
    total_positives = max(int(labels.sum()), 1)
    f1_curve = 2 * true_positives / (predicted_positives + total_positives)
    # Ties must fall on the same side of the cut, so only cut between distinct scores.
    distinct = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    f1_curve = np.where(distinct, f1_curve, -1.0)
    best = int(np.argmax(f1_curve))
    threshold, value = float(sorted_scores[best]), float(f1_curve[best])
    check = f1_score(labels, (scores >= threshold).astype(int), zero_division=0)
    if abs(check - value) >= 1e-9:
        raise AssertionError(f"threshold sweep disagrees with sklearn: {check} vs {value}")
    return threshold, value


def evaluate(split_mode, checkpoint_name, output_name):
    checkpoint_path = ROOT / "checkpoints" / checkpoint_name
    graph_path = ROOT / "data/processed/real_hetero_data.pt"
    for required in (checkpoint_path, graph_path):
        if not required.is_file():
            raise SystemExit(f"Missing {required.relative_to(ROOT)}; this script needs the real graph "
                             "and the trained checkpoints before it can produce a report.")
    raw = load_hetero_data(graph_path)
    splits = split_labeled_pairs(raw, split_mode=split_mode, seed=SEED,
                                 train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)
    context = build_inference_context(raw, split_mode=split_mode, seed=SEED,
                                      train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO,
                                      graph_version=GRAPH_VERSION)
    data = align_data_to_checkpoint(context, checkpoint_path)
    model = load_real_checkpoint(data, checkpoint_path, hidden_channels=HIDDEN_CHANNELS,
                                 num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
                                 dropout=DROPOUT, decoder_type="bilinear")

    validation, test = splits["val"], splits["test"]
    validation_scores = scores_for(model, data, validation["edge_index"])
    validation_labels = validation["labels"].numpy()
    test_scores = scores_for(model, data, test["edge_index"])
    test_labels = test["labels"].numpy()
    threshold, validation_f1 = best_f1_threshold(validation_scores, validation_labels)

    report = {
        "checkpoint": str(Path("checkpoints") / checkpoint_name),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "scenario": split_mode,
        "protocol": (f"utils.xai split_labeled_pairs/build_inference_context; {split_mode} split "
                     f"reconstructed with seed={SEED}, train_ratio={TRAIN_RATIO}, val_ratio={VAL_RATIO}; "
                     f"graph {GRAPH_VERSION} training-positive DTI context; bilinear decoder"),
        "threshold_selected_on_validation": threshold,
        "validation_f1_at_selected_threshold": validation_f1,
        "all_test_at_0_5": summarize(test_labels, test_scores, 0.5),
        "all_test_at_validation_threshold": summarize(test_labels, test_scores, threshold),
    }
    output = ROOT / "data/processed" / output_name
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    metrics = report["all_test_at_validation_threshold"]
    print(f"{split_mode:13s} AUROC={metrics['auroc']:.4f} AUPRC={metrics['auprc_average_precision']:.4f} "
          f"F1={metrics['f1']:.4f} thr={threshold:.4f} n={metrics['n']} -> {output.name}")


def main():
    torch.manual_seed(SEED)
    for mode, (checkpoint, output) in SCENARIOS.items():
        evaluate(mode, checkpoint, output)
    print("\nReports written. Restart the app to see the Evaluation cards fill in.")


if __name__ == "__main__":
    main()
