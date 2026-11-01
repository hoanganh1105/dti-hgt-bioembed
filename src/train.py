import argparse
import copy
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import HeteroData

import sys
from pathlib import Path

# Allow both `python src/train.py` and `python -m src.train` from the repo root.
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from graph_builder import EdgeType, build_message_passing_graph, mask_supervised_dti_edges
from data.sampling import BalancedSamplingConfig, TrainEdgeBalancer
from models import (
    HeteroGraphTransformer,
    PairMLPBaseline,
    RelationalMLPBaseline,
)

MODEL_CHOICES_BY_GRAPH = {
    "v1": ("mlp", "hgt"),
    "v2": ("relational_mlp", "hgt"),
    "v3": ("relational_mlp", "hgt"),  # v3 graph = v2-style aux relations (DDI/PPI/GDA)
}
MODEL_CHOICES = ("hgt", "relational_mlp", "mlp")

# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Data hygiene + split protocol
# -----------------------------

def deduplicate_labeled_edges(
    edge_index: torch.Tensor,
    edge_label: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    edge_label = edge_label.view(-1).long()

    if edge_index.size(1) != edge_label.numel():
        raise ValueError("edge_index and edge_label have incompatible sizes.")

    seen: Dict[Tuple[int, int], int] = {}
    keep: List[int] = []
    duplicates = 0

    for i in range(edge_index.size(1)):
        pair = (int(edge_index[0, i]), int(edge_index[1, i]))
        label = int(edge_label[i])

        previous = seen.get(pair)
        if previous is None:
            seen[pair] = label
            keep.append(i)
            continue

        if previous != label:
            raise ValueError(
                "Conflicting labels found for the same drug-protein pair: "
                f"pair={pair}, labels={previous} and {label}. "
                "Resolve aggregation in dataset.py before training."
            )

        duplicates += 1

    if duplicates == 0:
        return edge_index, edge_label, 0

    keep_idx = torch.tensor(
        keep,
        dtype=torch.long,
        device=edge_index.device,
    )
    return (
        edge_index[:, keep_idx],
        edge_label[keep_idx],
        duplicates,
    )


def _check_binary_labels(edge_label: torch.Tensor) -> None:
    labels = set(
        edge_label.view(-1).long().detach().cpu().tolist()
    )

    if not labels.issubset({0, 1}):
        raise ValueError(
            f"Expected binary edge labels {{0,1}}, got {sorted(labels)}."
        )

    if labels != {0, 1}:
        raise ValueError(
            f"Both classes are required; got labels={sorted(labels)}."
        )


def stratified_edge_split(
    edge_index: torch.Tensor,
    edge_label: torch.Tensor,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[torch.Tensor, ...]:

    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")

    edge_label = edge_label.view(-1).long()

    if edge_label.numel() != edge_index.size(1):
        raise ValueError("edge_label length must equal edge_index.size(1).")

    _check_binary_labels(edge_label)

    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0,1).")

    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0,1).")

    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.")

    generator = torch.Generator(device=edge_index.device)
    generator.manual_seed(seed)

    split = {}

    for label_value, name in ((1, "pos"), (0, "neg")):
        indices = torch.where(edge_label == label_value)[0]

        if indices.numel() < 3:
            raise ValueError(
                f"Need at least 3 examples for label={label_value}; "
                f"found {indices.numel()}."
            )

        perm = indices[
            torch.randperm(
                indices.numel(),
                generator=generator,
                device=edge_index.device,
            )
        ]

        n = perm.numel()
        n_train = max(1, int(train_ratio * n))
        n_val = max(1, int(val_ratio * n))

        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)

        if n_train + n_val >= n:
            n_train = max(1, n - n_val - 1)

        split[f"train_{name}"] = edge_index[:, perm[:n_train]]
        split[f"val_{name}"] = edge_index[
            :, perm[n_train:n_train + n_val]
        ]
        split[f"test_{name}"] = edge_index[
            :, perm[n_train + n_val:]
        ]

    return (
        split["train_pos"],
        split["train_neg"],
        split["val_pos"],
        split["val_neg"],
        split["test_pos"],
        split["test_neg"],
    )


def cold_node_split(
    edge_index: torch.Tensor,
    edge_label: torch.Tensor,
    node_axis: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[torch.Tensor, ...]:

    edge_label = edge_label.view(-1).long()
    _check_binary_labels(edge_label)

    if node_axis not in (0, 1):
        raise ValueError("node_axis must be 0 (drug) or 1 (protein).")

    nodes = torch.unique(edge_index[node_axis]).cpu()

    g = torch.Generator()
    g.manual_seed(seed)
    perm = nodes[torch.randperm(nodes.numel(), generator=g)]

    n = perm.numel()
    n_train = max(1, int(train_ratio * n))
    n_val = max(1, int(val_ratio * n))

    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    if n_train + n_val >= n:
        n_train = max(1, n - n_val - 1)

    train_nodes = set(perm[:n_train].tolist())
    val_nodes = set(perm[n_train:n_train + n_val].tolist())
    test_nodes = set(perm[n_train + n_val:].tolist())

    buckets = {"train": [], "val": [], "test": []}

    for i in range(edge_index.size(1)):
        node = int(edge_index[node_axis, i])

        if node in train_nodes:
            buckets["train"].append(i)
        elif node in val_nodes:
            buckets["val"].append(i)
        elif node in test_nodes:
            buckets["test"].append(i)

    result = []
    split_names = ("train", "val", "test")

    for split_name in split_names:
        idx = torch.tensor(
            buckets[split_name],
            dtype=torch.long,
            device=edge_index.device,
        )

        split_edges = edge_index[:, idx]
        split_labels = edge_label[idx]

        for label_value in (1, 0):
            mask = split_labels == label_value
            subset = split_edges[:, mask]

            if subset.size(1) == 0:
                raise ValueError(
                    f"{split_name} split has no label={label_value}. "
                    "Use random split or regenerate a larger/stratified dataset."
                )

            result.append(subset)

    return tuple(result)



def make_supervised_edges(
    pos_edges: torch.Tensor,
    neg_edges: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combine observed positive/negative edges; no random negatives are invented."""
    edge_label_index = torch.cat(
        [pos_edges, neg_edges],
        dim=1,
    )

    edge_label = torch.cat(
        [
            torch.ones(pos_edges.size(1), device=pos_edges.device),
            torch.zeros(neg_edges.size(1), device=neg_edges.device),
        ],
        dim=0,
    )

    return edge_label_index, edge_label


def sample_train_supervision(
    train_pos: torch.Tensor,
    train_neg: torch.Tensor,
    sup_ratio: float,
    seed: int,
    epoch: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a reproducible fraction of labels to supervise this epoch."""
    if not 0 < sup_ratio <= 1:
        raise ValueError("sup_ratio must be in (0, 1].")
    if train_pos.size(1) == 0 or train_neg.size(1) == 0:
        raise ValueError("Training requires positive and negative labeled pairs.")
    generator = torch.Generator(device=train_pos.device)
    generator.manual_seed(seed + epoch)
    n_pos = max(1, int(train_pos.size(1) * sup_ratio))
    n_neg = max(1, int(train_neg.size(1) * sup_ratio))
    pos_order = torch.randperm(train_pos.size(1), generator=generator, device=train_pos.device)
    neg_order = torch.randperm(train_neg.size(1), generator=generator, device=train_neg.device)
    return train_pos[:, pos_order[:n_pos]], train_neg[:, neg_order[:n_neg]]


# -----------------------------
# Evaluation / training
# -----------------------------

@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    model_kind: str,
    x_dict: Dict[str, torch.Tensor],
    mp_edge_index_dict: Dict[EdgeType, torch.Tensor],
    pos_edges: torch.Tensor,
    neg_edges: torch.Tensor,
) -> Tuple[float, float]:
    model.eval()

    edge_label_index, edge_label = make_supervised_edges(
        pos_edges,
        neg_edges,
    )

    if model_kind in {"hgt", "relational_mlp"}:
        logits = model(
            x_dict,
            mp_edge_index_dict,
            edge_label_index,
        )
    elif model_kind == "mlp":
        logits = model(
            x_dict,
            edge_label_index,
        )
    else:
        raise ValueError(f"Unknown model_kind={model_kind}")

    probs = logits.sigmoid().detach().cpu().numpy()
    labels = edge_label.long().detach().cpu().numpy()

    if len(np.unique(labels)) < 2:
        return 0.5, 0.5

    return (
        float(roc_auc_score(labels, probs)),
        float(average_precision_score(labels, probs)),
    )


def build_split(
    data: HeteroData,
    split_mode: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
):
    edge_store = data["drug", "binds", "protein"]

    edge_index, edge_label, duplicates = deduplicate_labeled_edges(
        edge_store.edge_index,
        edge_store.edge_label,
    )

    if duplicates:
        print(f"Collapsed exact duplicate labeled pairs: {duplicates}")

    if split_mode == "random":
        splits = stratified_edge_split(
            edge_index,
            edge_label,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
    elif split_mode == "cold_drug":
        splits = cold_node_split(
            edge_index,
            edge_label,
            node_axis=0,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
    elif split_mode == "cold_protein":
        splits = cold_node_split(
            edge_index,
            edge_label,
            node_axis=1,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown split_mode={split_mode}")

    (
        train_pos,
        train_neg,
        val_pos,
        val_neg,
        test_pos,
        test_neg,
    ) = splits

    # Final integrity check: exact pairs must not cross splits.
    def pairs(edges: torch.Tensor):
        return set(
            zip(
                edges[0].cpu().tolist(),
                edges[1].cpu().tolist(),
            )
        )

    sets = {
        "train": pairs(torch.cat([train_pos, train_neg], dim=1)),
        "val": pairs(torch.cat([val_pos, val_neg], dim=1)),
        "test": pairs(torch.cat([test_pos, test_neg], dim=1)),
    }

    names = list(sets)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = len(
                sets[names[i]].intersection(sets[names[j]])
            )

            if overlap:
                raise RuntimeError(
                    "Pair leakage detected between "
                    f"{names[i]} and {names[j]}: {overlap} pairs."
                )

    # Sanity check: train positives and observed negatives must be disjoint.
    train_pos_pairs = pairs(train_pos)
    train_neg_pairs = pairs(train_neg)

    if train_pos_pairs.intersection(train_neg_pairs):
        raise RuntimeError("Training positive/negative pairs overlap.")

    return splits


TRAIN_CONFIG = dict(
    hidden_channels=96,
    num_heads=4,
    num_layers=2,
    dropout=0.40,
    lr=5e-4,
    weight_decay=1e-3,
    sup_ratio=0.30,  # HGT: share of train positives used as labels each epoch
)


def train_one(
    data: HeteroData,
    graph_version: str = "v1",
    model_kind: str = "hgt",
    split_mode: str = "random",
    decoder_type: str = "concat_mlp",
    hidden_channels: int = 128,
    num_heads: int = 4,
    num_layers: int = 2,
    dropout: float = 0.30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    sup_ratio: float = 0.30,
    epochs: int = 100,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    imbalance: str = "pos_weight",  # "none" (arm A), "pos_weight" (B), "balanced" (C)
    patience: int = 15,
    log_every: int = 5,
    checkpoint_path: str = "src/data/raw/best_model.pt",
    save_checkpoint: bool = True,
):
    if imbalance not in ("none", "pos_weight", "balanced"):
        raise ValueError(
            f"Unknown imbalance={imbalance!r}; expected 'none', 'pos_weight' or 'balanced'."
        )
    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    x_dict = {
        node_type: data[node_type].x.to(device)
        for node_type in data.node_types
    }

    (
        train_pos,
        train_neg,
        val_pos,
        val_neg,
        test_pos,
        test_neg,
    ) = build_split(
        data=data,
        split_mode=split_mode,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    mp_edge_index_dict = None
    if model_kind in {"hgt", "relational_mlp"}:
        mp_edge_index_dict = {
            key: value.to(device)
            for key, value in build_message_passing_graph(
                data=data,
                train_pos_dti=train_pos,
                graph_version=graph_version,
            ).items()
        }

    if model_kind == "hgt":
        model = HeteroGraphTransformer(
            data=data,
            hidden_channels=hidden_channels,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            decoder_type=decoder_type,
        ).to(device)
    elif model_kind == "relational_mlp":
        model = RelationalMLPBaseline(
            data=data,
            hidden_channels=hidden_channels,
            dropout=dropout,
            decoder_type=decoder_type,
        ).to(device)
    elif model_kind == "mlp":
        model = PairMLPBaseline(
            data=data,
            hidden_channels=hidden_channels,
            dropout=dropout,
            decoder_type=decoder_type,
        ).to(device)
    else:
        raise ValueError(f"Unknown model_kind={model_kind}")

    full_train_edges, full_train_labels = make_supervised_edges(
        train_pos,
        train_neg,
    )

    n_pos = train_pos.size(1)
    n_neg = train_neg.size(1)

    balancer = None
    if imbalance == "balanced":
        # Branch C: 50/50 resampled epochs of the FULL train set, drawn
        # with replacement, re-drawn every epoch (train-only, seed=seed).
        # No pos_weight here: double correction is forbidden (doc rule #4).
        balancer = TrainEdgeBalancer(
            full_train_labels,
            BalancedSamplingConfig(seed=seed),
        )
        criterion = nn.BCEWithLogitsLoss()
        pos_weight = None
    elif imbalance == "pos_weight":
        # Branch B: cost-sensitive with pos_weight computed from train only.
        pos_weight = torch.tensor(
            [n_neg / max(n_pos, 1)],
            dtype=torch.float32,
            device=device,
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight,
        )
    else:
        # Branch A: no correction (baseline).
        pos_weight = None
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val_pr = -float("inf")
    best_val_roc = -float("inf")
    best_epoch = 0
    best_state = None
    bad_epochs = 0

    os.makedirs(
        os.path.dirname(checkpoint_path) or ".",
        exist_ok=True,
    )

    print(
        f"Split={split_mode} | Model={model_kind} | Imbalance={imbalance} | "
        f"train pos={n_pos:,}, neg={n_neg:,} | "
        f"val pos={val_pos.size(1):,}, neg={val_neg.size(1):,} | "
        f"test pos={test_pos.size(1):,}, neg={test_neg.size(1):,} | "
        f"pos_weight={'N/A' if pos_weight is None else f'{pos_weight.item():.3f}'}"
    )

    epoch_counter = 0  # balancer epoch index; 0-based per sampling.py contract

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if imbalance == "balanced":
            # Branch C: full-train balanced draw replaces the sup_ratio
            # supervision subsampling. mask_supervised_dti_edges stays in sync
            # with the positives actually labeled this epoch.
            train_edges, train_labels = balancer.resample(
                full_train_edges,
                full_train_labels,
                epoch_counter,
            )
            epoch_pos = train_edges[:, train_labels == 1]
            epoch_neg = train_edges[:, train_labels == 0]
            epoch_counter += 1
        else:
            epoch_pos, epoch_neg = sample_train_supervision(
                train_pos, train_neg, sup_ratio, seed, epoch,
            )
            train_edges, train_labels = make_supervised_edges(epoch_pos, epoch_neg)
        epoch_mp = (
            mask_supervised_dti_edges(
                mp_edge_index_dict, epoch_pos, data["protein"].num_nodes,
            )
            if mp_edge_index_dict is not None else None
        )

        if model_kind in {"hgt", "relational_mlp"}:
            logits = model(
                x_dict,
                epoch_mp,
                train_edges,
            )
        elif model_kind == "mlp":
            logits = model(
                x_dict,
                train_edges,
            )
        else:
            raise ValueError(f"Unknown model_kind={model_kind}")

        loss = criterion(logits, train_labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )
        optimizer.step()

        val_roc, val_pr = evaluate_split(
            model,
            model_kind,
            x_dict,
            mp_edge_index_dict,
            val_pos,
            val_neg,
        )

        if epoch == 1 or epoch % log_every == 0:
            train_roc, train_pr = evaluate_split(
                model,
                model_kind,
                x_dict,
                epoch_mp,
                epoch_pos,
                epoch_neg,
            )

            print(
                f"Epoch {epoch:03d} | Loss={loss.item():.4f} | "
                f"Train ROC={train_roc:.4f} PR={train_pr:.4f} | "
                f"Val ROC={val_roc:.4f} PR={val_pr:.4f}"
            )

        improved = (
            val_pr > best_val_pr + 1e-6
            or (
                abs(val_pr - best_val_pr) <= 1e-6
                and val_roc > best_val_roc
            )
        )

        if improved:
            best_val_pr = val_pr
            best_val_roc = val_roc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            torch.save(best_state, checkpoint_path)
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch={best_epoch}, "
                f"best Val PR-AUC={best_val_pr:.4f}, "
                f"Val ROC-AUC={best_val_roc:.4f}"
            )
            break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    test_roc, test_pr = evaluate_split(
        model,
        model_kind,
        x_dict,
        mp_edge_index_dict,
        test_pos,
        test_neg,
    )

    baseline_pr = test_pos.size(1) / (
        test_pos.size(1) + test_neg.size(1)
    )

    print("\nFinal test results")
    print(f"Best epoch   : {best_epoch}")
    print(f"Val ROC-AUC  : {best_val_roc:.4f}")
    print(f"Val PR-AUC   : {best_val_pr:.4f}")
    print(f"Test ROC-AUC : {test_roc:.4f}")
    print(f"Test PR-AUC  : {test_pr:.4f}")
    print(f"Test PR base : {baseline_pr:.4f}")
    print(f"Checkpoint   : {checkpoint_path}")

    return {
        "model": model_kind,
        "split": split_mode,
        "imbalance": imbalance,
        "hidden": hidden_channels,
        "heads": num_heads,
        "layers": num_layers,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "best_epoch": best_epoch,
        "best_val_roc": best_val_roc,
        "best_val_pr": best_val_pr,
        "test_roc": test_roc,
        "test_pr": test_pr,
        "test_pr_baseline": baseline_pr,
    }


def run_sweep(
    args: argparse.Namespace,
    data: HeteroData,
    graph_version: str,
) -> None:

    decoders = (
        "concat_mlp",
        "dot",
        "bilinear",
        "hadamard_mlp",
    )

    split_modes = (
        "random",
        "cold_drug",
        "cold_protein",
    )

    if graph_version not in MODEL_CHOICES_BY_GRAPH:
        raise ValueError(
            f"Unknown graph_version={graph_version!r}; expected one of "
            f"{sorted(MODEL_CHOICES_BY_GRAPH)}."
        )

    # Experimental design:
    #   V1: MLP + HGT
    #   V2: Relational MLP + HGT
    # Each version therefore has 2 models x 3 splits x 4 decoders = 24 runs.
    model_kinds = MODEL_CHOICES_BY_GRAPH[graph_version]

    # Fixed hyperparameters for all experiments.
    cfg = TRAIN_CONFIG.copy()

    total_runs = (
        len(model_kinds)
        * len(split_modes)
        * len(decoders)
    )

    run_id = 0

    checkpoint_dir = os.path.join(
        "checkpoints",
        graph_version,
    )

    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    print("\n" + "=" * 80)
    print("FULL DECODER SWEEP")
    print("=" * 80)
    print(f"Graph    : {graph_version}")
    print(f"Models   : {model_kinds}")
    print(f"Splits   : {split_modes}")
    print(f"Decoders : {decoders}")
    print(f"Imbalance: {args.imbalance}")
    print(f"Total    : {total_runs} runs")
    print(f"Output   : {checkpoint_dir}/")
    print("=" * 80)

    for model_kind in model_kinds:
        for split_mode in split_modes:
            for decoder_type in decoders:
                run_id += 1

                print("\n" + "=" * 80)
                print(
                    f"RUN {run_id}/{total_runs} | "
                    f"Graph={graph_version} | "
                    f"Model={model_kind} | "
                    f"Split={split_mode} | "
                    f"Decoder={decoder_type} | "
                    f"Imb={args.imbalance}"
                )
                print("=" * 80)

                suffix = "" if args.imbalance in ("pos_weight", "none") else f"_{args.imbalance}"
                checkpoint = os.path.join(
                    checkpoint_dir,
                    f"best_{model_kind}_{split_mode}_{decoder_type}{suffix}.pt",
                )

                train_one(
                    data=data,
                    graph_version=graph_version,
                    model_kind=model_kind,
                    split_mode=split_mode,
                    decoder_type=decoder_type,
                    epochs=args.epochs,
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    seed=args.seed,
                    imbalance=args.imbalance,
                    patience=args.patience,
                    log_every=args.log_every,
                    checkpoint_path=checkpoint,
                    save_checkpoint=not args.no_checkpoint,
                    **cfg,
                )

    print("\n" + "=" * 80)
    print("FULL DECODER SWEEP COMPLETED")
    print("=" * 80)
    print(f"Graph     : {graph_version}")
    print(f"Total runs: {total_runs}")
    print(f"Checkpoints saved under: {checkpoint_dir}/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DTI HGT / pair-MLP training"
    )

    parser.add_argument(
        "--graph",
        choices=("v1", "v2", "v3"),
        default="v3",
        help="Graph dataset version.",
    )
    parser.add_argument(
        "--imbalance",
        choices=("none", "pos_weight", "balanced"),
        default="pos_weight",
        help=(
            "Train-only class-imbalance arm. none = no correction "
            "(baseline arm A); pos_weight = cost-sensitive "
            "(arm B, loss weighted inv-pos-frequency); balanced = 50/50 "
            "resampled epochs of the full train set (arm C, no pos_weight)."
        ),
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="hgt",
    )
    parser.add_argument(
        "--decoder",
        choices=(
            "concat_mlp",
            "dot",
            "bilinear",
            "hadamard_mlp",
        ),
        default="concat_mlp",
    )
    parser.add_argument(
        "--split",
        choices=("random", "cold_drug", "cold_protein"),
        default="random",
    )

    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--no-checkpoint", action="store_true", help="Do not save model checkpoints (metrics-only runs for multi-seed)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    graph_path = os.path.join(
        "data",
        "processed",
        args.graph,
        "real_hetero_data.pt",
    )

    if not os.path.exists(graph_path):
        raise FileNotFoundError(
            f"Graph not found: {graph_path}"
        )

    print(f"Graph version : {args.graph}")
    print(f"Graph path    : {graph_path}")

    data = torch.load(
        graph_path,
        weights_only=False,
    )

    print(data)

    if "edge_label" not in data["drug", "binds", "protein"]:
        raise KeyError(
            'Missing edge_label on ("drug", "binds", "protein"). '
            "Regenerate dataset.py."
        )

    allowed_models = MODEL_CHOICES_BY_GRAPH[args.graph]

    if args.model not in allowed_models:
        raise ValueError(
            f"Model '{args.model}' is not available for graph {args.graph}. "
            f"Allowed models: {allowed_models}."
        )

    if args.sweep:
        run_sweep(
            args,
            data,
            graph_version=args.graph,
        )
        return

    cfg = TRAIN_CONFIG.copy()

    if args.hidden is not None:
        cfg["hidden_channels"] = args.hidden
    if args.heads is not None:
        cfg["num_heads"] = args.heads
    if args.layers is not None:
        cfg["num_layers"] = args.layers
    if args.dropout is not None:
        cfg["dropout"] = args.dropout
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.weight_decay is not None:
        cfg["weight_decay"] = args.weight_decay

    checkpoint_dir = os.path.join(
        "checkpoints",
        args.graph,
    )

    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    suffix = "" if args.imbalance in ("pos_weight", "none") else f"_{args.imbalance}"
    checkpoint = os.path.join(
        checkpoint_dir,
        f"best_{args.model}_{args.split}_{args.decoder}{suffix}.pt",
    )

    train_one(
        data=data,
        graph_version=args.graph,
        model_kind=args.model,
        split_mode=args.split,
        decoder_type=args.decoder,
        epochs=args.epochs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        imbalance=args.imbalance,
        patience=args.patience,
        log_every=args.log_every,
        checkpoint_path=checkpoint,
        **cfg,
    )

if __name__ == "__main__":
    main()
