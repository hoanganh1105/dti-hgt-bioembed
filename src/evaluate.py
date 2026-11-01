import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import HeteroData

from graph_builder import build_message_passing_graph
from data.sampling import BalancedSamplingConfig, TrainEdgeBalancer
from models import (
    HeteroGraphTransformer,
    PairMLPBaseline,
    RelationalMLPBaseline,
)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import (
    TRAIN_CONFIG,
    build_split,
    make_supervised_edges,
)
    TRAIN_CONFIG,
    build_split,
    make_supervised_edges,
)


MODEL_CHOICES = ("hgt", "relational_mlp", "mlp")
DECODER_CHOICES = (
    "concat_mlp",
    "dot",
    "bilinear",
    "hadamard_mlp",
)
SPLIT_CHOICES = (
    "random",
    "cold_drug",
    "cold_protein",
)
GRAPH_CHOICES = (
    "v1",
    "v2",
    "v3",
)
MODEL_CHOICES_BY_GRAPH = {
    "v1": ("mlp", "hgt"),
    "v2": ("relational_mlp", "hgt"),
    "v3": ("relational_mlp", "hgt"),
}
def load_graph(graph_path: str) -> HeteroData:
    """Load the persisted PyG HeteroData graph and validate required fields."""
    if not os.path.exists(graph_path):
        raise FileNotFoundError(
            f"Graph file not found: {graph_path}"
        )

    data = torch.load(
        graph_path,
        weights_only=False,
    )

    if "drug" not in data.node_types:
        raise KeyError(
            "Graph is missing node type 'drug'."
        )

    if "protein" not in data.node_types:
        raise KeyError(
            "Graph is missing node type 'protein'."
        )

    if ("drug", "binds", "protein") not in data.edge_types:
        raise KeyError(
            "Graph is missing edge type "
            "('drug', 'binds', 'protein')."
        )

    edge_store = data["drug", "binds", "protein"]

    if "edge_index" not in edge_store:
        raise KeyError(
            "Main DTI edge store is missing edge_index."
        )

    if "edge_label" not in edge_store:
        raise KeyError(
            'Main DTI edge store is missing "edge_label".'
        )

    if data["drug"].x.dim() != 2:
        raise ValueError(
            "drug.x must have shape "
            "[num_drugs, num_features]."
        )

    if data["protein"].x.dim() != 2:
        raise ValueError(
            "protein.x must have shape "
            "[num_proteins, num_features]."
        )

    return data


def build_model(
    data: HeteroData,
    model_kind: str,
    decoder_type: str,
    hidden_channels: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
) -> nn.Module:
    """Create the requested model with the requested decoder."""

    if model_kind == "hgt":
        return HeteroGraphTransformer(
            data=data,
            hidden_channels=hidden_channels,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            decoder_type=decoder_type,
        )

    if model_kind == "relational_mlp":
        return RelationalMLPBaseline(
            data=data,
            hidden_channels=hidden_channels,
            dropout=dropout,
            decoder_type=decoder_type,
        )

    if model_kind == "mlp":
        return PairMLPBaseline(
            data=data,
            hidden_channels=hidden_channels,
            dropout=dropout,
            decoder_type=decoder_type,
        )

    raise ValueError(
        f"Unknown model_kind={model_kind}"
    )


def resolve_checkpoint_path(
    checkpoint_dir: str,
    model_kind: str,
    split_mode: str,
    decoder_type: str,
    hidden_channels: str,
) -> Path:
    """
    Resolve checkpoint using the current training naming scheme.

    Current:
        best_{model}_{split}_{decoder}.pt

    Example:
        best_hgt_random_concat_mlp.pt
    """

    base_dir = Path(checkpoint_dir)

    checkpoint = (
        base_dir
        / str(hidden_channels)
        / f"best_{model_kind}_{split_mode}_{decoder_type}.pt"
    )

    if checkpoint.exists():
        return checkpoint

    raise FileNotFoundError(
        f"Checkpoint not found:\n"
        f"  {checkpoint}"
    )


def evaluate_case(
    data: HeteroData,
    graph_version: str,
    model_kind: str,
    decoder_type: str,
    split_mode: str,
    seed: int,
    checkpoint_dir: str,
    train_ratio: float,
    val_ratio: float,
    graph_path: str,
) -> Dict[str, object]:
    """Evaluate one model / decoder / split combination."""

    cfg = TRAIN_CONFIG

    checkpoint_path = resolve_checkpoint_path(
        checkpoint_dir=checkpoint_dir,
        model_kind=model_kind,
        split_mode=split_mode,
        decoder_type=decoder_type,
        hidden_channels=cfg["hidden_channels"],
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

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

    x_dict = {
        node_type: data[node_type].x.to(device)
        for node_type in data.node_types
    }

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

    model = build_model(
        data=data,
        model_kind=model_kind,
        decoder_type=decoder_type,
        hidden_channels=cfg["hidden_channels"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model.eval()

    with torch.no_grad():
        edge_label_index, edge_label = (
            make_supervised_edges(
                test_pos,
                test_neg,
            )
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

        probs = (
            logits
            .sigmoid()
            .detach()
            .cpu()
            .numpy()
        )

        labels = (
            edge_label
            .long()
            .detach()
            .cpu()
            .numpy()
        )

    if len(np.unique(labels)) < 2:
        roc_auc = 0.5
        pr_auc = 0.5
    else:
        roc_auc = float(
            roc_auc_score(
                labels,
                probs,
            )
        )

        pr_auc = float(
            average_precision_score(
                labels,
                probs,
            )
        )

    n_train_pos = int(train_pos.size(1))
    n_train_neg = int(train_neg.size(1))

    n_val_pos = int(val_pos.size(1))
    n_val_neg = int(val_neg.size(1))

    n_test_pos = int(test_pos.size(1))
    n_test_neg = int(test_neg.size(1))

    pr_baseline = (
        n_test_pos
        / max(
            n_test_pos + n_test_neg,
            1,
        )
    )

    return {
        "model": model_kind,
        "decoder": decoder_type,
        "split": split_mode,
        "seed": seed,

        "hidden_channels": cfg["hidden_channels"],
        "num_heads": cfg["num_heads"],
        "num_layers": cfg["num_layers"],
        "dropout": cfg["dropout"],

        "device": str(device),

        "train_pos": n_train_pos,
        "train_neg": n_train_neg,

        "val_pos": n_val_pos,
        "val_neg": n_val_neg,

        "test_pos": n_test_pos,
        "test_neg": n_test_neg,

        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "pr_baseline": float(pr_baseline),

        "checkpoint": str(checkpoint_path),
        "graph": graph_path,
    }


def print_case_result(
    result: Dict[str, object],
) -> None:
    print(
        f"[{result['model'].upper():3s} | "
        f"{result['decoder']:14s} | "
        f"{result['split']:12s}] "
        f"ROC-AUC={result['roc_auc']:.4f} | "
        f"PR-AUC={result['pr_auc']:.4f} | "
        f"PR base={result['pr_baseline']:.4f} | "
        f"test={result['test_pos']:,}+/"
        f"{result['test_neg']:,}-"
    )


def print_summary(
    results: List[Dict[str, object]],
) -> None:
    if not results:
        return

    print("\n" + "=" * 112)
    print("EVALUATION SUMMARY")
    print("=" * 112)

    header = (
        f"{'Model':<8}"
        f"{'Decoder':<16}"
        f"{'Split':<16}"
        f"{'ROC-AUC':>10}"
        f"{'PR-AUC':>10}"
        f"{'PR Base':>10}"
        f"{'Test+':>10}"
        f"{'Test-':>10}"
    )

    print(header)
    print("-" * len(header))

    for row in results:
        print(
            f"{row['model']:<8}"
            f"{row['decoder']:<16}"
            f"{row['split']:<16}"
            f"{row['roc_auc']:>10.4f}"
            f"{row['pr_auc']:>10.4f}"
            f"{row['pr_baseline']:>10.4f}"
            f"{row['test_pos']:>10,}"
            f"{row['test_neg']:>10,}"
        )

    print("=" * 112)


def save_results(
    results: List[Dict[str, object]],
    output_path: str,
) -> None:
    if not results:
        return

    output = Path(output_path)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print(
        f"\nSaved evaluation results to: {output}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate trained DTI HGT, relational-MLP, and MLP "
            "models across multiple decoders and splits."
        )
    )

    parser.add_argument(
        "--graph",
        choices=GRAPH_CHOICES,
        default="v1",
        help="Graph dataset version.",
    )

    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=(
            "Directory containing model checkpoints."
        ),
    )

    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES + ("all",),
        default="all",
        help="Model to evaluate.",
    )

    parser.add_argument(
        "--decoder",
        choices=DECODER_CHOICES + ("all",),
        default="all",
        help="Decoder type to evaluate.",
    )

    parser.add_argument(
        "--split",
        choices=SPLIT_CHOICES + ("all",),
        default="all",
        help="Split protocol to evaluate.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Must match the seed used during training."
        ),
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--output",
        default=None,
        help="CSV output path.",
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Stop immediately when one requested "
            "checkpoint is missing."
        ),
    )
    parser.add_argument(
            "--hidden",
            type=int,
            default=None,
        )
    args = parser.parse_args()

    graph_path = os.path.join(
        "data",
        "processed",
        args.graph,
        "real_hetero_data.pt",
    )
    checkpoint_dir = (
        args.checkpoint_dir
        if args.checkpoint_dir is not None
        else os.path.join("checkpoints", args.graph)
    )
    if args.output is not None:
            output_path = args.output
    else:
        if args.hidden is not None:
                TRAIN_CONFIG["hidden_channels"] = args.hidden
        hidden_dim = TRAIN_CONFIG["hidden_channels"]
        output_path = os.path.join(
            "data",
            "processed",
            args.graph,
            f"evaluation_results_{args.graph}_{hidden_dim}.csv",
        )

    data = load_graph(graph_path)

    if args.model == "all":
        models = MODEL_CHOICES_BY_GRAPH[args.graph]
    else:
        allowed_models = MODEL_CHOICES_BY_GRAPH[args.graph]
        if args.model not in allowed_models:
            raise ValueError(
                f"Model '{args.model}' is not available for graph {args.graph}. "
                f"Allowed models: {allowed_models}."
            )
        models = (args.model,)

    decoders = (
        DECODER_CHOICES
        if args.decoder == "all"
        else (args.decoder,)
    )

    splits = (
        SPLIT_CHOICES
        if args.split == "all"
        else (args.split,)
    )

    total_cases = (
        len(models)
        * len(decoders)
        * len(splits)
    )

    print(f"Graph version  : {args.graph}")
    print(f"Graph          : {graph_path}")
    print(
        f"Checkpoint dir : {checkpoint_dir}"
    )
    print(
        f"Seed           : {args.seed}"
    )
    print(
        f"Models         : {', '.join(models)}"
    )
    print(
        f"Decoders       : {', '.join(decoders)}"
    )
    print(
        f"Splits         : {', '.join(splits)}"
    )
    print(
        f"Total cases    : {total_cases}"
    )
    print(
        f"Device         : "
        f"{'cuda' if torch.cuda.is_available() else 'cpu'}"
    )

    print("\nTraining configuration:")
    print(
        f"  hidden_channels = "
        f"{TRAIN_CONFIG['hidden_channels']}"
    )
    print(
        f"  num_heads       = "
        f"{TRAIN_CONFIG['num_heads']}"
    )
    print(
        f"  num_layers      = "
        f"{TRAIN_CONFIG['num_layers']}"
    )
    print(
        f"  dropout         = "
        f"{TRAIN_CONFIG['dropout']}"
    )
    print(
        f"  lr              = "
        f"{TRAIN_CONFIG['lr']}"
    )
    print(
        f"  weight_decay    = "
        f"{TRAIN_CONFIG['weight_decay']}"
    )

    results: List[Dict[str, object]] = []
    failures: List[str] = []

    case_id = 0

    for model_kind in models:
        for split_mode in splits:
            for decoder_type in decoders:
                case_id += 1

                print("\n" + "-" * 96)
                print(
                    f"CASE {case_id}/{total_cases} | "
                    f"{model_kind.upper()} | "
                    f"{split_mode} | "
                    f"{decoder_type}"
                )
                print("-" * 96)

                try:
                    result = evaluate_case(
                        data=data,
                        graph_version=args.graph,
                        model_kind=model_kind,
                        decoder_type=decoder_type,
                        split_mode=split_mode,
                        seed=args.seed,
                        checkpoint_dir=checkpoint_dir,
                        train_ratio=args.train_ratio,
                        val_ratio=args.val_ratio,
                        graph_path=graph_path,
                    )

                    results.append(result)
                    print_case_result(result)

                except Exception as exc:
                    message = (
                        f"{model_kind}/"
                        f"{split_mode}/"
                        f"{decoder_type}: "
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    )

                    failures.append(message)

                    print(
                        f"FAILED: {message}"
                    )

                    if args.strict:
                        raise

    print_summary(results)

    if results:
        save_results(
            results,
            output_path,
        )

    if failures:
        print("\n" + "=" * 112)
        print("FAILED CASES")
        print("=" * 112)

        for failure in failures:
            print(f"  - {failure}")

    if not results:
        raise RuntimeError(
            "No evaluation case completed successfully."
        )


if __name__ == "__main__":
    main()