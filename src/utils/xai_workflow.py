"""Shared configuration for standalone XAI workflows."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from utils.xai import align_data_to_checkpoint, build_inference_context, load_hetero_data, load_real_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def workflow_parser(description):
    """Build common graph and checkpoint arguments."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("DTI_DATA_PATH", ROOT / "data/processed/real_hetero_data.pt")))
    parser.add_argument("--mappings", type=Path, default=Path(os.environ.get("DTI_ENTITY_MAPPINGS", ROOT / "data/processed/entity_mappings.json")))
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("DTI_CHECKPOINT_PATH", ROOT / "checkpoints/best_hgt_cold_drug_bilinear.pt")))
    parser.add_argument("--split", choices=("random", "cold_drug", "cold_protein"), default=os.environ.get("DTI_SPLIT_MODE", "cold_drug"))
    parser.add_argument("--graph-version", choices=("v1", "v2"), default=os.environ.get("DTI_GRAPH_VERSION", "v1"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("DTI_SEED", "42")))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--hidden-channels", type=int, default=96)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--decoder-type", default=os.environ.get("DTI_DECODER_TYPE", "bilinear"))
    return parser


def load_workflow(args):
    """Load the exact checkpoint training context and external identifiers."""
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    raw_data = load_hetero_data(args.data)
    data = build_inference_context(raw_data, split_mode=args.split, seed=args.seed,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio, graph_version=args.graph_version)
    data = align_data_to_checkpoint(data, args.checkpoint)
    config = dict(hidden_channels=args.hidden_channels, num_heads=args.num_heads,
        num_layers=args.num_layers, dropout=args.dropout, decoder_type=args.decoder_type)
    model = load_real_checkpoint(data, args.checkpoint, **config)
    mappings = json.loads(args.mappings.read_text(encoding="utf-8"))
    drug_ids = {int(index): identity for identity, index in mappings["drug"].items()}
    protein_ids = {int(index): identity for identity, index in mappings.get("protein", mappings.get("target", {})).items()}
    return SimpleNamespace(raw_data=raw_data, data=data, model=model,
        drug_ids=drug_ids, protein_ids=protein_ids, model_config=config)
