"""
xai_bridge.py  -  Model/Evaluation side of the XAI hand-off.
Vị trí: src/utils/xai_bridge.py  (chạy với src/ nằm trong sys.path).

FIX (so với bản cũ):
  - build_mp_context() gọi build_message_passing_graph với ĐÚNG thứ tự
    keyword (data=..., train_pos_dti=..., graph_version=...) — bản cũ
    truyền vị trí (train_pos, data) nên sai tham số.
  - Thêm tham số graph_version, mặc định "v1". Với graph có DISEASE phải
    truyền graph_version="v2" khớp lúc train, nếu không metadata edge type
    sẽ khác → load_state_dict(strict=True) fail.
  - verify_parity / main cũng nhận graph_version để đồng bộ.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import HeteroData

from train import (
    TRAIN_CONFIG,
    build_split,
    make_supervised_edges,
)
# Import thẳng từ graph_builder, không mượn qua train — tránh nhầm signature.
from graph_builder import build_message_passing_graph

from utils.xai import (
    ExplainableHGT,
    extract_layer_attention,
    load_real_checkpoint,
)

DTI = ("drug", "binds", "protein")
EdgeType = Tuple[str, str, str]


# ---------------------------------------------------------------------------
# 1. Split + message-passing graph
# ---------------------------------------------------------------------------
def build_mp_context(
    data: HeteroData,
    split_mode: str = "random",
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    graph_version: str = "v1",          # "v1": drug-protein | "v2": có disease
) -> Dict[str, object]:
    """Dựng lại split + mp_edge_index_dict y như evaluate.py / train.py."""
    (train_pos, train_neg, val_pos, val_neg,
     test_pos, test_neg) = build_split(
        data=data,
        split_mode=split_mode,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    mp_edge_index_dict = build_message_passing_graph(
        data=data,
        train_pos_dti=train_pos,
        graph_version=graph_version,        # FIX: đúng keyword + có version
    )

    return dict(
        train_pos=train_pos, train_neg=train_neg,
        val_pos=val_pos, val_neg=val_neg,
        test_pos=test_pos, test_neg=test_neg,
        mp_edge_index_dict=mp_edge_index_dict,
    )


def build_mp_data(
    data: HeteroData,
    mp_edge_index_dict: Dict[EdgeType, torch.Tensor],
) -> HeteroData:
    """HeteroData feature + cạnh message passing (train positives).
    Giữ MỌI node type / edge type có trong mp_edge_index_dict — kể cả
    ("drug","treats","disease") / ("protein","associates","disease") nếu
    graph_version="v2" sinh ra chúng, vì TokenExplainer._context dùng
    k_hop_subgraph quét toàn bộ edge_types."""
    mp = HeteroData()
    for nt in data.node_types:
        mp[nt].x = data[nt].x
    for et, ei in mp_edge_index_dict.items():
        mp[et].edge_index = ei
    return mp


# ---------------------------------------------------------------------------
# 2. Load checkpoint
# ---------------------------------------------------------------------------
def checkpoint_path(
    checkpoint_dir: str,
    split_mode: str,
    decoder_type: str,
    model_kind: str = "hgt",
    graph_version: Optional[str] = None,
) -> Path:
    """Cùng quy ước tên với evaluate.resolve_checkpoint_path.
    Nếu train.py lưu theo checkpoints/<graph_version>/best_..., ưu tiên
    đường đó; fallback về checkpoints/best_... cho các checkpoint cũ."""
    p_root = Path(checkpoint_dir)
    if graph_version:
        cand = p_root / graph_version / f"best_{model_kind}_{split_mode}_{decoder_type}.pt"
        if cand.exists():
            return cand
    p_flat = p_root / f"best_{model_kind}_{split_mode}_{decoder_type}.pt"
    if p_flat.exists():
        return p_flat
    raise FileNotFoundError(
        f"Checkpoint not found in {p_root} "
        f"(tried {graph_version}/{p_flat.name} and {p_flat.name})"
    )


def load_xai_model(
    data: HeteroData,
    split_mode: str = "random",
    decoder_type: str = "concat_mlp",
    checkpoint_dir: str = "checkpoints",
    graph_version: Optional[str] = None,
    cfg: Optional[dict] = None,
) -> ExplainableHGT:
    """ExplainableHGT + strict=True, hyper-param từ TRAIN_CONFIG.
    `data` PHẢI có cùng metadata node/edge type với lúc train (kể cả disease),
    vì tên tham số HGTConv phụ thuộc data.metadata()."""
    cfg = cfg or TRAIN_CONFIG
    path = checkpoint_path(
        checkpoint_dir, split_mode, decoder_type,
        model_kind="hgt", graph_version=graph_version,
    )
    return load_real_checkpoint(
        data, str(path),
        hidden_channels=cfg["hidden_channels"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        decoder_type=decoder_type,
    )


# ---------------------------------------------------------------------------
# 3. Điểm thật cho một cặp (drug, protein)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_pair(
    model: ExplainableHGT,
    x_dict: Dict[str, torch.Tensor],
    mp_edge_index_dict: Dict[EdgeType, torch.Tensor],
    drug_idx: int,
    protein_idx: int,
) -> Dict[str, float]:
    model.eval()
    eli = torch.tensor([[drug_idx], [protein_idx]], dtype=torch.long)
    logit = model(x_dict, mp_edge_index_dict, eli).item()
    return {"logit": logit, "prob": float(torch.sigmoid(torch.tensor(logit)))}


# ---------------------------------------------------------------------------
# 4. Parity check
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_parity(
    data: HeteroData,
    split_mode: str = "random",
    decoder_type: str = "concat_mlp",
    checkpoint_dir: str = "checkpoints",
    graph_version: str = "v1",
    seed: int = 42,
    atol: float = 1e-5,
) -> Dict[str, object]:
    from models import HeteroGraphTransformer

    cfg = TRAIN_CONFIG
    ctx = build_mp_context(
        data, split_mode, seed, graph_version=graph_version,
    )
    mp = ctx["mp_edge_index_dict"]
    x_dict = {nt: data[nt].x for nt in data.node_types}
    eli, labels = make_supervised_edges(ctx["test_pos"], ctx["test_neg"])

    ref = HeteroGraphTransformer(
        data=data,
        hidden_channels=cfg["hidden_channels"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        decoder_type=decoder_type,
    )
    path = checkpoint_path(
        checkpoint_dir, split_mode, decoder_type,
        model_kind="hgt", graph_version=graph_version,
    )
    ref.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    ref.eval()

    xai = load_xai_model(
        data, split_mode, decoder_type, checkpoint_dir, graph_version,
    )

    a = ref(x_dict, mp, eli)
    b = xai(x_dict, mp, eli)
    max_diff = (a - b).abs().max().item()

    y = labels.long().numpy()
    pa, pb = a.sigmoid().numpy(), b.sigmoid().numpy()
    res: Dict[str, object] = {
        "max_abs_logit_diff": max_diff,
        "logits_match": max_diff <= atol,
        "roc_auc_ref": float(roc_auc_score(y, pa)),
        "roc_auc_xai": float(roc_auc_score(y, pb)),
        "pr_auc_ref": float(average_precision_score(y, pa)),
        "pr_auc_xai": float(average_precision_score(y, pb)),
    }

    attn_ok = []
    for i, conv in enumerate(xai.convs):
        alpha, idx = conv.last_alpha, conv.last_alpha_index
        sums = torch.zeros(int(idx.max()) + 1, alpha.size(1)).index_add_(
            0, idx.cpu(), alpha.cpu()
        )
        nz = sums[sums > 0]
        attn_ok.append(bool(torch.allclose(nz, torch.ones_like(nz), atol=1e-4)))
    res["attention_softmax_ok_per_layer"] = attn_ok

    dti_attn = extract_layer_attention(xai, mp, DTI, layer=-1)
    res["dti_attention_shape"] = tuple(dti_attn.shape)
    res["dti_attention_edges_match_train_pos"] = (
        dti_attn.size(0) == ctx["train_pos"].size(1)
    )
    return res


def main() -> None:
    from evaluate import load_graph

    ap = argparse.ArgumentParser(
        description="Parity check ExplainableHGT vs HeteroGraphTransformer"
    )
    ap.add_argument("--graph", default="data/processed/real_hetero_data.pt")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--graph-version", default="v1", choices=["v1", "v2"],
                    help="v2 = graph có disease")
    ap.add_argument("--split", default="random",
                    choices=["random", "cold_drug", "cold_protein"])
    ap.add_argument("--decoder", default="concat_mlp",
                    choices=["concat_mlp", "dot", "bilinear", "hadamard_mlp"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = load_graph(args.graph)
    res = verify_parity(
        data, args.split, args.decoder,
        args.checkpoint_dir, args.graph_version, args.seed,
    )
    print("=" * 60)
    for k, v in res.items():
        print(f"  {k:<40}: {v}")
    print("=" * 60)
    ok = res["logits_match"] and all(res["attention_softmax_ok_per_layer"])
    print("PARITY OK" if ok else "PARITY FAILED — kiểm tra hyper-param/tên tham số")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()