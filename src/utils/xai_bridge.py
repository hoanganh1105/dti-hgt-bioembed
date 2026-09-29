"""
xai_bridge.py  -  Model/Evaluation side of the XAI hand-off.
Vị trí đề xuất: src/utils/xai_bridge.py  (chạy với src/ nằm trong sys.path,
giống evaluate.py / train.py).

Việc file này làm (thay cho `load_trained_weights` đang raise NotImplementedError):
  1. build_mp_context()   : dựng lại ĐÚNG split + đồ thị message passing như
                            lúc train/evaluate (cùng seed, cùng train_ratio...).
  2. load_xai_model()     : nạp checkpoint vào ExplainableHGT với hyper-parameter
                            lấy trực tiếp từ TRAIN_CONFIG (không chép tay).
  3. verify_parity()      : chứng minh ExplainableHGT cho logits GIỐNG HỆT
                            HeteroGraphTransformer + attention softmax hợp lệ.
  4. predict_pair()       : điểm thật (thay cho "mock score") cho app.

Chạy kiểm tra:
    cd src
    python -m utils.xai_bridge --graph ../data/processed/real_hetero_data.pt \
        --checkpoint-dir ../checkpoints --split random --decoder concat_mlp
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
    build_message_passing_graph,
    build_split,
    make_supervised_edges,
)
from utils.xai import (
    ExplainableHGT,
    extract_layer_attention,
    load_real_checkpoint,
)

DTI = ("drug", "binds", "protein")
EdgeType = Tuple[str, str, str]


# ---------------------------------------------------------------------------
# 1. Split + message-passing graph (phải trùng evaluate.py)
# ---------------------------------------------------------------------------
def build_mp_context(
    data: HeteroData,
    split_mode: str = "random",
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, object]:
    """Dựng lại split và mp_edge_index_dict đúng như evaluate.evaluate_case."""
    (train_pos, train_neg, val_pos, val_neg,
     test_pos, test_neg) = build_split(
        data=data,
        split_mode=split_mode,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    return dict(
        train_pos=train_pos, train_neg=train_neg,
        val_pos=val_pos, val_neg=val_neg,
        test_pos=test_pos, test_neg=test_neg,
        mp_edge_index_dict=build_message_passing_graph(train_pos, data),
    )


def build_mp_data(data: HeteroData, mp_edge_index_dict: Dict[EdgeType, torch.Tensor]) -> HeteroData:
    """HeteroData chỉ chứa feature + cạnh message passing (train positives).
    Dùng làm đầu vào cho k_hop_subgraph / TokenExplainer."""
    mp = HeteroData()
    for nt in data.node_types:
        mp[nt].x = data[nt].x
    for et, ei in mp_edge_index_dict.items():
        mp[et].edge_index = ei
    return mp


# ---------------------------------------------------------------------------
# 2. Load checkpoint (thay load_trained_weights)
# ---------------------------------------------------------------------------
def checkpoint_path(checkpoint_dir: str, split_mode: str, decoder_type: str,
                    model_kind: str = "hgt") -> Path:
    """Cùng quy ước tên với evaluate.resolve_checkpoint_path."""
    p = Path(checkpoint_dir) / f"best_{model_kind}_{split_mode}_{decoder_type}.pt"
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


def load_xai_model(
    data: HeteroData,
    split_mode: str = "random",
    decoder_type: str = "concat_mlp",
    checkpoint_dir: str = "checkpoints",
    cfg: Optional[dict] = None,
) -> ExplainableHGT:
    """ExplainableHGT + strict=True, hyper-parameter từ TRAIN_CONFIG.

    LƯU Ý: `data` phải là HeteroData ĐẦY ĐỦ (cùng metadata với lúc train),
    vì tên tham số của HGTConv phụ thuộc vào data.metadata(). Đừng truyền
    đồ thị con chỉ có 2 edge type nếu checkpoint train trên đồ thị nhiều hơn.
    """
    cfg = cfg or TRAIN_CONFIG
    path = checkpoint_path(checkpoint_dir, split_mode, decoder_type)
    return load_real_checkpoint(
        data,
        str(path),
        hidden_channels=cfg["hidden_channels"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        decoder_type=decoder_type,
    )


# ---------------------------------------------------------------------------
# 3. Điểm thật cho một cặp (drug, protein) - thay mock score trong app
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
# 4. Parity check: ExplainableHGT  ==  HeteroGraphTransformer
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_parity(
    data: HeteroData,
    split_mode: str = "random",
    decoder_type: str = "concat_mlp",
    checkpoint_dir: str = "checkpoints",
    seed: int = 42,
    atol: float = 1e-5,
) -> Dict[str, object]:
    """So sánh trên toàn bộ test set:
       - logits của HeteroGraphTransformer (đường evaluate.py)
       - logits của ExplainableHGT (đường XAI / app)
       - ROC/PR-AUC của hai đường
       - attention mỗi layer: tổng theo (node đích, head) phải = 1
    """
    from models import HeteroGraphTransformer

    cfg = TRAIN_CONFIG
    ctx = build_mp_context(data, split_mode, seed)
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
    path = checkpoint_path(checkpoint_dir, split_mode, decoder_type)
    ref.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    ref.eval()

    xai = load_xai_model(data, split_mode, decoder_type, checkpoint_dir)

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

    # attention sanity: softmax theo node đích phải cộng = 1 (mỗi head)
    attn_ok = []
    for i, conv in enumerate(xai.convs):
        alpha, idx = conv.last_alpha, conv.last_alpha_index
        sums = torch.zeros(int(idx.max()) + 1, alpha.size(1)).index_add_(0, idx.cpu(), alpha.cpu())
        nz = sums[sums > 0]
        attn_ok.append(bool(torch.allclose(nz, torch.ones_like(nz), atol=1e-4)))
    res["attention_softmax_ok_per_layer"] = attn_ok

    dti_attn = extract_layer_attention(xai, mp, DTI, layer=-1)
    res["dti_attention_shape"] = tuple(dti_attn.shape)
    res["dti_attention_edges_match_train_pos"] = dti_attn.size(0) == ctx["train_pos"].size(1)
    return res


def main() -> None:
    from evaluate import load_graph

    ap = argparse.ArgumentParser(description="Parity check ExplainableHGT vs HeteroGraphTransformer")
    ap.add_argument("--graph", default="data/processed/real_hetero_data.pt")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--split", default="random", choices=["random", "cold_drug", "cold_protein"])
    ap.add_argument("--decoder", default="concat_mlp",
                    choices=["concat_mlp", "dot", "bilinear", "hadamard_mlp"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = load_graph(args.graph)
    res = verify_parity(data, args.split, args.decoder, args.checkpoint_dir, args.seed)
    print("=" * 60)
    for k, v in res.items():
        print(f"  {k:<40}: {v}")
    print("=" * 60)
    ok = res["logits_match"] and all(res["attention_softmax_ok_per_layer"])
    print("PARITY OK" if ok else "PARITY FAILED - kiểm tra hyper-parameter/tên tham số")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()