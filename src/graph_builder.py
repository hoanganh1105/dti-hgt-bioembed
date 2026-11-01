import torch
from torch_geometric.data import HeteroData
from typing import Dict, Tuple

EdgeType = Tuple[str, str, str]


def build_message_passing_graph(
    data: HeteroData,
    train_pos_dti: torch.Tensor,
    graph_version: str = "v1",
) -> Dict[EdgeType, torch.Tensor]:
    """
    Build the leakage-safe message-passing graph used during train/validation/test.

    Target DTI relation:
      - only TRAIN positive DTI edges are exposed
      - validation/test DTI edges are never added

    V2 additionally exposes all auxiliary graph relations already stored in the
    persisted graph (DDI, PPI, GDA and their reverse relation where available).
    These relations provide structural context for inductive node representation.
    """
    if graph_version not in {"v1", "v2", "v3"}:
        raise ValueError(
            f"Unknown graph_version={graph_version!r}; expected 'v1', 'v2' or 'v3'."
        )

    if train_pos_dti.dim() != 2 or train_pos_dti.size(0) != 2:
        raise ValueError("train_pos_dti must have shape [2, num_edges].")

    mp_graph: Dict[EdgeType, torch.Tensor] = {
        ("drug", "binds", "protein"): train_pos_dti,
        ("protein", "rev_binds", "drug"): torch.stack(
            [train_pos_dti[1], train_pos_dti[0]],
            dim=0,
        ),
    }

    # v3 = v2-style message passing on the rebuilt bioembed graph (all aux relations).
    if graph_version in {"v2", "v3"}:
        aux_relations = (
            ("drug", "interacts", "drug"),
            ("protein", "interacts", "protein"),
            ("protein", "associates", "disease"),
            ("disease", "rev_associates", "protein"),
        )

        for rel in aux_relations:
            if rel in data.edge_types and "edge_index" in data[rel]:
                mp_graph[rel] = data[rel].edge_index

    return mp_graph


def mask_supervised_dti_edges(
    mp_graph: Dict[EdgeType, torch.Tensor],
    supervised_pos_dti: torch.Tensor,
    num_proteins: int,
) -> Dict[EdgeType, torch.Tensor]:
    """Hide positive label pairs and their reverse edges for one train step."""
    forward = ("drug", "binds", "protein")
    reverse = ("protein", "rev_binds", "drug")
    if supervised_pos_dti.dim() != 2 or supervised_pos_dti.size(0) != 2:
        raise ValueError("supervised_pos_dti must have shape [2, num_edges].")
    if num_proteins <= 0:
        raise ValueError("num_proteins must be positive.")

    masked = dict(mp_graph)
    for edge_type, reverse_direction in ((forward, False), (reverse, True)):
        edge_index = mp_graph.get(edge_type)
        if edge_index is None or edge_index.numel() == 0:
            continue
        drug_idx, protein_idx = (edge_index[1], edge_index[0]) if reverse_direction else edge_index
        edge_keys = drug_idx.long() * num_proteins + protein_idx.long()
        target_keys = (
            supervised_pos_dti[0].long() * num_proteins
            + supervised_pos_dti[1].long()
        ).to(edge_keys.device)
        masked[edge_type] = edge_index[:, ~torch.isin(edge_keys, target_keys)]
    return masked
