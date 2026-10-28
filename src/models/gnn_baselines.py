"""
Graph baselines for DTI link prediction, sharing the SAME interface and the
SAME PairwiseDecoder as HeteroGraphTransformer:

    model(x_dict, edge_index_dict, edge_label_index) -> logits

    RGCNBaseline : relation-specific SAGE convs (HeteroConv, mean aggregation)
    HANBaseline  : hierarchical attention over relations (PyG HANConv)
    GCNBaseline  : type-agnostic GCN on the homogeneous view of the graph.
                   Used for the ablation "replace HGT by GCN": same input
                   projection, same message-passing graph, same decoder -
                   only the relation/type-aware attention is removed.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GCNConv, HANConv, HeteroConv, SAGEConv

from .decoder import PairwiseDecoder

EdgeType = Tuple[str, str, str]


class _Projection(nn.Module):
    """Per-node-type Linear -> LayerNorm -> GELU -> Dropout (same as HGT)."""

    def __init__(self, data: HeteroData, hidden_channels: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.lin = nn.ModuleDict(
            {nt: nn.Linear(data[nt].x.size(-1), hidden_channels) for nt in data.node_types}
        )
        self.norm = nn.ModuleDict(
            {nt: nn.LayerNorm(hidden_channels) for nt in data.node_types}
        )

    def forward(self, x_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            nt: F.dropout(
                F.gelu(self.norm[nt](self.lin[nt](x))),
                p=self.dropout,
                training=self.training,
            )
            for nt, x in x_dict.items()
            if nt in self.lin
        }


class RGCNBaseline(nn.Module):
    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        num_layers: int = 2,
        dropout: float = 0.30,
        decoder_type: str = "concat_mlp",
    ):
        super().__init__()
        self.dropout = dropout
        self.proj = _Projection(data, hidden_channels, dropout)
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HeteroConv(
                    {
                        et: SAGEConv((hidden_channels, hidden_channels), hidden_channels)
                        for et in data.edge_types
                    },
                    aggr="mean",
                )
            )
        self.predictor = PairwiseDecoder(hidden_channels, decoder_type, dropout)

    def encode(self, x_dict, edge_index_dict):
        h = self.proj(x_dict)
        for conv in self.convs:
            out = conv(h, edge_index_dict)
            # node types without incoming relation keep their previous state
            h = {
                nt: F.dropout(
                    F.elu(out[nt] + h[nt]) if nt in out else h[nt],
                    p=self.dropout,
                    training=self.training,
                )
                for nt in h
            }
        return h

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z = self.encode(x_dict, edge_index_dict)
        return self.predictor(z["drug"], z["protein"], edge_label_index)


class HANBaseline(nn.Module):
    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.30,
        decoder_type: str = "concat_mlp",
    ):
        super().__init__()
        self.dropout = dropout
        self.proj = _Projection(data, hidden_channels, dropout)
        metadata = data.metadata()
        self.convs = nn.ModuleList(
            [
                HANConv(
                    hidden_channels,
                    hidden_channels,
                    metadata=metadata,
                    heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.predictor = PairwiseDecoder(hidden_channels, decoder_type, dropout)

    def encode(self, x_dict, edge_index_dict):
        h = self.proj(x_dict)
        for conv in self.convs:
            out = conv(h, edge_index_dict)
            h = {
                nt: F.dropout(
                    F.elu(out[nt] + h[nt]) if out.get(nt) is not None else h[nt],
                    p=self.dropout,
                    training=self.training,
                )
                for nt in h
            }
        return h

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z = self.encode(x_dict, edge_index_dict)
        return self.predictor(z["drug"], z["protein"], edge_label_index)


class GCNBaseline(nn.Module):
    """Homogeneous GCN over the union of all node types / relations."""

    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        num_layers: int = 2,
        dropout: float = 0.30,
        decoder_type: str = "concat_mlp",
    ):
        super().__init__()
        self.dropout = dropout
        self.node_types = list(data.node_types)
        self.proj = _Projection(data, hidden_channels, dropout)
        self.convs = nn.ModuleList(
            [GCNConv(hidden_channels, hidden_channels) for _ in range(num_layers)]
        )
        self.predictor = PairwiseDecoder(hidden_channels, decoder_type, dropout)

    def _to_homogeneous(self, h: Dict[str, torch.Tensor], edge_index_dict):
        offsets, off = {}, 0
        for nt in self.node_types:
            offsets[nt] = off
            off += h[nt].size(0)
        eis = []
        for (s, _, d), ei in edge_index_dict.items():
            eis.append(
                torch.stack([ei[0] + offsets[s], ei[1] + offsets[d]], dim=0)
            )
        edge_index = torch.cat(eis, dim=1) if eis else torch.empty(
            2, 0, dtype=torch.long, device=next(iter(h.values())).device
        )
        x = torch.cat([h[nt] for nt in self.node_types], dim=0)
        return x, edge_index, offsets

    def encode(self, x_dict, edge_index_dict):
        h = self.proj(x_dict)
        x, edge_index, offsets = self._to_homogeneous(h, edge_index_dict)
        for conv in self.convs:
            x = F.dropout(
                F.elu(conv(x, edge_index) + x),
                p=self.dropout,
                training=self.training,
            )
        return {
            nt: x[offsets[nt]: offsets[nt] + h[nt].size(0)] for nt in self.node_types
        }

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z = self.encode(x_dict, edge_index_dict)
        return self.predictor(z["drug"], z["protein"], edge_label_index)
