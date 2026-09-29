"""
Baseline models for DTI link prediction: MLP, RGCN, HAN.
Used to establish reference numbers before HGT is available.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import HeteroData
from torch_geometric.nn import MeanAggregation

from .decoder import PairwiseDecoder


class PairMLPBaseline(nn.Module):
    """Feature-only baseline: chỉ dùng ChemBERTa + ESM-2."""

    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        dropout: float = 0.30,
        decoder_type: str = "concat_mlp",
    ):
        super().__init__()

        self.drug_proj = nn.Sequential(
            nn.Linear(data["drug"].x.size(-1), hidden_channels),
            nn.GELU(),
            nn.LayerNorm(hidden_channels),
        )

        self.protein_proj = nn.Sequential(
            nn.Linear(data["protein"].x.size(-1), hidden_channels),
            nn.GELU(),
            nn.LayerNorm(hidden_channels),
        )

    def encode(self, x_dict, edge_index_dict):
        h = {nt: F.relu(self.lin_dict[nt](x_dict[nt])) for nt in self.node_types}
        for conv in self.convs:
            h_new = conv(h, edge_index_dict)
            h = {nt: F.dropout(h_new[nt], self.dropout, self.training) for nt in h}
        return h

    def forward(
        self,
        x_dict: dict,
        edge_label_index: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        drug = self.drug_proj(x_dict["drug"])
        protein = self.protein_proj(x_dict["protein"])

        return self.predictor(
            drug,
            protein,
            edge_label_index,
        )


class RelationalMLPBaseline(nn.Module):
    """
    Simple relational baseline.

    All relations supplied in edge_index_dict are reduced with one-hop
    mean aggregation. The resulting neighborhood representation is
    concatenated with the projected node feature and passed through a
    small node-type-specific combiner before the DTI pair decoder.
    """

    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        dropout: float = 0.30,
        decoder_type: str = "concat_mlp",
    ):
        super().__init__()

        self.proj_dict = nn.ModuleDict({
            node_type: nn.Sequential(
                nn.Linear(data[node_type].x.size(-1), hidden_channels),
                nn.GELU(),
                nn.LayerNorm(hidden_channels),
            )
            for node_type in data.node_types
        })

        self.combine_dict = nn.ModuleDict({
            node_type: nn.Linear(hidden_channels * 2, hidden_channels)
            for node_type in data.node_types
        })

        self.aggr = MeanAggregation()

        self.predictor = PairwiseDecoder(
            hidden_channels=hidden_channels,
            decoder_type=decoder_type,
            dropout=dropout,
        )

    def forward(
        self,
        x_dict: dict,
        edge_index_dict: dict,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        # Project every node type to the same hidden dimension.
        h_dict = {
            node_type: self.proj_dict[node_type](x)
            for node_type, x in x_dict.items()
            if node_type in self.proj_dict
        }

        # Accumulate one-hop incoming-neighbor features from every relation.
        # For edge_index = [src, dst], source features are aggregated into dst.
        aux_sum = {
            node_type: torch.zeros_like(h)
            for node_type, h in h_dict.items()
        }
        aux_count = {
            node_type: 0
            for node_type in h_dict
        }

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type

            if src_type not in h_dict or dst_type not in h_dict:
                continue

            src_nodes, dst_nodes = edge_index
            messages = h_dict[src_type][src_nodes]
            aggregated = self.aggr(
                messages,
                dst_nodes,
                dim_size=h_dict[dst_type].size(0),
            )

            aux_sum[dst_type] = aux_sum[dst_type] + aggregated
            aux_count[dst_type] += 1

        out_dict = {}
        for node_type, base_h in h_dict.items():
            if aux_count[node_type] > 0:
                aux_h = aux_sum[node_type] / float(aux_count[node_type])
                combined = torch.cat([base_h, aux_h], dim=-1)
                out_dict[node_type] = F.gelu(
                    self.combine_dict[node_type](combined)
                )
            else:
                out_dict[node_type] = base_h

        return self.predictor(
            out_dict["drug"],
            out_dict["protein"],
            edge_label_index,
        )
