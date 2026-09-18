"""
Baseline models for DTI link prediction: MLP, RGCN, HAN.
Used to establish reference numbers before HGT is available.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, HANConv, Linear


# ===========================================================================
# MLP baseline
# ===========================================================================
class MLPBaseline(nn.Module):
    """Concatenate drug + protein features, pass through MLP. No graph structure."""

    def __init__(self, dim_drug: int, dim_protein: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_drug + dim_protein, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        src, dst = edge_label_index
        hd = x_dict["drug"][src]
        hp = x_dict["protein"][dst]
        z = torch.cat([hd, hp], dim=-1)
        return self.net(z).squeeze(-1)


# ===========================================================================
# RGCN baseline
# ===========================================================================
class RGCNBaseline(nn.Module):
    """Relational GCN encoder + MLP decoder for edge prediction."""

    def __init__(self, metadata, in_dims: dict, hidden: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.node_types = list(metadata[0])
        self.edge_types = list(metadata[1])
        self.dropout = dropout

        self.lin_dict = nn.ModuleDict({
            nt: Linear(in_dims[nt], hidden) for nt in self.node_types
        })

        num_rels = len(self.edge_types)
        self.convs = nn.ModuleList([
            RGCNConv(hidden, hidden, num_rels) for _ in range(num_layers)
        ])

        self.decoder = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self._offset_cache: dict | None = None

    def _flatten_graph(self, x_dict, edge_index_dict):
        offsets = {}
        off = 0
        for nt in self.node_types:
            offsets[nt] = off
            off += x_dict[nt].size(0)
        self._offset_cache = offsets

        h = {nt: F.relu(self.lin_dict[nt](x_dict[nt])) for nt in self.node_types}
        h_cat = torch.cat([h[nt] for nt in self.node_types], dim=0)

        ei_list, et_list = [], []
        for i, et in enumerate(self.edge_types):
            src_t, _, dst_t = et
            ei = edge_index_dict[et]
            offset_tensor = torch.tensor(
                [[offsets[src_t]], [offsets[dst_t]]], device=ei.device,
            )
            ei_list.append(ei + offset_tensor)
            et_list.append(torch.full((ei.size(1),), i, dtype=torch.long, device=ei.device))

        return h_cat, torch.cat(ei_list, dim=1), torch.cat(et_list)

    def encode(self, x_dict, edge_index_dict):
        h_cat, edge_index, edge_type = self._flatten_graph(x_dict, edge_index_dict)

        for conv in self.convs:
            h_cat = F.relu(conv(h_cat, edge_index, edge_type))
            h_cat = F.dropout(h_cat, self.dropout, self.training)

        h_out = {}
        for nt in self.node_types:
            s = self._offset_cache[nt]
            e = s + x_dict[nt].size(0)
            h_out[nt] = h_cat[s:e]
        return h_out

    def decode(self, h_out, edge_label_index):
        src, dst = edge_label_index
        hs = h_out["drug"][src]
        ht = h_out["protein"][dst]
        z = torch.cat([hs, ht, hs * ht], dim=-1)
        return self.decoder(z).squeeze(-1)

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        h = self.encode(x_dict, edge_index_dict)
        return self.decode(h, edge_label_index)


# ===========================================================================
# HAN baseline
# ===========================================================================
class HANBaseline(nn.Module):
    """Heterogeneous Attention Network encoder + MLP decoder."""

    def __init__(self, metadata, in_dims: dict, hidden: int = 128,
                 heads: int = 4, num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.node_types = list(metadata[0])
        self.dropout = dropout

        self.lin_dict = nn.ModuleDict({
            nt: Linear(in_dims[nt], hidden) for nt in self.node_types
        })

        self.convs = nn.ModuleList([
            HANConv(hidden, hidden, metadata=metadata, heads=heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.decoder = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def encode(self, x_dict, edge_index_dict):
        h = {nt: F.relu(self.lin_dict[nt](x_dict[nt])) for nt in self.node_types}
        for conv in self.convs:
            h_new = conv(h, edge_index_dict)
            h = {nt: F.dropout(h_new[nt], self.dropout, self.training) for nt in h}
        return h

    def decode(self, h, edge_label_index):
        src, dst = edge_label_index
        hs = h["drug"][src]
        ht = h["protein"][dst]
        z = torch.cat([hs, ht, hs * ht], dim=-1)
        return self.decoder(z).squeeze(-1)

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        h = self.encode(x_dict, edge_index_dict)
        return self.decode(h, edge_label_index)
