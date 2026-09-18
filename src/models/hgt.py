from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

from .decoder import PairwiseDecoder


EdgeType = Tuple[str, str, str]


class HeteroGraphTransformer(nn.Module):
    """HGT encoder + shared pairwise edge decoder."""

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

        self.lin_dict = nn.ModuleDict()
        self.norm_dict = nn.ModuleDict()

        for node_type in data.node_types:
            in_channels = data[node_type].x.size(-1)
            self.lin_dict[node_type] = Linear(
                in_channels,
                hidden_channels,
            )
            self.norm_dict[node_type] = nn.LayerNorm(hidden_channels)

        self.convs = nn.ModuleList(
            [
                HGTConv(
                    hidden_channels,
                    hidden_channels,
                    data.metadata(),
                    heads=num_heads,
                )
                for _ in range(num_layers)
            ]
        )

        self.predictor = PairwiseDecoder(
            hidden_channels=hidden_channels,
            decoder_type=decoder_type,
            dropout=dropout,
        )

    def encode(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        x_dict = {
            node_type: F.dropout(
                F.gelu(
                    self.norm_dict[node_type](
                        self.lin_dict[node_type](x)
                    )
                ),
                p=self.dropout,
                training=self.training,
            )
            for node_type, x in x_dict.items()
        }

        for conv in self.convs:
            residual = x_dict
            conv_out = conv(x_dict, edge_index_dict)

            x_dict = {
                node_type: F.dropout(
                    F.elu(conv_out[node_type] + residual[node_type]),
                    p=self.dropout,
                    training=self.training,
                )
                for node_type in x_dict
            }

        return x_dict

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z_dict = self.encode(x_dict, edge_index_dict)

        return self.predictor(
            z_dict["drug"],
            z_dict["protein"],
            edge_label_index,
        )
