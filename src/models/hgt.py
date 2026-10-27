from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

from .decoder import PairwiseDecoder

EdgeType = Tuple[str, str, str]


class HeteroGraphTransformer(nn.Module):
    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.30,
        input_dropout: float = 0.0,
        graph_gate_init: float = 0.5,
        decoder_type: str = "concat_mlp",
    ):
        super().__init__()
        self.dropout = dropout
        self.input_dropout = input_dropout

        self.lin_dict = nn.ModuleDict()
        self.norm_dict = nn.ModuleDict()

        # Tự động khởi tạo Linear Projections cho TẤT CẢ các node types có trong metadata (drug, protein, disease, ...)
        for node_type in data.node_types:
            in_channels = data[node_type].x.size(-1)
            self.lin_dict[node_type] = Linear(
                in_channels,
                hidden_channels,
            )
            self.norm_dict[node_type] = nn.LayerNorm(hidden_channels)

        # Trích xuất metadata động từ HeteroData (node_types, edge_types)
        metadata = data.metadata()

        self.convs = nn.ModuleList(
            [
                HGTConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    metadata=metadata,
                    heads=num_heads,
                )
                for _ in range(num_layers)
            ]
        )
        # HGTConv output and residual can have different scales. Normalize the
        # residual stream at every layer to reduce seed-sensitive activation
        # growth during full-batch training.
        self.layer_norms = nn.ModuleList(
            [nn.ModuleDict({nt: nn.LayerNorm(hidden_channels) for nt in data.node_types})
             for _ in range(num_layers)]
        )
        # Preserve a direct path from pretrained node features to the decoder.
        # The per-channel gate lets training choose when graph context helps
        # and when it should rely on the original molecular/protein embedding.
        if not 0.0 < graph_gate_init < 1.0:
            raise ValueError("graph_gate_init must be between 0 and 1.")
        gate_logit = torch.logit(torch.tensor(float(graph_gate_init)))
        self.feature_gates = nn.ParameterDict({
            nt: nn.Parameter(torch.full((hidden_channels,), gate_logit.item()))
            for nt in data.node_types
        })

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
        # Project tất cả các node features về hidden_channels
        input_dict = {
            node_type: F.dropout(
                F.gelu(
                    self.norm_dict[node_type](
                        self.lin_dict[node_type](x)
                    )
                ),
                p=self.input_dropout,
                training=self.training,
            )
            for node_type, x in x_dict.items()
            if node_type in self.lin_dict
        }
        x_dict = input_dict

        # Message Passing qua các lớp HGT
        for conv, layer_norm in zip(self.convs, self.layer_norms):
            residual = x_dict
            conv_out = conv(x_dict, edge_index_dict)

            x_dict = {
                node_type: F.dropout(
                    F.elu(layer_norm[node_type](conv_out[node_type] + residual[node_type])),
                    p=self.dropout,
                    training=self.training,
                )
                for node_type in conv_out
            }

        return {
            nt: torch.sigmoid(self.feature_gates[nt]) * x_dict[nt]
            + (1.0 - torch.sigmoid(self.feature_gates[nt])) * input_dict[nt]
            for nt in x_dict
        }

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z_dict = self.encode(x_dict, edge_index_dict)

        # Dự đoán tương tác DTI giữa drug và protein
        return self.predictor(
            z_dict["drug"],
            z_dict["protein"],
            edge_label_index,
        )
