import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .decoder import PairwiseDecoder


class PairMLPBaseline(nn.Module):
    """No-graph baseline"""

    def __init__(
        self,
        data: HeteroData,
        hidden_channels: int = 128,
        dropout: float = 0.30,
        decoder_type="concat_mlp",
    ):
        super().__init__()

        self.drug_proj = nn.Sequential(
            nn.Linear(
                data["drug"].x.size(-1),
                hidden_channels,
            ),
            nn.GELU(),
            nn.LayerNorm(hidden_channels),
        )

        self.protein_proj = nn.Sequential(
            nn.Linear(
                data["protein"].x.size(-1),
                hidden_channels,
            ),
            nn.GELU(),
            nn.LayerNorm(hidden_channels),
        )

        self.predictor = PairwiseDecoder(
            hidden_channels=hidden_channels,
            decoder_type=decoder_type,
            dropout=dropout,
        )

    def forward(
        self,
        x_dict,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        drug = self.drug_proj(x_dict["drug"])
        protein = self.protein_proj(x_dict["protein"])

        return self.predictor(
            drug,
            protein,
            edge_label_index,
        )
