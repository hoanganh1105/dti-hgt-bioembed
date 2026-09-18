import torch
import torch.nn as nn


class ConcatMLPDecoder(nn.Module):
    """
        [src, dst, src * dst, |src - dst|]
    """

    def __init__(
        self,
        hidden_channels: int,
        dropout: float = 0.30,
    ):
        super().__init__()

        pair_dim = hidden_channels * 4
        mid = hidden_channels * 2

        self.mlp = nn.Sequential(
            nn.Linear(pair_dim, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Dropout(dropout),

            nn.Linear(mid, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self,
        src_x: torch.Tensor,
        dst_x: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:

        src_nodes, dst_nodes = edge_label_index

        src = src_x[src_nodes]
        dst = dst_x[dst_nodes]

        pair_x = torch.cat(
            [
                src,
                dst,
                src * dst,
                torch.abs(src - dst),
            ],
            dim=-1,
        )

        return self.mlp(pair_x).squeeze(-1)


class DotProductDecoder(nn.Module):
    """
        score = src^T dst
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        src_x: torch.Tensor,
        dst_x: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:

        src_nodes, dst_nodes = edge_label_index

        src = src_x[src_nodes]
        dst = dst_x[dst_nodes]

        return (src * dst).sum(dim=-1)


class BilinearDecoder(nn.Module):
    """
        score = src^T W dst + b

    """

    def __init__(
        self,
        hidden_channels: int,
    ):
        super().__init__()

        self.bilinear = nn.Bilinear(
            hidden_channels,
            hidden_channels,
            1,
        )

    def forward(
        self,
        src_x: torch.Tensor,
        dst_x: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:

        src_nodes, dst_nodes = edge_label_index

        src = src_x[src_nodes]
        dst = dst_x[dst_nodes]

        return self.bilinear(src, dst).squeeze(-1)


class HadamardMLPDecoder(nn.Module):
    """
        pair = src * dst
    """

    def __init__(
        self,
        hidden_channels: int,
        dropout: float = 0.30,
    ):
        super().__init__()

        mid = hidden_channels * 2

        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Dropout(dropout),

            nn.Linear(mid, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self,
        src_x: torch.Tensor,
        dst_x: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:

        src_nodes, dst_nodes = edge_label_index

        src = src_x[src_nodes]
        dst = dst_x[dst_nodes]

        pair_x = src * dst

        return self.mlp(pair_x).squeeze(-1)


class PairwiseDecoder(nn.Module):
    """
    Unified interface for pairwise DTI decoders.
    """

    SUPPORTED = {
        "concat_mlp",
        "dot",
        "bilinear",
        "hadamard_mlp",
    }

    def __init__(
        self,
        hidden_channels: int,
        decoder_type: str = "concat_mlp",
        dropout: float = 0.30,
    ):
        super().__init__()

        if decoder_type not in self.SUPPORTED:
            raise ValueError(
                f"Unknown decoder_type='{decoder_type}'. "
                f"Supported: {sorted(self.SUPPORTED)}"
            )

        self.decoder_type = decoder_type

        if decoder_type == "concat_mlp":
            self.decoder = ConcatMLPDecoder(
                hidden_channels=hidden_channels,
                dropout=dropout,
            )

        elif decoder_type == "dot":
            self.decoder = DotProductDecoder()

        elif decoder_type == "bilinear":
            self.decoder = BilinearDecoder(
                hidden_channels=hidden_channels,
            )

        elif decoder_type == "hadamard_mlp":
            self.decoder = HadamardMLPDecoder(
                hidden_channels=hidden_channels,
                dropout=dropout,
            )

    def forward(
        self,
        src_x: torch.Tensor,
        dst_x: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:

        return self.decoder(
            src_x,
            dst_x,
            edge_label_index,
        )
