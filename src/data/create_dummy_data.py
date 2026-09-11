"""
Module to generate synthetic Heterogeneous Knowledge Graph data.
Follows the agreed data contract for downstream HGT model development.
"""

from dataclasses import dataclass
from pathlib import Path
import torch
from torch_geometric.data import HeteroData


@dataclass(frozen=True)
class DummyGraphConfig:
    """Configuration defining schema dimensions, node counts, and edge densities."""
    num_drugs: int = 100
    num_proteins: int = 50
    num_diseases: int = 20

    # Feature dimensions aligned with foundation models
    dim_drug: int = 768       # ChemBERTa embedding dimension
    dim_protein: int = 480    # ESM-2 (35M) embedding dimension
    dim_disease: int = 128    # Dense embedding dimension

    # Edge connection densities
    num_bind_edges: int = 300
    num_assoc_edges: int = 150
    num_treat_edges: int = 100

    # Reproducibility
    seed: int = 42

    output_path: Path = Path("data/dummy/dummy_hetero_data.pt")


class DummyHeteroDataGenerator:
    """Encapsulates the generation of heterogeneous graph tensors."""

    def __init__(self, config: DummyGraphConfig = DummyGraphConfig()) -> None:
        self.config = config
        # Fix seed for determinism across different team environments
        torch.manual_seed(self.config.seed)

    def _init_node_features(self, graph: HeteroData) -> None:
        """Initializes continuous feature representations for all node types."""
        graph["drug"].x = torch.randn(
            (self.config.num_drugs, self.config.dim_drug),
            dtype=torch.float32,
        )
        graph["protein"].x = torch.randn(
            (self.config.num_proteins, self.config.dim_protein),
            dtype=torch.float32,
        )
        graph["disease"].x = torch.randn(
            (self.config.num_diseases, self.config.dim_disease),
            dtype=torch.float32,
        )

    def _init_drug_protein_edges(self, graph: HeteroData) -> None:
        """
        Creates bidirectional Drug-Protein binding relations.
        Uses torch.unique to eliminate duplicate multi-edges safely in bipartite graphs.
        """
        src = torch.randint(0, self.config.num_drugs, (self.config.num_bind_edges,))
        dst = torch.randint(0, self.config.num_proteins, (self.config.num_bind_edges,))
        raw_edges = torch.stack([src, dst], dim=0)

        # Remove duplicate pairs across columns
        edge_index = torch.unique(raw_edges, dim=1)

        # Forward relation (target of link prediction)
        graph["drug", "binds", "protein"].edge_index = edge_index
        graph["drug", "binds", "protein"].edge_label = torch.randint(
            0, 2, (edge_index.size(1),), dtype=torch.float32
        )

        # Reverse relation for backward message flow in HGT
        graph["protein", "rev_binds", "drug"].edge_index = torch.stack(
            [edge_index[1], edge_index[0]], dim=0
        )

    def _init_protein_disease_edges(self, graph: HeteroData) -> None:
        """Creates bidirectional Protein-Disease association relations."""
        src = torch.randint(0, self.config.num_proteins, (self.config.num_assoc_edges,))
        dst = torch.randint(0, self.config.num_diseases, (self.config.num_assoc_edges,))
        raw_edges = torch.stack([src, dst], dim=0)

        edge_index = torch.unique(raw_edges, dim=1)

        graph["protein", "associates", "disease"].edge_index = edge_index
        graph["disease", "rev_associates", "protein"].edge_index = torch.stack(
            [edge_index[1], edge_index[0]], dim=0
        )

    def _init_drug_disease_edges(self, graph: HeteroData) -> None:
        """
        Creates bidirectional Drug-Disease treatment relations.
        Explicit reverse edges prevent message-passing isolation in HGT.
        """
        src = torch.randint(0, self.config.num_drugs, (self.config.num_treat_edges,))
        dst = torch.randint(0, self.config.num_diseases, (self.config.num_treat_edges,))
        raw_edges = torch.stack([src, dst], dim=0)

        edge_index = torch.unique(raw_edges, dim=1)

        graph["drug", "treats", "disease"].edge_index = edge_index
        graph["disease", "rev_treats", "drug"].edge_index = torch.stack(
            [edge_index[1], edge_index[0]], dim=0
        )

    def generate(self) -> HeteroData:
        """Builds and returns the populated HeteroData instance."""
        graph = HeteroData()
        self._init_node_features(graph)
        self._init_drug_protein_edges(graph)
        self._init_protein_disease_edges(graph)
        self._init_drug_disease_edges(graph)
        return graph

    def save(self, graph: HeteroData) -> None:
        """Persists the graph to disk, ensuring directory existence."""
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(graph, self.config.output_path)


def main() -> None:
    generator = DummyHeteroDataGenerator()
    dummy_graph = generator.generate()
    generator.save(dummy_graph)
    print(f"Successfully generated and saved dummy graph to: {generator.config.output_path}")
    print(dummy_graph)


if __name__ == "__main__":
    main()