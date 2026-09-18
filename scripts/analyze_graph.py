"""
Graph Integrity & Exploratory Data Analysis (EDA) Script for Heterogeneous Graphs.

This script audits a PyTorch Geometric HeteroData object and its corresponding
entity mappings to verify:
1. Feature integrity (NaN/Inf checks, dimensional consistency).
2. Topological validity (out-of-bounds indices, duplicate edges, self-loops).
3. Degree distribution & isolation statistics.
4. Label balance for link prediction tasks.
5. Bidirectional consistency across schema mappings.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch_geometric.data import HeteroData

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("HeteroGraphAuditor")


class HeteroGraphAuditor:
    """Performs rigorous integrity checks and topological profiling on HeteroData."""

    def __init__(self, data_path: Path, mapping_path: Optional[Path] = None) -> None:
        self.data_path = data_path
        self.mapping_path = mapping_path
        self.graph: HeteroData = self._load_graph()
        self.mappings: Optional[Dict[str, Any]] = self._load_mappings()

    def _load_graph(self) -> HeteroData:
        """Loads HeteroData from a serialized PyTorch checkpoint."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Graph checkpoint not found at: {self.data_path}")
        logger.info("Loading HeteroData from: %s", self.data_path)
        data = torch.load(self.data_path, map_location="cpu", weights_only=False)
        if not isinstance(data, HeteroData):
            raise TypeError(f"Expected torch_geometric.data.HeteroData, got {type(data)}")
        return data

    def _load_mappings(self) -> Optional[Dict[str, Any]]:
        """Loads entity mappings dictionary if the path is provided."""
        if self.mapping_path is None or not self.mapping_path.exists():
            logger.warning("Entity mapping file not provided or not found. Skipping cross-referencing.")
            return None
        logger.info("Loading entity mappings from: %s", self.mapping_path)
        with open(self.mapping_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def audit_nodes_and_features(self) -> List[Dict[str, Any]]:
        """
        Profiles node statistics, checks feature presence, identifies NaN/Inf values,
        and computes isolated node rates across all relation types.
        """
        node_summary = []

        # Precompute connected nodes per node type across all edge types
        active_nodes: Dict[str, set] = {ntype: set() for ntype in self.graph.node_types}
        for edge_type in self.graph.edge_types:
            src_type, _, dst_type = edge_type
            edge_index = self.graph[edge_type].edge_index
            if edge_index.numel() > 0:
                active_nodes[src_type].update(edge_index[0].tolist())
                active_nodes[dst_type].update(edge_index[1].tolist())

        for ntype in self.graph.node_types:
            num_nodes = self.graph[ntype].num_nodes
            feat = getattr(self.graph[ntype], "x", None)

            dim = feat.shape[1] if feat is not None and feat.ndim == 2 else 0
            has_nan = bool(torch.isnan(feat).any().item()) if feat is not None else False
            has_inf = bool(torch.isinf(feat).any().item()) if feat is not None else False

            isolated_count = num_nodes - len(active_nodes[ntype])
            iso_pct = (isolated_count / max(num_nodes, 1)) * 100.0

            # Mapping consistency check
            map_status = "N/A"
            if self.mappings and ntype in self.mappings:
                map_len = len(self.mappings[ntype])
                map_status = "OK" if map_len == num_nodes else f"MISMATCH ({map_len} vs {num_nodes})"

            node_summary.append({
                "type": ntype,
                "count": num_nodes,
                "dim": dim,
                "has_feat": feat is not None,
                "nan": has_nan,
                "inf": has_inf,
                "isolated": f"{isolated_count} ({iso_pct:.2f}%)",
                "mapping": map_status,
            })

        return node_summary

    def audit_edges_and_topology(self) -> List[Dict[str, Any]]:
        """
        Profiles edge types, detects out-of-bounds indices, checks for duplicate
        edges, inspects self-loops, and calculates in/out-degree profiles.
        """
        edge_summary = []

        for edge_type in self.graph.edge_types:
            src_type, rel_name, dst_type = edge_type
            edge_store = self.graph[edge_type]
            edge_index = edge_store.edge_index

            num_edges = edge_store.num_edges
            src_nodes = self.graph[src_type].num_nodes
            dst_nodes = self.graph[dst_type].num_nodes

            # 1. Out-of-bounds verification
            oob_src = False
            oob_dst = False
            if edge_index.numel() > 0:
                oob_src = bool((edge_index[0] < 0).any().item() or (edge_index[0] >= src_nodes).any().item())
                oob_dst = bool((edge_index[1] < 0).any().item() or (edge_index[1] >= dst_nodes).any().item())
            has_oob = oob_src or oob_dst

            # 2. Duplicate edge check
            is_dup = False
            if edge_index.numel() > 0:
                unique_edges = torch.unique(edge_index, dim=1)
                is_dup = unique_edges.size(1) < num_edges

            # 3. Self-loops (only applicable for homogeneous edge types)
            self_loops = 0
            if src_type == dst_type and edge_index.numel() > 0:
                self_loops = int((edge_index[0] == edge_index[1]).sum().item())

            # 4. Degree calculations
            out_deg_min, out_deg_max, out_deg_mean = 0.0, 0.0, 0.0
            in_deg_min, in_deg_max, in_deg_mean = 0.0, 0.0, 0.0
            if edge_index.numel() > 0:
                out_degrees = torch.bincount(edge_index[0], minlength=src_nodes).float()
                in_degrees = torch.bincount(edge_index[1], minlength=dst_nodes).float()

                out_deg_min, out_deg_max = float(out_degrees.min().item()), float(out_degrees.max().item())
                out_deg_mean = float(out_degrees.mean().item())

                in_deg_min, in_deg_max = float(in_degrees.min().item()), float(in_degrees.max().item())
                in_deg_mean = float(in_degrees.mean().item())

            # 5. Label audit (e.g., edge_label or y)
            label_stats = "None"
            label_tensor = getattr(edge_store, "edge_label", None)
            if label_tensor is None:
                label_tensor = getattr(edge_store, "y", None)

            if label_tensor is not None:
                pos = int((label_tensor == 1).sum().item())
                neg = int((label_tensor == 0).sum().item())
                total = label_tensor.numel()
                pos_pct = (pos / total * 100.0) if total > 0 else 0.0
                label_stats = f"Pos:{pos} | Neg:{neg} ({pos_pct:.1f}% Pos)"

            edge_summary.append({
                "edge_type": f"({src_type}, {rel_name}, {dst_type})",
                "count": num_edges,
                "oob": has_oob,
                "has_dup": is_dup,
                "self_loops": self_loops if src_type == dst_type else "N/A",
                "out_deg": f"{out_deg_min:.0f}/{out_deg_mean:.2f}/{out_deg_max:.0f}",
                "in_deg": f"{in_deg_min:.0f}/{in_deg_mean:.2f}/{in_deg_max:.0f}",
                "labels": label_stats,
            })

        return edge_summary

    def display_report(self) -> None:
        """Renders formatted tables to the terminal reporting all audit findings."""
        node_stats = self.audit_nodes_and_features()
        edge_stats = self.audit_edges_and_topology()

        print("\n" + "=" * 90)
        print("  HETEROGENEOUS GRAPH INTEGRITY & TOPOLOGY AUDIT REPORT")
        print("=" * 90)

        # 1. Node Breakdown
        print("\n[+] NODE TYPE & EMBEDDING METRICS:")
        n_header = f"{'Node Type':<15} | {'Count':<8} | {'Dim':<6} | {'NaN/Inf':<10} | {'Isolated Nodes':<18} | {'Mapping Check':<15}"
        print("-" * len(n_header))
        print(n_header)
        print("-" * len(n_header))
        for n in node_stats:
            nan_inf_str = "YES (!)" if (n["nan"] or n["inf"]) else "Clean"
            print(
                f"{n['type']:<15} | {n['count']:<8} | {n['dim']:<6} | {nan_inf_str:<10} | "
                f"{n['isolated']:<18} | {n['mapping']:<15}"
            )
        print("-" * len(n_header))

        # 2. Edge Breakdown
        print("\n[+] EDGE TYPE & TOPOLOGICAL METRICS:")
        e_header = f"{'Canonical Edge Type':<38} | {'Count':<9} | {'OOB':<6} | {'Dup':<6} | {'Out-Deg (m/avg/M)':<17} | {'In-Deg (m/avg/M)':<17}"
        print("-" * len(e_header))
        print(e_header)
        print("-" * len(e_header))
        for e in edge_stats:
            oob_str = "FAIL" if e["oob"] else "OK"
            dup_str = "YES" if e["has_dup"] else "None"
            print(
                f"{e['edge_type']:<38} | {e['count']:<9} | {oob_str:<6} | {dup_str:<6} | "
                f"{e['out_deg']:<17} | {e['in_deg']:<17}"
            )
        print("-" * len(e_header))

        # 3. Label Breakdown
        print("\n[+] SUPERVISED TASK LABELS:")
        for e in edge_stats:
            if e["labels"] != "None":
                print(f"  * Edge {e['edge_type']}: {e['labels']}")

        print("\n" + "=" * 90 + "\n")


def parse_args() -> argparse.Namespace:
    """Configures and parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Audit PyTorch Geometric HeteroData checkpoint and mappings."
    )
    parser.add_argument(
        "--data_path",
        type=Path,
        default=Path("data/processed/real_hetero_data.pt"),
        help="Path to the saved PyG HeteroData .pt file",
    )
    parser.add_argument(
        "--mapping_path",
        type=Path,
        default=Path("data/processed/entity_mappings.json"),
        help="Path to the entity mapping JSON dictionary",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    auditor = HeteroGraphAuditor(data_path=args.data_path, mapping_path=args.mapping_path)
    auditor.display_report()