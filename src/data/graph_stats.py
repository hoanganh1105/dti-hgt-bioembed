"""
Data & graph analysis utilities for the DTI heterogeneous graph pipeline.

Two layers, matching the two stages of the pipeline:
  1. Raw/cleaned DTI table (before graph construction): affinity
     distribution, SMILES/FASTA length distributions, how many rows got
     dropped by standardize() and why, binds label balance.
  2. Built HeteroData graph (after dataset.py has run and saved a .pt
     file): node/edge counts per type, degree distributions, isolated-node
     checks, DDI/PPI/GDA edge coverage.

Produces both a printed/logged summary and saved artifacts (PNG plots +
a single summary.json) under data/processed/analysis/, so numbers and
figures can be dropped directly into the report/slides without re-deriving
them by hand.

Run standalone (same pattern as dataset.py's own __main__):
    python -m src.data.graph_stats

Assumes `python -m src.data.dataset` has already been run at least once -
this script reads the cached raw CSV and the saved graph rather than
re-fetching/re-building anything. It does NOT load ChemBERTa/ESM-2/SapBERT
(DTIDataPipeline's extractor is lazy - see dataset.py), so it's cheap to
run repeatedly.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless - safe for Colab/CI, no display needed
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.data.dataset import DatasetConfig, DTIDataPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger("GraphStats")


@dataclass(frozen=True)
class AnalysisConfig:
    output_dir: Path = Path("data/processed/analysis")
    summary_json_path: Path = Path("data/processed/analysis/summary.json")


class RawDataAnalyzer:
    """Stats on the DTI table before/after standardize()."""

    def __init__(self, config: AnalysisConfig = AnalysisConfig()) -> None:
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict:
        n_raw, n_clean = len(df_raw), len(df_clean)
        dropped = n_raw - n_clean
        stats = {
            "raw_rows": n_raw,
            "clean_rows": n_clean,
            "dropped_rows": dropped,
            "dropped_pct": round(100 * dropped / max(n_raw, 1), 2),
        }

        if "Y" in df_raw.columns:
            stats["affinity_raw"] = self._describe(df_raw["Y"])
            self._plot_hist(df_raw["Y"], "Raw affinity (Y)", "affinity_hist.png")

        if "label" in df_clean.columns:
            vc = df_clean["label"].value_counts()
            stats["label_balance"] = {str(k): int(v) for k, v in vc.items()}
            self._plot_bar(vc, "Binds label balance (0=neg, 1=pos)", "label_balance.png")

        smiles_len = df_clean["smiles"].str.len()
        fasta_len = df_clean["fasta"].str.len()
        stats["smiles_length"] = self._describe(smiles_len)
        stats["fasta_length"] = self._describe(fasta_len)
        self._plot_hist(smiles_len, "SMILES length (cleaned)", "smiles_length_hist.png")
        self._plot_hist(fasta_len, "FASTA length (cleaned)", "fasta_length_hist.png")

        logger.info("Raw/clean data analysis:\n%s", json.dumps(stats, indent=2, default=str))
        return stats

    @staticmethod
    def _describe(series: pd.Series) -> dict:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return {}
        return {
            "count": int(s.count()), "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "max": float(s.max()),
            "p50": float(s.median()), "p95": float(s.quantile(0.95)),
        }

    def _plot_hist(self, series: pd.Series, title: str, filename: str) -> None:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            logger.warning("Skipping plot '%s' - no numeric data.", title)
            return
        plt.figure(figsize=(6, 4))
        plt.hist(s, bins=50)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(self.config.output_dir / filename, dpi=120)
        plt.close()

    def _plot_bar(self, counts: pd.Series, title: str, filename: str) -> None:
        plt.figure(figsize=(4, 4))
        counts.sort_index().plot(kind="bar")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(self.config.output_dir / filename, dpi=120)
        plt.close()


class GraphAnalyzer:
    """Stats on the already-built HeteroData graph: node/edge counts per
    type, degree distributions, isolated-node checks, label balance.
    Edge counts double as the DDI/PPI/GDA coverage numbers (how many
    drug-interacts-drug / protein-interacts-protein /
    protein-associates-disease edges actually survived the SMILES/FASTA
    match in dataset.py)."""

    def __init__(self, config: AnalysisConfig = AnalysisConfig()) -> None:
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, graph: HeteroData) -> dict:
        stats: dict = {"node_types": {}, "edge_types": {}}

        for node_type in graph.node_types:
            x = graph[node_type].x
            stats["node_types"][node_type] = {"count": int(x.size(0)), "feature_dim": int(x.size(1))}

        degree_counts = {nt: torch.zeros(graph[nt].x.size(0), dtype=torch.long) for nt in graph.node_types}

        for edge_type in graph.edge_types:
            src_type, rel, dst_type = edge_type
            edge_index = graph[edge_type].edge_index
            stats["edge_types"][f"{src_type}-{rel}-{dst_type}"] = int(edge_index.size(1))
            degree_counts[src_type] += torch.bincount(edge_index[0], minlength=graph[src_type].x.size(0))
            degree_counts[dst_type] += torch.bincount(edge_index[1], minlength=graph[dst_type].x.size(0))

        stats["degree_summary"] = {}
        for nt, deg in degree_counts.items():
            deg_list = deg.tolist()
            isolated = sum(1 for d in deg_list if d == 0)
            stats["degree_summary"][nt] = {
                "mean_degree": round(sum(deg_list) / max(len(deg_list), 1), 2),
                "max_degree": max(deg_list) if deg_list else 0,
                "isolated_nodes": isolated,
                "isolated_pct": round(100 * isolated / max(len(deg_list), 1), 2),
            }
            self._plot_hist(deg_list, f"{nt} node degree distribution", f"{nt}_degree_hist.png")

        if ("drug", "binds", "protein") in graph.edge_types:
            labels = graph["drug", "binds", "protein"].edge_label
            unique, counts = labels.unique(return_counts=True)
            stats["binds_label_balance"] = {str(int(u.item())): int(c.item()) for u, c in zip(unique, counts)}

        if stats["edge_types"]:
            self._plot_bar(pd.Series(stats["edge_types"]), "Edge counts per relation", "edge_counts.png")

        logger.info("Graph analysis:\n%s", json.dumps(stats, indent=2, default=str))
        return stats

    def _plot_hist(self, values: list, title: str, filename: str) -> None:
        if not values:
            return
        plt.figure(figsize=(6, 4))
        plt.hist(values, bins=min(50, max(len(set(values)), 1)))
        plt.title(title)
        plt.xlabel("degree")
        plt.tight_layout()
        plt.savefig(self.config.output_dir / filename, dpi=120)
        plt.close()

    def _plot_bar(self, counts: pd.Series, title: str, filename: str) -> None:
        plt.figure(figsize=(8, 4))
        counts.sort_values(ascending=False).plot(kind="bar")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(self.config.output_dir / filename, dpi=120)
        plt.close()


def run_full_analysis() -> dict:
    ds_config = DatasetConfig()
    # Cheap: extractor is lazy (see dataset.py), so this does NOT trigger
    # ChemBERTa/ESM-2/SapBERT downloads - only mkdir's raw/processed dirs.
    pipeline = DTIDataPipeline(ds_config)

    # --- Layer 1: raw/cleaned data ---
    raw_csv = ds_config.raw_dir / "dti_raw.csv"
    if not raw_csv.exists():
        logger.warning(
            "No cached raw data at %s - run `python -m src.data.dataset` "
            "first. Skipping raw-data analysis.", raw_csv,
        )
        raw_stats: dict = {}
    else:
        df_raw = pipeline.fetch_or_load_raw()
        df_clean = pipeline.standardize(df_raw)
        raw_stats = RawDataAnalyzer().analyze(df_raw, df_clean)

    # --- Layer 2: built graph ---
    # Reads the already-saved graph instead of rebuilding - rebuilding would
    # re-run every feature extractor and every DDI/PPI/GDA fetch for nothing.
    if not ds_config.output_graph_path.exists():
        logger.warning(
            "No saved graph found at %s - run `python -m src.data.dataset` "
            "first. Skipping graph-level analysis.", ds_config.output_graph_path,
        )
        graph_stats: dict = {}
    else:
        graph = torch.load(ds_config.output_graph_path, weights_only=False)
        graph_stats = GraphAnalyzer().analyze(graph)

    summary = {"raw_data": raw_stats, "graph": graph_stats}
    analysis_config = AnalysisConfig()
    with open(analysis_config.summary_json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Full summary + plots written to %s", analysis_config.output_dir)
    return summary


if __name__ == "__main__":
    run_full_analysis()
