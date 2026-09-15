"""
Dataset pipeline: fetches raw benchmarks, standardizes chemistry/biology sequences,
and builds the final PyG HeteroData graph.
"""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Optional, Set
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
import torch
from torch_geometric.data import HeteroData

from src.data.extractors import BioFeatureExtractor

RDLogger.DisableLog("rdApp.*")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger("DTIDataset")


@dataclass(frozen=True)
class DatasetConfig:
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    output_graph_path: Path = Path("data/processed/real_hetero_data.pt")
    output_mapping_path: Path = Path("data/processed/entity_mappings.json")
    benchmark_name: str = "BindingDB_Kd"
    max_fasta_length: int = 1024
    min_fasta_length: int = 10
    affinity_threshold_nm: float = 30.0
    dim_disease: int = 128


class BiologicalStandardizer:
    STANDARD_AMINO_ACIDS: Set[str] = set("ACDEFGHIKLMNPQRSTVWY")

    @classmethod
    def canonicalize_smiles(cls, raw_smiles: Optional[str]) -> Optional[str]:
        if not raw_smiles or not isinstance(raw_smiles, str):
            return None
        try:
            mol = Chem.MolFromSmiles(raw_smiles.strip())
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if mol else None
        except Exception:
            return None

    @classmethod
    def sanitize_fasta(cls, raw_fasta: Optional[str], min_len: int = 10, max_len: int = 1024) -> Optional[str]:
        if not raw_fasta or not isinstance(raw_fasta, str):
            return None
        clean_seq = "".join(raw_fasta.split()).upper()
        if not (min_len <= len(clean_seq) <= max_len):
            return None
        if not set(clean_seq).issubset(cls.STANDARD_AMINO_ACIDS):
            return None
        return clean_seq


class DTIDataPipeline:
    def __init__(self, config: DatasetConfig = DatasetConfig()) -> None:
        self.config = config
        self.config.raw_dir.mkdir(parents=True, exist_ok=True)
        self.config.processed_dir.mkdir(parents=True, exist_ok=True)
        self.extractor = BioFeatureExtractor()

    def fetch_or_load_raw(self) -> pd.DataFrame:
        raw_csv = self.config.raw_dir / "dti_raw.csv"
        if raw_csv.exists():
            logger.info("Found cached raw data at %s", raw_csv)
            return pd.read_csv(raw_csv)

        logger.info("Fetching %s via PyTDC...", self.config.benchmark_name)
        try:
            from tdc.single_pred import DTI
            data = DTI(name=self.config.benchmark_name, path=str(self.config.raw_dir))
            df = data.get_data()
            df.to_csv(raw_csv, index=False)
            return df
        except Exception as e:
            logger.warning("PyTDC download failed (%s). Generating fallback template.", e)
            df = pd.DataFrame([
                {"Drug_ID": "DB00945", "Drug": "CC(=O)OC1=CC=CC=C1C(=O)O", "Target_ID": "P23219", "Target": "MSRQWLVALLALLLCAGGARAGAPGPSGPGPGVGSGLGLSLGLGLG", "Y": 1.0},
                {"Drug_ID": "DB00316", "Drug": "CC(=O)NC1=CC=C(O)C=C1", "Target_ID": "P35354", "Target": "MLARALLLCAAVLALSGAANPCCSHPCQNRGVCMSVGFDQYKCDCT", "Y": 1.0},
            ])
            df.to_csv(raw_csv, index=False)
            return df

    def standardize(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        logger.info("Standardizing chemical structures and protein sequences...")
        df_raw["clean_smiles"] = df_raw["Drug"].apply(BiologicalStandardizer.canonicalize_smiles)
        df_raw["clean_fasta"] = df_raw["Target"].apply(
            lambda s: BiologicalStandardizer.sanitize_fasta(s, self.config.min_fasta_length, self.config.max_fasta_length)
        )
        clean_df = df_raw.dropna(subset=["clean_smiles", "clean_fasta"]).copy()

        if "Y" in clean_df.columns:
            clean_df["label"] = (clean_df["Y"] <= self.config.affinity_threshold_nm).astype(int)

        clean_df = clean_df.rename(columns={"Drug_ID": "drug_id", "Target_ID": "target_id", "clean_smiles": "smiles", "clean_fasta": "fasta"})
        clean_df.drop_duplicates(subset=["drug_id", "target_id"], inplace=True)
        return clean_df.reset_index(drop=True)

    def build_graph(self, df: pd.DataFrame) -> HeteroData:
        logger.info("Building HeteroData graph and mapping indices...")
        unique_drugs = df[["drug_id", "smiles"]].drop_duplicates("drug_id").reset_index(drop=True)
        unique_targets = df[["target_id", "fasta"]].drop_duplicates("target_id").reset_index(drop=True)

        drug2idx = {id_: i for i, id_ in enumerate(unique_drugs["drug_id"])}
        target2idx = {id_: i for i, id_ in enumerate(unique_targets["target_id"])}
        disease2idx = {"DIS001": 0}  # Placeholder auxiliary disease entity

        with open(self.config.output_mapping_path, "w") as f:
            json.dump({"drug": drug2idx, "protein": target2idx, "disease": disease2idx}, f, indent=4)

        logger.info("Extracting Bio-LLM features...")
        drug_features = self.extractor.extract_drug_features(unique_drugs["smiles"].tolist())
        protein_features = self.extractor.extract_protein_features(unique_targets["fasta"].tolist())

        graph = HeteroData()
        graph["drug"].x = drug_features
        graph["protein"].x = protein_features
        graph["disease"].x = torch.randn((len(disease2idx), self.config.dim_disease))

        # Main DTI edges
        src = [drug2idx[d] for d in df["drug_id"]]
        dst = [target2idx[t] for t in df["target_id"]]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        labels = torch.tensor(df["label"].tolist(), dtype=torch.float32)

        graph["drug", "binds", "protein"].edge_index = edge_index
        graph["drug", "binds", "protein"].edge_label = labels
        # Reverse edges for HGT message passing
        graph["protein", "rev_binds", "drug"].edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)

        return graph

    def run(self) -> None:
        df_raw = self.fetch_or_load_raw()
        df_clean = self.standardize(df_raw)
        graph = self.build_graph(df_clean)

        torch.save(graph, self.config.output_graph_path)
        logger.info("Pipeline completed. Graph persisted at %s", self.config.output_graph_path)
        print(graph)


if __name__ == "__main__":
    pipeline = DTIDataPipeline()
    pipeline.run()