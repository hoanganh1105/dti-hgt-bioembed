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

    # --- Auxiliary relation sources, all fetched via PyTDC (same pattern as
    # fetch_or_load_raw) so no external manual downloads or ID-crosswalk
    # files are needed. Entities are matched against the main DTI table by
    # canonicalized SMILES / cleaned FASTA - NOT by each source's own native
    # ID - since those ID namespaces don't line up across TDC datasets.
    ddi_dataset_name: str = "DrugBank"    # tdc.multi_pred.DDI -> drug-drug "interacts"
    ppi_dataset_name: str = "HuRI"        # tdc.multi_pred.PPI -> protein-protein "interacts"
    # NOTE: verify this against `tdc.utils.retrieve_dataset_names("gda")`
    # before running for real - not independently confirmed at write time.
    gda_dataset_name: str = "DisGeNET"    # tdc.multi_pred.GDA -> protein-disease "associates"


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
        # Strip a trailing '*' (stop-codon marker) - standard notation in
        # sequences translated directly from gene/transcript records (e.g.
        # Ensembl-sourced datasets like HuRI), harmless to strip even when
        # absent (e.g. UniProt-style FASTA from BindingDB never has it).
        # Found via diagnostics.py: ALL of HuRI's PPI sequences were being
        # rejected by this check for exactly this reason, producing silent
        # 0 protein-interacts-protein edges with no error.
        clean_seq = clean_seq.rstrip("*")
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
        self._extractor: Optional[BioFeatureExtractor] = None

    @property
    def extractor(self) -> BioFeatureExtractor:
        """
        Lazy-loaded: ChemBERTa/ESM-2/SapBERT are only downloaded/loaded on
        first actual use (build_graph), not just from instantiating the
        pipeline. Lets callers that only need fetch_or_load_raw()/
        standardize() - e.g. graph_stats.py - skip paying the model-loading
        cost entirely.
        """
        if self._extractor is None:
            self._extractor = BioFeatureExtractor()
        return self._extractor

    def fetch_or_load_raw(self) -> pd.DataFrame:
        raw_csv = self.config.raw_dir / "dti_raw.csv"
        if raw_csv.exists():
            logger.info("Found cached raw data at %s", raw_csv)
            return pd.read_csv(raw_csv)

        logger.info("Fetching %s via PyTDC...", self.config.benchmark_name)
        try:
            from tdc.multi_pred import DTI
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

    def fetch_or_load_ddi(self) -> pd.DataFrame:
        """Drug-drug interaction pairs (DrugBank, via PyTDC) -> 'interacts' edge between drugs."""
        raw_csv = self.config.raw_dir / "ddi_raw.csv"
        if raw_csv.exists():
            logger.info("Found cached DDI data at %s", raw_csv)
            return pd.read_csv(raw_csv)

        logger.info("Fetching DDI/%s via PyTDC...", self.config.ddi_dataset_name)
        try:
            from tdc.multi_pred import DDI
            df = DDI(name=self.config.ddi_dataset_name).get_data()
            df.to_csv(raw_csv, index=False)
            return df
        except Exception as e:
            logger.warning("DDI download failed (%s). Using fallback template.", e)
            df = pd.DataFrame([
                {"Drug1_ID": "DB00945", "Drug1": "CC(=O)OC1=CC=CC=C1C(=O)O",
                 "Drug2_ID": "DB00316", "Drug2": "CC(=O)NC1=CC=C(O)C=C1", "Y": 1},
            ])
            df.to_csv(raw_csv, index=False)
            return df

    def fetch_or_load_ppi(self) -> pd.DataFrame:
        """Protein-protein interaction pairs (HuRI, via PyTDC) -> 'interacts' edge between proteins."""
        raw_csv = self.config.raw_dir / "ppi_raw.csv"
        if raw_csv.exists():
            logger.info("Found cached PPI data at %s", raw_csv)
            return pd.read_csv(raw_csv)

        logger.info("Fetching PPI/%s via PyTDC...", self.config.ppi_dataset_name)
        try:
            from tdc.multi_pred import PPI
            df = PPI(name=self.config.ppi_dataset_name).get_data()
            df.to_csv(raw_csv, index=False)
            return df
        except Exception as e:
            logger.warning("PPI download failed (%s). Using fallback template.", e)
            df = pd.DataFrame([
                {"Protein1_ID": "P23219", "Protein1": "MSRQWLVALLALLLCAGGARAGAPGPSGPGPGVGSGLGLSLGLGLG",
                 "Protein2_ID": "P35354", "Protein2": "MLARALLLCAAVLALSGAANPCCSHPCQNRGVCMSVGFDQYKCDCT"},
            ])
            df.to_csv(raw_csv, index=False)
            return df

    def fetch_or_load_gda(self) -> pd.DataFrame:
        """
        Gene/protein-disease associations (DisGeNET, via PyTDC) -> disease
        nodes + 'associates' edge between protein and disease.
        NOTE: self.config.gda_dataset_name is not independently confirmed -
        if this fetch fails on the exact name, run
        `from tdc.utils import retrieve_dataset_names; retrieve_dataset_names("gda")`
        and update the config.
        """
        raw_csv = self.config.raw_dir / "gda_raw.csv"
        if raw_csv.exists():
            logger.info("Found cached GDA data at %s", raw_csv)
            return pd.read_csv(raw_csv)

        logger.info("Fetching GDA/%s via PyTDC...", self.config.gda_dataset_name)
        try:
            from tdc.multi_pred import GDA
            df = GDA(name=self.config.gda_dataset_name).get_data()
            df.to_csv(raw_csv, index=False)
            return df
        except Exception as e:
            logger.warning(
                "GDA download failed (%s). This may mean gda_dataset_name='%s' "
                "is wrong - check tdc.utils.retrieve_dataset_names('gda'). "
                "Using a tiny fallback template for now.",
                e, self.config.gda_dataset_name,
            )
            df = pd.DataFrame([
                {"Gene_ID": "P23219", "Gene": "MSRQWLVALLALLLCAGGARAGAPGPSGPGPGVGSGLGLSLGLGLG",
                 "Disease_ID": "C0030193", "Disease": "Pain", "Y": 1.0},
            ])
            df.to_csv(raw_csv, index=False)
            return df

    @staticmethod
    def _first_matching_column(df: pd.DataFrame, candidates: list, role: str) -> Optional[str]:
        """Returns the first column name from `candidates` present in df, or
        None (with a warning) if none match - used because we haven't
        independently verified every source dataframe's exact schema."""
        for c in candidates:
            if c in df.columns:
                return c
        logger.warning(
            "Could not find a '%s' column among %s in columns %s. "
            "Inspect the fetched dataframe and update the candidate list.",
            role, candidates, list(df.columns),
        )
        return None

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

    @staticmethod
    def _clean_column_fast(series: pd.Series, clean_fn) -> pd.Series:
        """
        Applies clean_fn (canonicalize_smiles / sanitize_fasta) only to the
        column's UNIQUE values, then maps the result back onto every row.
        Large pairwise tables (e.g. 191k DDI rows) repeat the same drug many
        times; re-running RDKit on every row is wasted work. Reduces from
        O(rows) expensive calls to O(unique values).
        """
        unique_vals = series.dropna().unique()
        clean_map = {v: clean_fn(v) for v in unique_vals}
        return series.map(clean_map)

    def _add_same_type_edges(
        self,
        graph: HeteroData,
        assoc_df: pd.DataFrame,
        col1: str,
        col2: str,
        clean_fn,
        entity_idx: dict,
        node_type: str,
        edge_name: str,
    ) -> None:
        """
        Builds a symmetric (node_type -[edge_name]-> node_type) edge type -
        e.g. drug-interacts-drug (DDI) or protein-interacts-protein (PPI).
        Matches purely by cleaned SMILES/FASTA value against entity_idx
        (built from the same cleaning function in standardize()), so no ID
        crosswalk is needed - the two sides never have to agree on IDs.
        """
        left = self._clean_column_fast(assoc_df[col1], clean_fn)
        right = self._clean_column_fast(assoc_df[col2], clean_fn)
        pairs = pd.DataFrame({"a": left, "b": right}).dropna()
        pairs = pairs[pairs["a"].isin(entity_idx.keys()) & pairs["b"].isin(entity_idx.keys())]

        if pairs.empty:
            logger.warning(
                "No %s-%s-%s edges matched - none of the source's %s/%s values "
                "overlap with the main DTI table's cleaned entities.",
                node_type, edge_name, node_type, col1, col2,
            )
            return

        a_idx = pairs["a"].map(entity_idx).tolist()
        b_idx = pairs["b"].map(entity_idx).tolist()
        # symmetric: add both directions so message passing works both ways
        edge_index = torch.tensor([a_idx + b_idx, b_idx + a_idx], dtype=torch.long)
        edge_index = torch.unique(edge_index, dim=1)

        graph[node_type, edge_name, node_type].edge_index = edge_index
        logger.info(
            "Built %d %s-%s-%s edges (%.1f%% of %d source rows matched).",
            edge_index.size(1), node_type, edge_name, node_type,
            100 * len(pairs) / max(len(assoc_df), 1), len(assoc_df),
        )

    def build_graph(self, df: pd.DataFrame) -> HeteroData:
        logger.info("Building HeteroData graph and mapping indices...")
        unique_drugs = df[["drug_id", "smiles"]].drop_duplicates("drug_id").reset_index(drop=True)
        unique_targets = df[["target_id", "fasta"]].drop_duplicates("target_id").reset_index(drop=True)

        drug2idx = {id_: i for i, id_ in enumerate(unique_drugs["drug_id"])}
        target2idx = {id_: i for i, id_ in enumerate(unique_targets["target_id"])}
        # SMILES/FASTA -> index lookups, used to match auxiliary sources
        # (DDI/PPI/GDA) without relying on their native ID systems.
        smiles2idx = {s: drug2idx[d] for d, s in zip(unique_drugs["drug_id"], unique_drugs["smiles"])}
        fasta2idx = {f: target2idx[t] for t, f in zip(unique_targets["target_id"], unique_targets["fasta"])}

        # --- protein-associates-disease (GDA, DisGeNET) ---
        # Matched FIRST, before building disease nodes: we only want disease
        # nodes for diseases that actually end up with an edge. Building
        # embeddings for DisGeNET's full ~15-25k disease vocabulary up front
        # (most of which never touch our BindingDB protein set) would waste
        # a lot of SapBERT compute on nodes with zero edges - useless to HGT.
        gda_df = self.fetch_or_load_gda()
        gda_disease_id_col = self._first_matching_column(gda_df, ["Disease_ID", "disease_id"], "disease id")
        gda_disease_name_col = self._first_matching_column(gda_df, ["Disease", "disease_name", "Disease_Name"], "disease name")
        gda_gene_col = self._first_matching_column(gda_df, ["Gene", "gene", "Gene_Sequence"], "gene/protein sequence")

        disease2idx: dict = {}
        disease_names: list = []
        gda_matched_pairs: Optional[pd.DataFrame] = None
        if gda_gene_col and gda_disease_id_col and gda_disease_name_col:
            gene_clean = self._clean_column_fast(
                gda_df[gda_gene_col],
                lambda s: BiologicalStandardizer.sanitize_fasta(s, self.config.min_fasta_length, self.config.max_fasta_length),
            )
            candidate_pairs = pd.DataFrame({
                "protein": gene_clean,
                "disease_id": gda_df[gda_disease_id_col],
                "disease_name": gda_df[gda_disease_name_col],
            }).dropna(subset=["protein", "disease_id"])
            gda_matched_pairs = candidate_pairs[candidate_pairs["protein"].isin(fasta2idx.keys())]

            if not gda_matched_pairs.empty:
                # Disease vocabulary = only diseases that survived the match,
                # not all of DisGeNET.
                disease_records = gda_matched_pairs[["disease_id", "disease_name"]].drop_duplicates("disease_id")
                disease2idx = {id_: i for i, id_ in enumerate(disease_records["disease_id"])}
                disease_names = disease_records["disease_name"].tolist()
                logger.info(
                    "GDA: %d/%d gene rows matched a BindingDB protein via sequence lookup on '%s' -> "
                    "%d disease nodes kept (out of %d unique diseases in the raw GDA table). "
                    "If matched rows is 0, GDA's gene field is likely a symbol/Entrez ID rather than "
                    "a raw protein sequence - inspect gda_df.columns and add a UniProt<->Entrez "
                    "crosswalk instead (or switch to a SMILES-matched source, e.g. SIDER, once its "
                    "exact TDC dataset name is confirmed).",
                    len(gda_matched_pairs), len(gda_df), gda_gene_col,
                    len(disease2idx), gda_df[gda_disease_id_col].nunique(),
                )
            else:
                logger.warning(
                    "No GDA rows matched via sequence lookup on column '%s' - 0 disease nodes built. "
                    "GDA's gene identifier is likely not a raw protein sequence (e.g. gene symbol or "
                    "Entrez ID); inspect gda_df.columns before re-running.", gda_gene_col,
                )
        else:
            logger.warning("Could not build disease nodes from GDA - schema didn't match expected columns.")

        with open(self.config.output_mapping_path, "w") as f:
            json.dump({"drug": drug2idx, "protein": target2idx, "disease": disease2idx}, f, indent=4)

        logger.info("Extracting Bio-LLM features...")
        drug_features = self.extractor.extract_drug_features(unique_drugs["smiles"].tolist())
        protein_features = self.extractor.extract_protein_features(unique_targets["fasta"].tolist())

        graph = HeteroData()
        graph["drug"].x = drug_features
        graph["protein"].x = protein_features
        if disease_names:
            # Real SapBERT text embeddings, only for the matched disease
            # subset above - NOT torch.randn, NOT the full DisGeNET vocab.
            # See extractors.BioFeatureExtractor.extract_disease_features for
            # the (loud, non-silent) random fallback if the model can't load.
            graph["disease"].x = self.extractor.extract_disease_features(disease_names)
        else:
            logger.warning("No disease nodes built - 'disease' node type omitted from this graph.")

        # Main DTI edges (drug-binds-protein)
        src = [drug2idx[d] for d in df["drug_id"]]
        dst = [target2idx[t] for t in df["target_id"]]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        labels = torch.tensor(df["label"].tolist(), dtype=torch.float32)

        graph["drug", "binds", "protein"].edge_index = edge_index
        graph["drug", "binds", "protein"].edge_label = labels
        # Reverse edges for HGT message passing
        graph["protein", "rev_binds", "drug"].edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)

        # --- drug-interacts-drug (DDI, DrugBank) ---
        ddi_df = self.fetch_or_load_ddi()
        ddi_col1 = self._first_matching_column(ddi_df, ["Drug1", "drug1"], "drug1 SMILES")
        ddi_col2 = self._first_matching_column(ddi_df, ["Drug2", "drug2"], "drug2 SMILES")
        if ddi_col1 and ddi_col2:
            self._add_same_type_edges(
                graph, ddi_df, ddi_col1, ddi_col2,
                BiologicalStandardizer.canonicalize_smiles, smiles2idx, "drug", "interacts",
            )

        # --- protein-interacts-protein (PPI, HuRI) ---
        ppi_df = self.fetch_or_load_ppi()
        ppi_col1 = self._first_matching_column(ppi_df, ["Protein1", "protein1"], "protein1 sequence")
        ppi_col2 = self._first_matching_column(ppi_df, ["Protein2", "protein2"], "protein2 sequence")
        if ppi_col1 and ppi_col2:
            self._add_same_type_edges(
                graph, ppi_df, ppi_col1, ppi_col2,
                lambda s: BiologicalStandardizer.sanitize_fasta(s, self.config.min_fasta_length, self.config.max_fasta_length),
                fasta2idx, "protein", "interacts",
            )

        # --- protein-associates-disease (GDA, DisGeNET) - edges from the match computed above ---
        if disease2idx and gda_matched_pairs is not None and not gda_matched_pairs.empty:
            matched = gda_matched_pairs[gda_matched_pairs["disease_id"].isin(disease2idx.keys())]
            p_idx = matched["protein"].map(fasta2idx).tolist()
            d_idx = matched["disease_id"].map(disease2idx).tolist()
            assoc_edge_index = torch.unique(torch.tensor([p_idx, d_idx], dtype=torch.long), dim=1)
            graph["protein", "associates", "disease"].edge_index = assoc_edge_index
            graph["disease", "rev_associates", "protein"].edge_index = torch.stack(
                [assoc_edge_index[1], assoc_edge_index[0]], dim=0
            )
            logger.info("Built %d protein-associates-disease edges.", assoc_edge_index.size(1))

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