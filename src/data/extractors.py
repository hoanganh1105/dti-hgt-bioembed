"""
Bio-Language Model Feature Extractors.
Extracts frozen embeddings from ChemBERTa (drugs), ESM-2 (proteins),
and SapBERT (disease names -> dense text embedding).
"""

import logging
from typing import List, Optional
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger("BioFeatureExtractor")


class BioFeatureExtractor:
    """Wrapper class managing ChemBERTa, ESM-2, and SapBERT forward passes."""

    def __init__(self, device: Optional[torch.device] = None, load_disease_model: bool = True) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Molecular foundation model (768-dim)
        self.chem_name = "seyonec/ChemBERTa-zinc-base-v1"
        self.chem_tokenizer = AutoTokenizer.from_pretrained(self.chem_name)
        self.chem_model = AutoModel.from_pretrained(
            self.chem_name, 
            use_safetensors=True
        ).to(self.device)
        self.chem_model.eval()

        # 2. Protein sequence foundation model (480-dim)
        self.esm_name = "facebook/esm2_t12_35M_UR50D"
        self.esm_tokenizer = AutoTokenizer.from_pretrained(self.esm_name)
        self.esm_model = AutoModel.from_pretrained(
            self.esm_name, 
            use_safetensors=True
        ).to(self.device)
        self.esm_model.eval()

        # 3. Disease name embedding model (projected to 128-dim). SapBERT is
        # trained to place synonymous UMLS concept names close together, which
        # is why it's used for disease *names* rather than a generic sentence
        # encoder. Loaded lazily/optionally so callers that don't need it
        # (e.g. dummy-data generation) never pay the download cost.
        self.disease_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
        self.disease_tokenizer = None
        self.disease_model = None
        self.disease_proj: Optional[torch.nn.Linear] = None
        if load_disease_model:
            self._load_disease_model()

    def _load_disease_model(self) -> None:
        """Loads SapBERT on demand. Kept separate so failures here don't break
        drug/protein extraction."""
        try:
            self.disease_tokenizer = AutoTokenizer.from_pretrained(self.disease_name)
            self.disease_model = AutoModel.from_pretrained(
                self.disease_name, use_safetensors=True
            ).to(self.device)
            self.disease_model.eval()
            # SapBERT's native hidden size is 768; project down to the
            # project's agreed 128-dim disease slot. Fixed (untrained) random
            # projection - good enough for a first pass, but should be
            # swapped for a learned projection or PCA fit on the full disease
            # vocabulary before final experiments.
            hidden_size = self.disease_model.config.hidden_size
            torch.manual_seed(42)
            self.disease_proj = torch.nn.Linear(hidden_size, 128, bias=False).to(self.device)
            self.disease_proj.eval()
        except Exception as e:
            logger.warning(
                "Could not load disease embedding model (%s): %s. "
                "extract_disease_features() will fall back to random vectors.",
                self.disease_name, e,
            )
            self.disease_tokenizer = None
            self.disease_model = None

    @torch.no_grad()
    def extract_drug_features(self, smiles_list: List[str], batch_size: int = 16) -> torch.Tensor:
        """Extracts [N, 768] mean-pooled tensor representations for molecules."""
        embeddings = []
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i : i + batch_size]
            tokens = self.chem_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.chem_model(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = torch.sum(outputs.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            embeddings.append(pooled.cpu())

        return torch.cat(embeddings, dim=0) if embeddings else torch.empty((0, 768))

    @torch.no_grad()
    def extract_protein_features(self, fasta_list: List[str], batch_size: int = 4) -> torch.Tensor:
        """Extracts [N, 480] mean-pooled tensor representations for protein targets."""
        embeddings = []
        for i in range(0, len(fasta_list), batch_size):
            batch = fasta_list[i : i + batch_size]
            tokens = self.esm_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.esm_model(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = torch.sum(outputs.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            embeddings.append(pooled.cpu())

        return torch.cat(embeddings, dim=0) if embeddings else torch.empty((0, 480))

    @torch.no_grad()
    def extract_disease_features(self, disease_names: List[str], batch_size: int = 32) -> torch.Tensor:
        """
        Extracts [N, 128] embeddings for disease/indication names via SapBERT,
        mean-pooled then projected to the project's 128-dim disease slot.

        Falls back to torch.randn (with a loud warning, never silent) if the
        model failed to load, so downstream code can tell "real embedding"
        apart from "placeholder".
        """
        if self.disease_model is None or self.disease_tokenizer is None:
            logger.warning(
                "Disease embedding model unavailable - returning torch.randn "
                "placeholders for %d disease names. Do NOT use these for real "
                "experiments; re-run with the model available.", len(disease_names)
            )
            torch.manual_seed(42)
            return torch.randn((len(disease_names), 128), dtype=torch.float32)

        embeddings = []
        for i in range(0, len(disease_names), batch_size):
            batch = disease_names[i : i + batch_size]
            tokens = self.disease_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.disease_model(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = torch.sum(outputs.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            projected = self.disease_proj(pooled)
            embeddings.append(projected.cpu())

        return torch.cat(embeddings, dim=0) if embeddings else torch.empty((0, 128))


if __name__ == "__main__":
    # Sanity check
    extractor = BioFeatureExtractor()
    test_smiles = ["CC(=O)OC1=CC=CC=C1C(=O)O"]
    test_fasta = ["MSLFLRLLQLLVLGLVALV"]
    test_diseases = ["Type 2 diabetes mellitus"]

    d_x = extractor.extract_drug_features(test_smiles)
    p_x = extractor.extract_protein_features(test_fasta)
    dis_x = extractor.extract_disease_features(test_diseases)
    print("Sanity Check Passed:")
    print(f"Drug shape: {d_x.shape} (Expected: [1, 768])")
    print(f"Protein shape: {p_x.shape} (Expected: [1, 480])")
    print(f"Disease shape: {dis_x.shape} (Expected: [1, 128])")