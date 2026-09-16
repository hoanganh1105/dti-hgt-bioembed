"""
Bio-Language Model Feature Extractors.
Extracts frozen embeddings from ChemBERTa (drugs) and ESM-2 (proteins).
"""

from typing import List, Optional
import torch
from transformers import AutoModel, AutoTokenizer


class BioFeatureExtractor:
    """Wrapper class managing ChemBERTa and ESM-2 forward passes."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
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


if __name__ == "__main__":
    # Sanity check
    extractor = BioFeatureExtractor()
    test_smiles = ["CC(=O)OC1=CC=CC=C1C(=O)O"]
    test_fasta = ["MSLFLRLLQLLVLGLVALV"]

    d_x = extractor.extract_drug_features(test_smiles)
    p_x = extractor.extract_protein_features(test_fasta)
    print("Sanity Check Passed:")
    print(f"Drug shape: {d_x.shape} (Expected: [1, 768])")
    print(f"Protein shape: {p_x.shape} (Expected: [1, 480])")