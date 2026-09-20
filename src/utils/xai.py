"""
================================================================================
XAI MODULE — Attention Extraction for Heterogeneous Graph Transformer (DTI)
Role: Member D — XAI, Demo App & Technical Report Lead
Maps to roadmap Week 37-38: "Extract draft attention weights from HGT to
test drawing the XAI visualization graph."

Requires: pip install torch torch_geometric
(3D/interactive visualization lives in graph_viz.py, not here.)
================================================================================
VERIFIED STRUCTURE of dummy_hetero_data.pt (read dynamically, not hard-coded,
but this is what's actually in the uploaded file):
    Node:  drug(100, dim=768)  protein(50, dim=480)  disease(20, dim=128)
    Edge:  (drug, binds, protein)         293 edges, HAS edge_label {0,1}
           (protein, associates, disease) 140 edges
           (drug, treats, disease)        100 edges
           + 3 reverse edges (rev_binds, rev_associates, rev_treats)
================================================================================
SCOPE — READ BEFORE USING
--------------------------------------------------------------------------------
WORKS on dummy_hetero_data.pt (tested end-to-end):
   - load_hetero_data / describe_data: read & print graph structure.
   - HeteroEdgeAttention / SimpleHeteroXAIEncoder: REAL attention mechanism
     (per-edge-type Q/K/V + scatter-softmax over each target node, plus a
     self-loop projection and ReLU — see class docstrings for why). Weights
     are RANDOMLY INITIALIZED (no training yet), so attention is correct in
     SHAPE and normalization but NOT yet biologically meaningful.

NOT YET POSSIBLE at this stage (see NotImplementedError in code):
   - map_attention_to_smiles_atoms / map_attention_to_protein_residues: the
     dummy data only stores pre-encoded 768/480-dim vectors, not the raw
     SMILES/FASTA strings, so there is nothing to map attention back onto at
     the atom/residue level. Needs Member A to also keep a
     node_index -> SMILES/UniProt ID lookup table, and attention would need
     to be extracted INSIDE ChemBERTa/ESM-2 (per-token), not inside HGT.
     This is genuinely Week 44-45 work per the roadmap.
   - load_trained_weights: no trained HGT checkpoint exists yet (Member B,
     expected ~Week 41-42).
================================================================================
"""

import torch
import torch.nn as nn


# ============================================================
# 1. LOAD & DESCRIBE DATA
# ============================================================

def load_hetero_data(path: str):
    """Load a HeteroData (.pt) file. PyTorch >=2.6 defaults weights_only=True,
    which BLOCKS loading a HeteroData (a full Python object, not just plain
    tensors) — fall back to weights_only=False (safe here since this is a
    file the team generated itself)."""
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)  # older torch without the weights_only arg


def describe_data(data) -> None:
    """Print a summary of the graph structure — reads DYNAMICALLY from data,
    without assuming any particular node/edge type names or counts."""
    print("=== Node types ===")
    for nt in data.node_types:
        x = data[nt].x
        print(f"  {nt:10s}: {x.shape[0]:4d} nodes, dim={x.shape[1]}")

    print("=== Edge types ===")
    for et in data.edge_types:
        src, rel, dst = et
        ei = data[et].edge_index
        try:
            el = data[et].edge_label
            extra = f", edge_label dtype={el.dtype}"
        except AttributeError:
            extra = ""
        print(f"  ({src} -{rel}-> {dst}): {ei.shape[1]:4d} edges{extra}")


# ============================================================
# 2. HETEROGENEOUS ATTENTION LAYER (hand-written, a SIMPLIFIED version
#    of the original HGT (Hu et al., 2020), but keeping its core idea:
#    per-(src type, relation, dst type) Q/K/V, softmax over each target
#    node's incoming edges.
#    Written from scratch instead of using torch_geometric.nn.HGTConv
#    because HGTConv does NOT expose attention weights through its
#    forward() — hard to extract cleanly for XAI. If Member B builds the
#    production HGT with HGTConv, that will need a separate forward-hook
#    extraction approach (see note at the end of the file).
# ============================================================

class HeteroEdgeAttention(nn.Module):
    """Directed attention for ONE edge type (src_type, rel, dst_type)."""

    def __init__(self, src_dim: int, dst_dim: int, hidden: int = 64):
        super().__init__()
        self.hidden = hidden
        self.W_q = nn.Linear(dst_dim, hidden, bias=False)
        self.W_k = nn.Linear(src_dim, hidden, bias=False)
        self.W_v = nn.Linear(src_dim, hidden, bias=False)

    def forward(self, src_x: torch.Tensor, dst_x: torch.Tensor, edge_index: torch.Tensor):
        """
        src_x: (N_src, src_dim) | dst_x: (N_dst, dst_dim)
        edge_index: (2, E) — row 0 = index into src_x, row 1 = index into dst_x
        Returns (out, attn):
          out:  (N_dst, hidden) aggregated destination embeddings
          attn: (E,)  attention weight PER EDGE — this is what XAI needs
        """
        src_idx, dst_idx = edge_index[0], edge_index[1]
        Q = self.W_q(dst_x)[dst_idx]          # (E, hidden)
        K = self.W_k(src_x)[src_idx]          # (E, hidden)
        V = self.W_v(src_x)[src_idx]          # (E, hidden)

        scores = (Q * K).sum(dim=-1) / (self.hidden ** 0.5)   # (E,)
        attn = self._scatter_softmax(scores, dst_idx, dst_x.size(0))

        out = torch.zeros(dst_x.size(0), self.hidden, device=src_x.device)
        out.index_add_(0, dst_idx, attn.unsqueeze(-1) * V)
        return out, attn

    @staticmethod
    def _scatter_softmax(scores: torch.Tensor, index: torch.Tensor, num_targets: int) -> torch.Tensor:
        """Softmax PER GROUP (each target node is one group). Hand-written
        using scatter_reduce_/index_add_ (plain PyTorch) so it does NOT
        depend on the torch_scatter package (which needs to match the exact
        torch+CUDA build — a common install headache across team members'
        machines/Colab)."""
        max_per_target = torch.full((num_targets,), float("-inf"), device=scores.device)
        max_per_target.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
        shifted = scores - max_per_target[index]
        exp = shifted.exp()
        sum_per_target = torch.zeros(num_targets, device=scores.device)
        sum_per_target.index_add_(0, index, exp)
        return exp / sum_per_target[index].clamp_min(1e-12)


class SimpleHeteroXAIEncoder(nn.Module):
    """Wraps one HeteroEdgeAttention per edge type + one self-projection per
    node type, built dynamically from data.metadata() — no hard-coded
    node/edge names, so this keeps working once dummy_hetero_data.pt is
    replaced with the real graph."""

    def __init__(self, metadata, in_dims: dict, hidden: int = 64):
        super().__init__()
        node_types, edge_types = metadata
        self.hidden = hidden
        self.layers = nn.ModuleDict({
            f"{src}__{rel}__{dst}": HeteroEdgeAttention(in_dims[src], in_dims[dst], hidden)
            for (src, rel, dst) in edge_types
        })
        # Self-loop projection: keeps the node's OWN features in its updated
        # embedding. Without this, a node's new embedding would be built
        # ENTIRELY from its neighbors' messages and would completely forget
        # its own original feature vector (e.g. a protein's ESM-2 embedding)
        # — a classic missing-residual/self-loop bug in hand-written GNNs.
        self.self_proj = nn.ModuleDict({nt: nn.Linear(dim, hidden) for nt, dim in in_dims.items()})

    def forward(self, x_dict: dict, edge_index_dict: dict):
        out_dict = {nt: self.self_proj[nt](x) for nt, x in x_dict.items()}  # init from self, not zeros
        attn_dict = {}
        for (src, rel, dst), edge_index in edge_index_dict.items():
            key = f"{src}__{rel}__{dst}"
            out, attn = self.layers[key](x_dict[src], x_dict[dst], edge_index)
            out_dict[dst] = out_dict[dst] + out     # sum if a dst type receives from several edge types
            attn_dict[(src, rel, dst)] = attn
        # Non-linearity after aggregation — without it, the whole encoder
        # (even with attention in the middle) collapses to a single LINEAR
        # transform of the input, which severely limits its expressiveness.
        out_dict = {nt: torch.relu(out) for nt, out in out_dict.items()}
        return out_dict, attn_dict


# ============================================================
# 3. EXTRACT + QUERY ATTENTION (the XAI core)
# ============================================================

def run_encoder(model, data):
    """Single forward pass; returns (out_dict, attn_dict) straight from the
    model. Both extract_dti_attention() and predict_binding_score() build on
    this so a UI 'Predict' click only runs the model once, not twice."""
    with torch.no_grad():
        return model(data.x_dict, data.edge_index_dict)


def extract_dti_attention(model, data, dti_edge_type=("drug", "binds", "protein")):
    """One forward pass; returns the full per-edge-type attention dict plus
    the array specifically for the DTI edge (drug-binds-protein) for use in
    the Web Demo's explanation panel."""
    _, attn_dict = run_encoder(model, data)
    return attn_dict, attn_dict.get(dti_edge_type)


def predict_binding_score(out_dict, drug_idx: int, protein_idx: int, hidden: int) -> float:
    """Toy binding-score head: scaled dot product of the two nodes' updated
    embeddings, squashed to [0,1] with a sigmoid. This is NOT a trained
    classifier — it exists only so the app's 'Predict' button returns a
    complete (score, explanation) pair end-to-end, until Member B ships the
    real prediction head alongside a trained HGT (see load_trained_weights)."""
    drug_emb = out_dict["drug"][drug_idx]
    protein_emb = out_dict["protein"][protein_idx]
    score = torch.sigmoid((drug_emb * protein_emb).sum() / (hidden ** 0.5))
    return score.item()


def top_attended_proteins_for_drug(data, dti_attn, drug_idx: int, k: int = 5,
                                    dti_edge_type=("drug", "binds", "protein")):
    """For a given drug_idx, return the k proteins the model 'attends' to
    most among the proteins IT ACTUALLY HAS an edge to (never invents an
    edge that doesn't exist in the graph)."""
    edge_index = data[dti_edge_type].edge_index
    mask = edge_index[0] == drug_idx
    if mask.sum() == 0:
        return []  # this drug has no 'binds' edge in the graph
    protein_ids = edge_index[1][mask]
    scores = dti_attn[mask]
    topk = torch.topk(scores, k=min(k, len(scores)))
    return list(zip(protein_ids[topk.indices].tolist(), topk.values.tolist()))


def compute_hypothetical_attention(model, data, drug_idx: int, protein_idx: int,
                                    dti_edge_type=("drug", "binds", "protein")):
    """Ask 'what attention WOULD this drug-protein pair get if it were an
    edge?' — temporarily appends the (drug_idx, protein_idx) pair to the
    real edge_index, re-runs the forward pass (so softmax at the protein
    node is renormalised over its real neighbours PLUS this new one), reads
    off the new edge's attention weight, then restores the original graph
    (no permanent mutation). This is what powers the 'draw the predicted
    interaction' visualization in graph_viz.py.
    Returns: (new_edge_attention: float, updated_existing_attention: Tensor)
    """
    original_ei = data[dti_edge_type].edge_index
    new_edge = torch.tensor([[drug_idx], [protein_idx]], dtype=torch.long)
    augmented_ei = torch.cat([original_ei, new_edge], dim=1)

    data[dti_edge_type].edge_index = augmented_ei
    try:
        with torch.no_grad():
            _, attn_dict = model(data.x_dict, data.edge_index_dict)
        full_attn = attn_dict[dti_edge_type]
        new_edge_attn = full_attn[-1].item()
        existing_attn = full_attn[:-1]
    finally:
        data[dti_edge_type].edge_index = original_ei  # always restore, even on error

    return new_edge_attn, existing_attn


# ============================================================
# 4. NOT YET POSSIBLE AT THIS STAGE
# ============================================================

def map_attention_to_smiles_atoms(*args, **kwargs):
    raise NotImplementedError(
        "NOT POSSIBLE YET: dummy_hetero_data.pt does not store the raw SMILES "
        "string, only a pre-encoded 768-dim ChemBERTa vector -> there is no way "
        "to map attention back to individual atoms. Needs Member A to provide a "
        "node_index -> SMILES lookup table, and attention would need to be "
        "extracted INSIDE ChemBERTa (per-token), not inside HGT. This is "
        "Week 44-45 work per the roadmap."
    )


def map_attention_to_protein_residues(*args, **kwargs):
    raise NotImplementedError(
        "NOT POSSIBLE YET: same reasoning as above — needs a node_index -> "
        "FASTA lookup table plus per-residue attention extracted INSIDE "
        "ESM-2, not the pooled 480-dim vector used here."
    )


def load_trained_weights(model, checkpoint_path: str):
    raise NotImplementedError(
        "NOT AVAILABLE YET: no trained HGT checkpoint exists (Member B, "
        "expected ~Week 41-42). Once available: "
        "model.load_state_dict(torch.load(checkpoint_path)['model_state'])"
    )


# ============================================================
# 5. QUICK SELF-TEST ON DUMMY DATA
# ============================================================

if __name__ == "__main__":
    DATA_PATH = "../data/dummy_hetero_data.pt"
    data = load_hetero_data(DATA_PATH)
    describe_data(data)

    in_dims = {nt: data[nt].x.size(1) for nt in data.node_types}
    model = SimpleHeteroXAIEncoder(data.metadata(), in_dims, hidden=64)

    attn_dict, dti_attn = extract_dti_attention(model, data)
    print(f"\n'binds' edges with attention: {dti_attn.shape[0]}")

    example_drug = int(data["drug", "binds", "protein"].edge_index[0][0])
    top5 = top_attended_proteins_for_drug(data, dti_attn, example_drug, k=5)
    print(f"Top attended proteins for Drug #{example_drug} (dummy weights):")
    for pid, w in top5:
        print(f"   Protein #{pid}: attention={w:.4f}")

    new_attn, _ = compute_hypothetical_attention(model, data, example_drug, protein_idx=1)
    print(f"Hypothetical attention if Drug #{example_drug} also bound Protein #1: {new_attn:.4f}")