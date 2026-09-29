"""
================================================================================
XAI MODULE - Attention Extraction for the Heterogeneous Graph Transformer (DTI)
Role: Member D - XAI, Demo App & Technical Report Lead

Revised after a technical review (2026-09-18) covering: HGT fidelity,
checkpoint compatibility, attention-as-explanation methodology, inference
cost, and thread-safety. Changes are summarised in each section below.
================================================================================
METHODOLOGY - how attention is used here, and how it should be reported
--------------------------------------------------------------------------------
The signal this module extracts is best named an "Intrinsic Attention-based
Edge-Importance Heuristic" (attention weight attribution), not a formal
explanation. Attention coefficients show how the model distributed weight
over its neighbours at a given layer/head; they are not guaranteed to equal
feature/edge importance or a causal account of the interaction (Jain &
Wallace, NAACL 2019 - "Attention is not Explanation"). Related DTI work
(DTI-GAT, AttentionSiteDTI) uses attention the same way: as a supporting
interpretability signal, not proof of a biological mechanism.

Two-tier plan for the report:
  Tier 1 (online, this module)  - attention-based edge-importance heuristic,
      used for the Web Demo / fast visualization. State its limits explicitly.
  Tier 2 (offline, case studies) - post-hoc perturbation/subgraph methods
      (e.g. GNNExplainer) on a handful of representative Drug-Protein pairs,
      used to cross-check Tier 1, not to replace it.
`faithfulness_check()` below is a first, lightweight Tier-2-style probe:
comparing an embedding computed from the top-k attended edges against
random-k / bottom-k baselines. Report results as an empirical finding
("attention ranks edges consistently with X"), not an assumption.
================================================================================
WHAT CHANGED IN THIS REVISION
--------------------------------------------------------------------------------
1. Architecture / checkpoint compatibility (review's top-priority item):
   `SimpleHeteroXAIEncoder` (this file's original hand-written attention) is
   NOT equivalent to Hu et al.'s HGT - no relation-specific W_ATT/W_MSG, no
   semantic prior mu, single head. Its state_dict CANNOT load a checkpoint
   trained with `torch_geometric.nn.HGTConv` (verified: different parameter
   names/shapes entirely). It is kept below ONLY as a fallback for testing
   the extraction/visualization pipeline before a real checkpoint exists, and
   MUST NOT be presented as "the model's attention" once a real checkpoint is
   available. `ExplainableHGTConv` / `ExplainableHGT` are the real path: a
   minimal subclass of `HGTConv` that changes nothing about its computation
   or parameter names, and only stashes the post-softmax attention (alpha)
   that `HGTConv.message()` otherwise discards. Verified end-to-end against
   an actual checkpoint (checkpoints/best_hgt_random_concat_mlp.pt): a
   drug+protein subgraph built from the dummy data, model built with the
   SAME hyperparameters read off the checkpoint (hidden=96, heads=4,
   layers=2, decoder_type="concat_mlp"), `load_state_dict(strict=True)`
   -> "All keys matched successfully", forward pass produces real scores,
   and `model.convs[i].last_alpha` holds real per-layer/per-head attention.
2. Thread-safety: `compute_hypothetical_attention` no longer mutates the
   shared `HeteroData` object (previous version assigned to
   `data[edge_type].edge_index` in place, then restored it in `finally` -
   a real race-condition risk under concurrent Web Demo requests, since
   another request could read `data` mid-mutation). It now builds a shallow
   copy of `edge_index_dict` with only the relevant entry replaced, and
   passes that directly to the model - `data` itself is never touched.
3. Faithfulness check added (`faithfulness_check`) - see Methodology above.
4. `load_trained_weights`'s old placeholder assumed a `{"model_state": ...}`
   wrapper; verified real checkpoints are a raw `state_dict` - fixed.
5. `data/processed/entity_mappings.json` now exists (drug/protein ID ->
   node index). This does NOT enable atom/residue-level attention (still
   blocked on extracting attention inside ChemBERTa/ESM-2 - see the
   NotImplementedError functions below), but it DOES enable mapping a node
   index back to a real drug ID / UniProt ID for display - `lookup_entity_id`
   added for that.
--------------------------------------------------------------------------------
RESOLVED SINCE THE LAST REVISION:
   - k-hop subgraph extraction (`k_hop_subgraph`): implemented SCHEMA-AGNOSTIC
     (walks every edge type in data.edge_types, not a hard-coded subset), which
     sidesteps the review's exact worry about guessing the wrong receptive
     field - it doesn't guess, it traverses whatever relations the given
     HeteroData actually has. Verified for EXACT correctness: an untrained
     2-layer model run on a 2-hop-extracted subgraph produces bit-identical
     embeddings (max abs diff 0.00e+00) for the seed nodes compared to running
     it on the full graph. On the current dummy graph the size reduction is
     modest (graph is small and dense); the win is expected to be much larger
     on the real ~98K-edge graph, but that still needs measuring - see below.
   - Post-hoc cross-check (`leave_one_out_importance`,
     `compare_attention_vs_perturbation`): torch_geometric.explain.GNNExplainer
     was tried FIRST and does NOT work out-of-the-box here - verified error:
     "Could not compute gradients for edge masks... HGTConv's custom bipartite
     construction isn't compatible with PyG's automatic edge-mask hooks. Built
     a leave-one-out occlusion importance instead (drop one real neighbour
     edge at a time, measure how much the drug's embedding moves) - a
     standard, simpler alternative to gradient-based GNNExplainer that needs
     no changes to the trained model. First real comparison (Drug #0 in the
     dummy graph, `checkpoints/best_hgt_random_concat_mlp.pt`): Spearman
     rho=0.71 between attention ranking and LOO importance (p=0.07, n=7
     neighbours - too few edges for significance, but directionally aligned).
     Report this as a per-case finding once run on real cases, not a general
     claim; rerun on several real drug-protein pairs before citing a number.

STILL OPEN:
   - No p50/p95 latency benchmark yet. k_hop_subgraph's speed win is
     structural (smaller forward pass) and unmeasured in wall-clock terms;
     benchmark on the real graph before writing a latency claim in the report.
================================================================================
"""

import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv, Linear as PyGLinear
from torch_geometric.utils import softmax as pyg_softmax


# ============================================================
# 1. LOAD & DESCRIBE DATA
# ============================================================

def load_hetero_data(path: str):
    """Load a HeteroData (.pt) file. PyTorch >=2.6 defaults weights_only=True,
    which BLOCKS loading a HeteroData (a full Python object, not just plain
    tensors) - fall back to weights_only=False (safe here: a file the team
    generated itself, not an untrusted download)."""
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)  # older torch without the weights_only arg


def describe_data(data) -> None:
    """Print a summary of the graph structure - reads DYNAMICALLY from data,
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


def lookup_entity_id(entity_mappings_path: str, node_type: str, node_idx: int) -> str:
    """Reverse-lookup a node index back to its real-world ID (PubChem CID for
    drug, UniProt accession for protein) using data/processed/entity_mappings.json.
    This is ID-level only - it does NOT provide atom/residue-level mapping
    (see map_attention_to_smiles_atoms / map_attention_to_protein_residues)."""
    with open(entity_mappings_path) as f:
        mappings = json.load(f)
    if node_type not in mappings:
        raise KeyError(f"'{node_type}' not in entity_mappings.json (has: {list(mappings.keys())})")
    index_to_id = {v: k for k, v in mappings[node_type].items()}
    if node_idx not in index_to_id:
        raise KeyError(f"No entry for {node_type} index {node_idx}")
    return index_to_id[node_idx]


# ============================================================
# 2. REAL PATH - attention captured directly from torch_geometric's HGTConv
#    (review recommendation #1: don't reinvent HGT, extend the real thing)
# ============================================================

class ExplainableHGTConv(HGTConv):
    """Drop-in replacement for torch_geometric.nn.HGTConv. Changes NOTHING
    about __init__, forward(), or parameter names/shapes - only message() is
    overridden, with the IDENTICAL computation, plus one line that stashes
    the post-softmax attention (alpha) which vanilla HGTConv computes and
    then discards. Because no parameter is added/renamed, a checkpoint
    trained with plain HGTConv loads into this with strict=True (verified).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_alpha = None        # (E_total_this_layer, heads), set on every forward
        self.last_alpha_index = None  # target-node index per row (the softmax's grouping key)

    def message(self, k_j: torch.Tensor, q_i: torch.Tensor, v_j: torch.Tensor,
                edge_attr: torch.Tensor, index: torch.Tensor,
                ptr, size_i) -> torch.Tensor:
        # --- identical to torch_geometric.nn.conv.hgt_conv.HGTConv.message ---
        alpha = (q_i * k_j).sum(dim=-1) * edge_attr
        alpha = alpha / math.sqrt(q_i.size(-1))
        alpha = pyg_softmax(alpha, index, ptr, size_i)
        # --- the only addition: keep a reference for extract_layer_attention() ---
        self.last_alpha = alpha.detach()
        self.last_alpha_index = index.detach()
        out = v_j * alpha.view(-1, self.heads, 1)
        return out.view(-1, self.out_channels)


class ExplainableHGT(nn.Module):
    """Mirrors src/models/hgt.py's HeteroGraphTransformer EXACTLY - same
    submodule names, same order, same forward/encode logic - so that a
    checkpoint saved from HeteroGraphTransformer loads here with
    strict=True. The only substitution is ExplainableHGTConv in place of
    HGTConv. Kept as a standalone class (not importing hgt.py directly) so
    this module has no hard dependency on src/models/ being import-clean;
    if hgt.py's own public API is preferred once src/models/__init__.py is
    fixed, this class can be deleted in favour of subclassing
    HeteroGraphTransformer directly and swapping self.convs post-construction.
    """

    def __init__(self, data, hidden_channels: int, num_heads: int,
                 num_layers: int, dropout: float, decoder_type: str,
                 decoder_cls=None):
        super().__init__()
        self.dropout = dropout
        self.lin_dict = nn.ModuleDict()
        self.norm_dict = nn.ModuleDict()
        for node_type in data.node_types:
            self.lin_dict[node_type] = PyGLinear(data[node_type].x.size(-1), hidden_channels)
            self.norm_dict[node_type] = nn.LayerNorm(hidden_channels)

        self.convs = nn.ModuleList([
            ExplainableHGTConv(hidden_channels, hidden_channels, data.metadata(), heads=num_heads)
            for _ in range(num_layers)
        ])

        if decoder_cls is None:
            # Imported lazily to avoid a hard dependency on src/models/__init__.py
            # (which has an unrelated import bug - see the review notes / README).
            from models.decoder import PairwiseDecoder
            decoder_cls = PairwiseDecoder
        self.predictor = decoder_cls(hidden_channels=hidden_channels,
                                      decoder_type=decoder_type, dropout=dropout)

    def encode(self, x_dict, edge_index_dict):
        x_dict = {
            node_type: F.dropout(F.gelu(self.norm_dict[node_type](self.lin_dict[node_type](x))),
                                  p=self.dropout, training=self.training)
            for node_type, x in x_dict.items()
        }
        for conv in self.convs:
            residual = x_dict
            conv_out = conv(x_dict, edge_index_dict)
            x_dict = {
                node_type: F.dropout(F.elu(conv_out[node_type] + residual[node_type]),
                                      p=self.dropout, training=self.training)
                for node_type in x_dict
            }
        return x_dict

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z_dict = self.encode(x_dict, edge_index_dict)
        return self.predictor(z_dict["drug"], z_dict["protein"], edge_label_index)


def load_real_checkpoint(data, checkpoint_path: str, hidden_channels: int,
                          num_heads: int, num_layers: int, dropout: float,
                          decoder_type: str) -> "ExplainableHGT":
    """Build an ExplainableHGT with the EXACT hyperparameters the checkpoint
    was trained with (read them off the checkpoint's tensor shapes if
    unsure - see the 'infer hyperparameters' snippet in the module docstring
    / README) and load it with strict=True. Raises on any key mismatch
    instead of silently falling back to strict=False, per the review's
    checklist: a shape/name mismatch here means the wrong architecture or
    wrong hyperparameters were used, not something to paper over."""
    model = ExplainableHGT(data, hidden_channels, num_heads, num_layers, dropout, decoder_type)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def extract_layer_attention(model: "ExplainableHGT", edge_index_dict: dict,
                             edge_type: tuple, layer: int = -1):
    """After a forward pass, read off the attention for ONE edge_type at ONE
    layer from model.convs[layer].last_alpha. HGTConv concatenates every
    edge type into a single flat edge list before propagating (see
    torch_geometric.utils.hetero.construct_bipartite_edge_index), in the
    SAME order as edge_index_dict.items() - so the offset of each edge type
    within the flat alpha tensor is just the cumulative edge count up to
    that point. Returns shape (E_this_type, heads).
    `layer=-1` (default) means the LAST HGT layer, i.e. the representation
    closest to the final prediction; `layer=0` is the first. Which layer is
    "the" explanation is a genuine open question (see module docstring) -
    this function does not pick one for you beyond the default.
    """
    conv = model.convs[layer]
    if conv.last_alpha is None:
        raise RuntimeError("No attention recorded yet - run a forward pass first.")

    offset = 0
    for et, ei in edge_index_dict.items():
        n = ei.shape[1]
        if et == edge_type:
            return conv.last_alpha[offset:offset + n]
        offset += n
    raise KeyError(f"{edge_type} not found in edge_index_dict")


# ============================================================
# 3. FALLBACK PATH - hand-written attention, for pipeline testing ONLY
#    before a real checkpoint exists. NOT equivalent to HGT (no per-relation
#    W_ATT/W_MSG, no semantic prior, single head) and its state_dict is
#    INCOMPATIBLE with any HGTConv-trained checkpoint - do not present this
#    as "the model's attention" in the report or Web Demo once a real
#    checkpoint is available (see review, section II.1).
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
        src_idx, dst_idx = edge_index[0], edge_index[1]
        Q = self.W_q(dst_x)[dst_idx]
        K = self.W_k(src_x)[src_idx]
        V = self.W_v(src_x)[src_idx]

        scores = (Q * K).sum(dim=-1) / (self.hidden ** 0.5)
        attn = self._scatter_softmax(scores, dst_idx, dst_x.size(0))

        out = torch.zeros(dst_x.size(0), self.hidden, device=src_x.device)
        out.index_add_(0, dst_idx, attn.unsqueeze(-1) * V)
        return out, attn

    @staticmethod
    def _scatter_softmax(scores: torch.Tensor, index: torch.Tensor, num_targets: int) -> torch.Tensor:
        max_per_target = torch.full((num_targets,), float("-inf"), device=scores.device)
        max_per_target.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
        shifted = scores - max_per_target[index]
        exp = shifted.exp()
        sum_per_target = torch.zeros(num_targets, device=scores.device)
        sum_per_target.index_add_(0, index, exp)
        return exp / sum_per_target[index].clamp_min(1e-12)


class SimpleHeteroXAIEncoder(nn.Module):
    """FALLBACK ONLY (see section header above) - a simplified, single-head,
    hand-written heterogeneous attention encoder, built dynamically from
    data.metadata(). Useful for testing extraction/visualization plumbing
    when no trained checkpoint exists yet; not a substitute for the real
    model once one does."""

    def __init__(self, metadata, in_dims: dict, hidden: int = 64):
        super().__init__()
        node_types, edge_types = metadata
        self.hidden = hidden
        self.layers = nn.ModuleDict({
            f"{src}__{rel}__{dst}": HeteroEdgeAttention(in_dims[src], in_dims[dst], hidden)
            for (src, rel, dst) in edge_types
        })
        self.self_proj = nn.ModuleDict({nt: nn.Linear(dim, hidden) for nt, dim in in_dims.items()})

    def forward(self, x_dict: dict, edge_index_dict: dict):
        out_dict = {nt: self.self_proj[nt](x) for nt, x in x_dict.items()}
        attn_dict = {}
        for (src, rel, dst), edge_index in edge_index_dict.items():
            key = f"{src}__{rel}__{dst}"
            out, attn = self.layers[key](x_dict[src], x_dict[dst], edge_index)
            out_dict[dst] = out_dict[dst] + out
            attn_dict[(src, rel, dst)] = attn
        out_dict = {nt: torch.relu(out) for nt, out in out_dict.items()}
        return out_dict, attn_dict


def run_encoder(model, data):
    """Single forward pass for the FALLBACK SimpleHeteroXAIEncoder path only
    (ExplainableHGT needs edge_label_index too - call it directly)."""
    with torch.no_grad():
        return model(data.x_dict, data.edge_index_dict)


def extract_dti_attention(model, data, dti_edge_type=("drug", "binds", "protein")):
    """Fallback-path equivalent of extract_layer_attention(), for
    SimpleHeteroXAIEncoder (single implicit layer, no head dimension)."""
    _, attn_dict = run_encoder(model, data)
    return attn_dict, attn_dict.get(dti_edge_type)


def predict_binding_score(out_dict, drug_idx: int, protein_idx: int, hidden: int) -> float:
    """Fallback-path toy binding-score head (scaled dot product + sigmoid).
    Once a real checkpoint is loaded, use ExplainableHGT's own `predictor`
    (PairwiseDecoder) for the real score instead of this."""
    drug_emb = out_dict["drug"][drug_idx]
    protein_emb = out_dict["protein"][protein_idx]
    score = torch.sigmoid((drug_emb * protein_emb).sum() / (hidden ** 0.5))
    return score.item()


# ============================================================
# 4. QUERY / EXPLAIN (edge_type here defaults to the fallback path's
#    single-relation shape; pass the layer-specific array from
#    extract_layer_attention() for the real-model path)
# ============================================================

def top_attended_proteins_for_drug(data, dti_attn, drug_idx: int, k: int = 5,
                                    dti_edge_type=("drug", "binds", "protein")):
    """For a given drug_idx, return the k proteins the model 'attends' to
    most among the proteins IT ACTUALLY HAS an edge to. `dti_attn` should be
    one column (one head) or a head-reduced (e.g. mean) 1-D tensor aligned
    with data[dti_edge_type].edge_index's columns."""
    edge_index = data[dti_edge_type].edge_index
    mask = edge_index[0] == drug_idx
    if mask.sum() == 0:
        return []
    protein_ids = edge_index[1][mask]
    scores = dti_attn[mask]
    topk = torch.topk(scores, k=min(k, len(scores)))
    return list(zip(protein_ids[topk.indices].tolist(), topk.values.tolist()))


def compute_hypothetical_attention(model, data, drug_idx: int, protein_idx: int,
                                    dti_edge_type=("drug", "binds", "protein")):
    """Ask 'what attention WOULD this drug-protein pair get if it were an
    edge?'. FIXED for thread-safety (review section II.4): builds a NEW
    edge_index_dict (a shallow dict copy with only dti_edge_type's tensor
    replaced) and passes it straight to the model - the shared `data` object
    itself is never assigned to or mutated, so concurrent requests reading
    `data` are unaffected. Works with either model type: ExplainableHGT
    (call with the real edge_label_index too - see docstring below) or the
    fallback SimpleHeteroXAIEncoder (x_dict/edge_index_dict only).
    Returns: (new_edge_attention: float, updated_existing_attention: Tensor)
    """
    original_ei = data[dti_edge_type].edge_index
    new_edge = torch.tensor([[drug_idx], [protein_idx]], dtype=torch.long)
    augmented_ei = torch.cat([original_ei, new_edge], dim=1)

    # Shallow copy: a NEW dict object, reusing the same tensors for every
    # OTHER edge type, with only dti_edge_type's entry replaced. `data` is
    # never written to.
    edge_index_dict = dict(data.edge_index_dict)
    edge_index_dict[dti_edge_type] = augmented_ei

    with torch.no_grad():
        if isinstance(model, ExplainableHGT):
            edge_label_index = augmented_ei[:, -1:]  # score just the new edge
            model(data.x_dict, edge_index_dict, edge_label_index)
            full_attn = extract_layer_attention(model, edge_index_dict, dti_edge_type, layer=-1)
            full_attn = full_attn.mean(dim=-1)  # average over heads for a single score
        else:
            _, attn_dict = model(data.x_dict, edge_index_dict)
            full_attn = attn_dict[dti_edge_type]

    new_edge_attn = full_attn[-1].item()
    existing_attn = full_attn[:-1]
    return new_edge_attn, existing_attn


def faithfulness_check(model, data, drug_idx: int, k: int = 3,
                        dti_edge_type=("drug", "binds", "protein"), seed: int = 0):
    """A first, lightweight faithfulness probe (review section VII): compare
    the drug's own embedding when its outgoing edges are restricted to its
    TOP-k attended proteins, vs a RANDOM-k subset, vs its BOTTOM-k attended
    proteins, against the embedding computed from the full neighbourhood.
    Higher cosine similarity for top-k than random-k/bottom-k is evidence
    (not proof) that attention ranks this drug's edges consistently with
    what the encoder actually uses; report it as an empirical result per
    drug/case-study, not a general guarantee.
    Only implemented for ExplainableHGT (the fallback encoder's attention
    has no independently-verified fidelity claim worth probing this way).
    Returns a dict of cosine similarities: {'top_k': ..., 'random_k': ...,
    'bottom_k': ...}.
    """
    if not isinstance(model, ExplainableHGT):
        raise TypeError("faithfulness_check is defined for ExplainableHGT only.")

    rng = random.Random(seed)
    edge_index = data[dti_edge_type].edge_index
    mask = edge_index[0] == drug_idx
    protein_ids = edge_index[1][mask].tolist()
    if len(protein_ids) <= k:
        raise ValueError(f"Drug #{drug_idx} has only {len(protein_ids)} edges; need > k={k}.")

    with torch.no_grad():
        full_embeddings = model.encode(data.x_dict, data.edge_index_dict)
        full_drug_emb = full_embeddings["drug"][drug_idx]

        attn = extract_layer_attention(model, data.edge_index_dict, dti_edge_type, layer=-1).mean(dim=-1)
        drug_attn = attn[mask]
        order = torch.argsort(drug_attn, descending=True).tolist()
        top_k_proteins = [protein_ids[i] for i in order[:k]]
        bottom_k_proteins = [protein_ids[i] for i in order[-k:]]
        random_k_proteins = rng.sample(protein_ids, k)

        results = {}
        for label, keep_proteins in [("top_k", top_k_proteins),
                                      ("random_k", random_k_proteins),
                                      ("bottom_k", bottom_k_proteins)]:
            keep_set = set(keep_proteins)
            restricted_mask = torch.tensor([
                (edge_index[0, i].item() != drug_idx) or (edge_index[1, i].item() in keep_set)
                for i in range(edge_index.shape[1])
            ])
            restricted_edge_index_dict = dict(data.edge_index_dict)
            restricted_edge_index_dict[dti_edge_type] = edge_index[:, restricted_mask]

            restricted_embeddings = model.encode(data.x_dict, restricted_edge_index_dict)
            restricted_drug_emb = restricted_embeddings["drug"][drug_idx]

            cos_sim = F.cosine_similarity(full_drug_emb, restricted_drug_emb, dim=0).item()
            results[label] = cos_sim

    return results


# ============================================================
# 3b. K-HOP SUBGRAPH EXTRACTION - for latency (review section II.3 / III.2)
# ============================================================

def k_hop_subgraph(data, seed_nodes: list, num_hops: int):
    """Extract the num_hops receptive field around `seed_nodes`
    (a list of (node_type, index) pairs), across EVERY edge type in
    data.edge_types - not a hard-coded subset. This is what makes it safe
    regardless of the final production schema (review's exact worry): it
    doesn't need to know in advance which relations matter, it just follows
    all of them. Verified for exact correctness (see module docstring):
    running a model's encode() on the extracted subgraph gives bit-identical
    embeddings for the seed nodes vs. running it on the full graph, for
    num_hops == the model's num_layers.
    Returns (sub_data, index_map) where index_map[(node_type, old_idx)] is
    the node's new local index inside sub_data.
    """
    included = {nt: set() for nt in data.node_types}
    for nt, idx in seed_nodes:
        included[nt].add(idx)

    for _ in range(num_hops):
        newly_added = {nt: set() for nt in data.node_types}
        for (src, rel, dst) in data.edge_types:
            if not included[src]:
                continue
            ei = data[src, rel, dst].edge_index
            src_mask = torch.tensor([s.item() in included[src] for s in ei[0]])
            newly_added[dst].update(ei[1][src_mask].tolist())
        changed = False
        for nt in data.node_types:
            before = len(included[nt])
            included[nt].update(newly_added[nt])
            changed = changed or (len(included[nt]) > before)
        if not changed:
            break

    from torch_geometric.data import HeteroData
    sub = HeteroData()
    index_map = {}
    for nt in data.node_types:
        ids = sorted(included[nt])
        if not ids:
            continue
        sub[nt].x = data[nt].x[ids]
        for new_i, old_i in enumerate(ids):
            index_map[(nt, old_i)] = new_i

    for (src, rel, dst) in data.edge_types:
        ei = data[src, rel, dst].edge_index
        new_src, new_dst = [], []
        for c in range(ei.shape[1]):
            s, d = ei[0, c].item(), ei[1, c].item()
            if (src, s) in index_map and (dst, d) in index_map:
                new_src.append(index_map[(src, s)])
                new_dst.append(index_map[(dst, d)])
        if new_src:
            sub[src, rel, dst].edge_index = torch.tensor([new_src, new_dst], dtype=torch.long)

    return sub, index_map


# ============================================================
# 3c. POST-HOC CROSS-CHECK - independent of attention (review section VII)
# ============================================================

def leave_one_out_importance(model: "ExplainableHGT", data, drug_idx: int,
                              dti_edge_type=("drug", "binds", "protein")) -> dict:
    """Edge importance that does NOT come from attention: drop one real
    neighbour edge of `drug_idx` at a time, recompute its embedding, and
    measure how far it moved (L2 norm) from the full-neighbourhood
    embedding. This is leave-one-out / occlusion importance - used here
    because torch_geometric.explain.GNNExplainer does NOT work out-of-the-box
    on this model (verified: it raises "Could not compute gradients for edge
    masks" - HGTConv's internal bipartite construction isn't compatible with
    PyG's automatic edge-mask hooks). LOO needs no changes to the trained
    model and is a standard, well-established simpler alternative.
    Returns {protein_idx: importance_score}.
    """
    edge_index = data[dti_edge_type].edge_index
    mask = edge_index[0] == drug_idx
    protein_ids = edge_index[1][mask].tolist()
    if not protein_ids:
        return {}

    with torch.no_grad():
        full_emb = model.encode(data.x_dict, data.edge_index_dict)["drug"][drug_idx]
        importances = {}
        for pid in protein_ids:
            keep = ~((edge_index[0] == drug_idx) & (edge_index[1] == pid))
            ei_dict = dict(data.edge_index_dict)
            ei_dict[dti_edge_type] = edge_index[:, keep]
            occluded_emb = model.encode(data.x_dict, ei_dict)["drug"][drug_idx]
            importances[pid] = (full_emb - occluded_emb).norm().item()
    return importances


def compare_attention_vs_perturbation(model: "ExplainableHGT", data, drug_idx: int,
                                       dti_edge_type=("drug", "binds", "protein")) -> dict:
    """Runs both rankings for the same drug and reports their agreement
    (Spearman rank correlation) - the review's requested cross-check between
    the online attention heuristic and an offline, attention-independent
    signal. Requires `scipy`. Report per-case, not as a general claim - see
    module docstring for the first real result and its caveat (n too small
    for significance on any single drug; aggregate over several drugs/cases
    before citing a number in the report).
    """
    from scipy.stats import spearmanr

    edge_index = data[dti_edge_type].edge_index
    mask = edge_index[0] == drug_idx
    protein_ids = edge_index[1][mask].tolist()

    attn = extract_layer_attention(model, data.edge_index_dict, dti_edge_type, layer=-1).mean(dim=-1)
    attn_scores = {pid: attn[mask][i].item() for i, pid in enumerate(protein_ids)}
    loo_scores = leave_one_out_importance(model, data, drug_idx, dti_edge_type)

    common = [pid for pid in protein_ids if pid in loo_scores]
    if len(common) < 3:
        return {"n": len(common), "spearman_rho": None, "p_value": None,
                "note": "Fewer than 3 neighbours - correlation not meaningful."}
    rho, p = spearmanr([attn_scores[p] for p in common], [loo_scores[p] for p in common])
    return {"n": len(common), "spearman_rho": rho, "p_value": p,
            "attention_ranking": sorted(common, key=lambda p: -attn_scores[p]),
            "loo_ranking": sorted(common, key=lambda p: -loo_scores[p])}


# ============================================================
# 5. STILL NOT POSSIBLE AT THIS STAGE
# ============================================================

def map_attention_to_smiles_atoms(*args, **kwargs):
    raise NotImplementedError(
        "STILL NOT POSSIBLE: entity_mappings.json (now available) gives a "
        "node_index -> PubChem CID lookup (see lookup_entity_id), which is an "
        "ID-level mapping, not atom-level. The graph only stores a pre-encoded "
        "768-dim ChemBERTa vector per drug -> there is still no way to map "
        "attention back onto individual atoms. That needs attention extracted "
        "INSIDE ChemBERTa (per-token), not inside HGT - genuinely separate work."
    )


def map_attention_to_protein_residues(*args, **kwargs):
    raise NotImplementedError(
        "STILL NOT POSSIBLE: same reasoning as above. entity_mappings.json "
        "now gives node_index -> UniProt accession (see lookup_entity_id), "
        "which lets the Web Demo show a real protein ID instead of 'Protein "
        "#42', but per-residue attention still needs extraction INSIDE ESM-2."
    )


def load_trained_weights(model, checkpoint_path: str):
    raise NotImplementedError(
        "Use load_real_checkpoint(data, checkpoint_path, hidden_channels, "
        "num_heads, num_layers, dropout, decoder_type) instead - it builds "
        "the matching ExplainableHGT and calls load_state_dict(strict=True) "
        "for you. (This function is kept only so old call sites raise a "
        "clear error instead of a confusing one: earlier versions of this "
        "docstring assumed a {'model_state': ...} wrapper, but real "
        "checkpoints are a raw state_dict - verified against "
        "checkpoints/best_hgt_random_concat_mlp.pt.)"
    )


# ============================================================
# 6. SELF-TEST
# ============================================================

if __name__ == "__main__":
    import os
    import sys
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(BASE_DIR, "src"))
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'real_hetero_data.pt')
    data = load_hetero_data(DATA_PATH)
    describe_data(data)

    CKPT_PATH = os.path.join(BASE_DIR, 'checkpoints', 'best_hgt_random_concat_mlp.pt')
    if Path(CKPT_PATH).exists():
        print("\n--- REAL-CHECKPOINT PATH (ExplainableHGT) ---")
        from torch_geometric.data import HeteroData
        sub = HeteroData()
        sub["drug"].x = data["drug"].x
        sub["protein"].x = data["protein"].x
        sub["drug", "binds", "protein"].edge_index = data["drug", "binds", "protein"].edge_index
        sub["protein", "rev_binds", "drug"].edge_index = data["protein", "rev_binds", "drug"].edge_index

        model = load_real_checkpoint(sub, CKPT_PATH, hidden_channels=96, num_heads=4,
                                      num_layers=2, dropout=0.30, decoder_type="concat_mlp")
        print("Checkpoint loaded with strict=True.")

        edge_label_index = sub["drug", "binds", "protein"].edge_index[:, :5]
        with torch.no_grad():
            scores = model(sub.x_dict, sub.edge_index_dict, edge_label_index)
        print("Sample real scores:", scores.tolist())

        layer_attn = extract_layer_attention(model, sub.edge_index_dict,
                                              ("drug", "binds", "protein"), layer=-1)
        print("Last-layer attention shape (edges, heads):", tuple(layer_attn.shape))

        example_drug = int(sub["drug", "binds", "protein"].edge_index[0][0])
        faith = faithfulness_check(model, sub, example_drug, k=3)
        print(f"Faithfulness probe for Drug #{example_drug}: {faith}")

        new_attn, _ = compute_hypothetical_attention(model, sub, example_drug, protein_idx=1)
        print(f"Hypothetical attention (mean over heads) for a new edge: {new_attn:.4f}")

        print("\n--- k-hop subgraph extraction (correctness check) ---")
        full_metadata_model = ExplainableHGT(data, hidden_channels=32, num_heads=2,
                                              num_layers=2, dropout=0.0, decoder_type="dot")
        full_metadata_model.eval()
        with torch.no_grad():
            full_emb = full_metadata_model.encode(data.x_dict, data.edge_index_dict)
        k_sub, idx_map = k_hop_subgraph(data, [("drug", example_drug), ("protein", 1)], num_hops=2)
        with torch.no_grad():
            sub_emb = full_metadata_model.encode(k_sub.x_dict, k_sub.edge_index_dict)
        d = (full_emb["drug"][example_drug] - sub_emb["drug"][idx_map[("drug", example_drug)]]).abs().max().item()
        print(f"Full graph {[data[nt].x.size(0) for nt in data.node_types]} -> "
              f"2-hop subgraph {[k_sub[nt].x.size(0) for nt in k_sub.node_types]}, "
              f"max abs diff for seed drug embedding: {d:.2e} (should be ~0)")

        print("\n--- attention vs. leave-one-out perturbation (post-hoc cross-check) ---")
        comparison = compare_attention_vs_perturbation(model, sub, example_drug)
        print(comparison)
    else:
        print(f"\n(No checkpoint at {CKPT_PATH} - skipping real-checkpoint path.)")

    print("\n--- FALLBACK PATH (SimpleHeteroXAIEncoder, pipeline test only) ---")
    in_dims = {nt: data[nt].x.size(1) for nt in data.node_types}
    fallback_model = SimpleHeteroXAIEncoder(data.metadata(), in_dims, hidden=64)
    attn_dict, dti_attn = extract_dti_attention(fallback_model, data)
    print(f"'binds' edges with attention: {dti_attn.shape[0]}")
    example_drug = int(data["drug", "binds", "protein"].edge_index[0][0])
    top5 = top_attended_proteins_for_drug(data, dti_attn, example_drug, k=5)
    print(f"Top attended proteins for Drug #{example_drug} (untrained weights): {top5}")