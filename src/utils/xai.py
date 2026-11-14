"""Checkpoint-compatible HGT attention and local perturbation utilities.

Attention is an intrinsic, destination-normalized heuristic, not causal evidence
or atom/residue attribution. Scores come from the trained pairwise decoder.
Only load graph/checkpoint files produced by a trusted project pipeline.
"""

import importlib.util
import html
import hashlib
import json
import math
import random
import re
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear as PyGLinear
from torch_geometric.utils import softmax as pyg_softmax

DTI = ("drug", "binds", "protein")
REVERSE_DTI = ("protein", "rev_binds", "drug")


def load_hetero_data(path):
    """Load a trusted graph onto CPU with a useful missing-preprocessing error."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Graph not found: {path}. Run the project's preprocessing pipeline "
            "to create data/processed/real_hetero_data.pt or set DTI_DATA_PATH."
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, HeteroData):
        raise TypeError("Expected a torch_geometric.data.HeteroData graph.")
    data.validate(raise_on_error=True)
    for nt in data.node_types:
        x = data[nt].x
        if x is None or x.ndim != 2 or not x.is_floating_point():
            raise ValueError(f"{nt}.x must be a floating-point feature matrix.")
        if not torch.isfinite(x).all():
            raise ValueError(f"{nt}.x contains non-finite features.")
    if DTI not in data.edge_types:
        raise ValueError(f"The graph must contain {DTI}.")
    return data


def describe_data(data):
    for nt in data.node_types:
        print(f"{nt}: {tuple(data[nt].x.shape)} features")
    for et, ei in data.edge_index_dict.items():
        print(f"{et}: {ei.size(1)} edges")


def lookup_entity_id(entity_mappings_path, node_type, node_idx):
    with open(entity_mappings_path, encoding="utf-8") as stream:
        mappings = json.load(stream)
    mapping = mappings.get(node_type, mappings.get("target", {}) if node_type == "protein" else {})
    reverse = {int(index): str(identity) for identity, index in mapping.items()}
    if node_idx not in reverse:
        raise KeyError(f"No identity for {node_type} index {node_idx}.")
    return reverse[node_idx]


class ExplainableHGTConv(HGTConv):
    """Preserve HGT parameters/computation and capture per-head attention."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_alpha = None
        self.last_alpha_index = None
        self.last_edge_types = ()
        self.last_edge_indices = {}

    def forward(self, x_dict, edge_index_dict):
        # HGTConv constructs its bipartite edges in this dictionary's order.
        self.last_alpha = None
        self.last_edge_types = tuple(edge_index_dict)
        self.last_edge_indices = {et: ei.detach().clone() for et, ei in edge_index_dict.items()}
        return super().forward(x_dict, edge_index_dict)

    def message(self, k_j, q_i, v_j, edge_attr, index, ptr, size_i):
        alpha = (q_i * k_j).sum(dim=-1) * edge_attr
        alpha = pyg_softmax(alpha / math.sqrt(q_i.size(-1)), index, ptr, size_i)
        self.last_alpha = alpha.detach()
        self.last_alpha_index = index.detach()
        return (v_j * alpha.view(-1, self.heads, 1)).view(-1, self.out_channels)


class ExplainableHGT(nn.Module):
    """Mirror models/hgt.py without importing the broken models package facade."""

    def __init__(self, data, hidden_channels, num_heads, num_layers, dropout,
                 decoder_type, decoder_cls=None):
        super().__init__()
        self.dropout = dropout
        self.inference_lock = threading.RLock()
        self.lin_dict = nn.ModuleDict({
            nt: PyGLinear(data[nt].x.size(-1), hidden_channels) for nt in data.node_types
        })
        self.norm_dict = nn.ModuleDict({
            nt: nn.LayerNorm(hidden_channels) for nt in data.node_types
        })
        self.convs = nn.ModuleList([
            ExplainableHGTConv(hidden_channels, hidden_channels, data.metadata(), heads=num_heads)
            for _ in range(num_layers)
        ])
        if decoder_cls is None:
            # Load the existing decoder file without executing models/__init__.py.
            spec = importlib.util.spec_from_file_location(
                "_dti_xai_decoder", Path(__file__).parents[1] / "models" / "decoder.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            decoder_cls = module.PairwiseDecoder
        self.predictor = decoder_cls(hidden_channels=hidden_channels,
                                     decoder_type=decoder_type, dropout=dropout)

    def encode(self, x_dict, edge_index_dict):
        x_dict = {
            nt: F.dropout(F.gelu(self.norm_dict[nt](self.lin_dict[nt](x))),
                          p=self.dropout, training=self.training)
            for nt, x in x_dict.items() if nt in self.lin_dict
        }
        for conv in self.convs:
            residual = x_dict
            out = conv(x_dict, edge_index_dict)
            x_dict = {
                nt: F.dropout(F.elu(value + residual[nt]), p=self.dropout, training=self.training)
                for nt, value in out.items()
            }
        return x_dict

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z = self.encode(x_dict, edge_index_dict)
        return self.predictor(z["drug"], z["protein"], edge_label_index)


def _read_checkpoint_state(checkpoint_path):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    elif "model_state" in state:
        state = state["model_state"]
    return state


def align_data_to_checkpoint(data, checkpoint_path):
    """Select the checkpoint's trained node/relation schema without changing data."""
    state = _read_checkpoint_state(checkpoint_path)
    nodes = [key[len("lin_dict."):-len(".weight")] for key in state
             if key.startswith("lin_dict.") and key.endswith(".weight")]
    relations = [tuple(key.split(".p_rel.", 1)[1].split("__")) for key in state
                 if key.startswith("convs.0.p_rel.")]
    if not nodes or not relations or any(len(et) != 3 for et in relations):
        raise ValueError("Checkpoint does not contain the expected project HGT schema.")
    missing_nodes = [nt for nt in nodes if nt not in data.node_types]
    missing_edges = [et for et in relations if et not in data.edge_types]
    if missing_nodes or missing_edges:
        raise ValueError(
            f"Graph is missing checkpoint node types {missing_nodes} or relations {missing_edges}."
        )
    aligned = HeteroData()
    for nt in nodes:
        width = state[f"lin_dict.{nt}.weight"].size(1)
        if data[nt].x.size(1) != width:
            raise ValueError(
                f"{nt} features have width {data[nt].x.size(1)}, but the checkpoint requires {width}."
            )
        aligned[nt].x = data[nt].x
    # Preserve the checkpoint's relation order: packed relation weights use it.
    for et in relations:
        aligned[et].edge_index = data[et].edge_index
    aligned.validate(raise_on_error=True)
    return aligned


def load_real_checkpoint(data, checkpoint_path, hidden_channels=96, num_heads=4,
                         num_layers=2, dropout=0.40, decoder_type="concat_mlp"):
    """Load strictly after aligning the inference data with align_data_to_checkpoint."""
    model = ExplainableHGT(data, hidden_channels, num_heads, num_layers, dropout, decoder_type)
    return load_trained_weights(model, checkpoint_path)


def extract_layer_attention(model, edge_index_dict, edge_type, layer=-1):
    """Read attention only for the exact edge ordering used by the latest pass."""
    conv = model.convs[layer]
    if conv.last_alpha is None:
        raise RuntimeError("Run an encoder pass before reading attention.")
    if tuple(edge_index_dict) != conv.last_edge_types or any(
        not torch.equal(ei, conv.last_edge_indices[et]) for et, ei in edge_index_dict.items()
    ):
        raise ValueError("Attention is stale: edge context differs from the recorded forward pass.")
    offset = 0
    for et, ei in edge_index_dict.items():
        count = ei.size(1)
        if et == edge_type:
            return conv.last_alpha[offset:offset + count].clone()
        offset += count
    raise KeyError(edge_type)


def split_labeled_pairs(data, split_mode="random", seed=42, train_ratio=0.70, val_ratio=0.15):
    """Reproduce training splits with deduplicated labels and explicit held-out pairs."""
    if split_mode not in {"random", "cold_drug", "cold_protein"}:
        raise ValueError("Expected random, cold_drug or cold_protein split.")
    if not (0 < train_ratio < 1 and 0 <= val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("Invalid training/validation split ratios.")
    store = data[DTI]
    if "edge_label" not in store:
        raise ValueError("Labeled DTI edges are required.")
    ei, labels = store.edge_index, store.edge_label.view(-1)
    if labels.numel() != ei.size(1) or set(labels.tolist()) != {0, 1}:
        raise ValueError("DTI edges must have aligned binary labels with both classes present.")
    seen, keep = {}, []
    for i, pair in enumerate(map(tuple, ei.t().tolist())):
        label = int(labels[i])
        if pair in seen and seen[pair] != label:
            raise ValueError(f"Conflicting labels for pair {pair}.")
        if pair not in seen:
            seen[pair] = label
            keep.append(i)
    ei, labels = ei[:, keep], labels[keep]
    buckets = {name: [] for name in ("train", "val", "test")}

    def counts(n):
        nt, nv = max(1, int(train_ratio * n)), max(1, int(val_ratio * n))
        if nt + nv >= n:
            nv = max(1, n - nt - 1)
        if nt + nv >= n:
            nt = max(1, n - nv - 1)
        return nt, nv

    if split_mode == "random":
        generator = torch.Generator(device=ei.device).manual_seed(seed)
        for label in (1, 0):
            indices = torch.where(labels == label)[0]
            if len(indices) < 3:
                raise ValueError("At least three DTI examples per class are required.")
            indices = indices[torch.randperm(len(indices), generator=generator, device=ei.device)]
            nt, nv = counts(len(indices))
            for name, group in zip(buckets, (indices[:nt], indices[nt:nt + nv], indices[nt + nv:])):
                buckets[name].append(group)
    else:
        axis = 0 if split_mode == "cold_drug" else 1
        nodes = torch.unique(ei[axis]).cpu()
        if len(nodes) < 3:
            raise ValueError("Cold-start splitting requires at least three distinct nodes.")
        nodes = nodes[torch.randperm(len(nodes), generator=torch.Generator().manual_seed(seed))]
        nt, nv = counts(len(nodes))
        for name, group in zip(buckets, (nodes[:nt], nodes[nt:nt + nv], nodes[nt + nv:])):
            indices = torch.where(torch.isin(ei[axis], group.to(ei.device)))[0]
            buckets[name] = [indices[labels[indices] == label] for label in (1, 0)]
    result = {}
    for name, groups in buckets.items():
        indices = torch.cat(groups)
        if set(labels[indices].tolist()) != {0, 1}:
            raise ValueError(f"{name} split must contain both classes.")
        result[name] = {"edge_index": ei[:, indices], "labels": labels[indices].long()}
    return result


def build_inference_context(data, split_mode="random", seed=42, train_ratio=0.70,
                            val_ratio=0.15, graph_version="v1"):
    """Reconstruct training-positive message passing using the checkpoint split settings."""
    if split_mode not in {"random", "cold_drug", "cold_protein"}:
        raise ValueError("Expected random, cold_drug or cold_protein split.")
    if graph_version not in {"v1", "v2"}:
        raise ValueError("Expected v1 or v2 graph version.")
    if not (0 < train_ratio < 1 and 0 <= val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("Invalid training/validation split ratios.")
    splits = split_labeled_pairs(data, split_mode=split_mode, seed=seed,
                                 train_ratio=train_ratio, val_ratio=val_ratio)
    positive_train = splits["train"]["edge_index"][:, splits["train"]["labels"] == 1]
    from graph_builder import build_message_passing_graph
    edges = build_message_passing_graph(data=data, train_pos_dti=positive_train,
                                        graph_version=graph_version)
    context = HeteroData()
    for nt in data.node_types:
        context[nt].x = data[nt].x
    for et in data.edge_types:
        context[et].edge_index = edges.get(et, data[et].edge_index[:, :0])
    if REVERSE_DTI not in context.edge_types:
        raise ValueError("Training metadata must include the reverse DTI relation.")
    return context


def _validate_pair(data, drug_idx, protein_idx):
    for nt, value in (("drug", drug_idx), ("protein", protein_idx)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < data[nt].num_nodes:
            raise ValueError(f"Invalid {nt} index: {value}.")


@torch.no_grad()
def predict_pair(model, data, drug_idx, protein_idx):
    """Score a pair on the unchanged training context; return logit and sigmoid."""
    _validate_pair(data, drug_idx, protein_idx)
    with model.inference_lock:
        model.eval()
        pair = torch.tensor([[drug_idx], [protein_idx]], device=data["drug"].x.device)
        logit = model(data.x_dict, data.edge_index_dict, pair).item()
    return {"logit": logit, "prob": torch.sigmoid(torch.tensor(logit)).item()}


def top_attended_proteins_for_drug(data, dti_attn, drug_idx, k=5, dti_edge_type=DTI):
    """Rank outgoing edges; weights normalize at each destination, not per drug."""
    if k < 1 or dti_attn.ndim != 1 or len(dti_attn) != data[dti_edge_type].num_edges:
        raise ValueError("Provide positive k and one attention value per edge.")
    ei = data[dti_edge_type].edge_index
    mask = ei[0] == drug_idx
    scores, ids = dti_attn[mask], ei[1, mask]
    order = scores.argsort(descending=True)[:k]
    return list(zip(ids[order].tolist(), scores[order].tolist()))


@torch.no_grad()
def compute_hypothetical_attention(model, data, drug_idx, protein_idx, dti_edge_type=DTI):
    """Inspect a counterfactual edge, never use the augmented graph for scoring."""
    _validate_pair(data, drug_idx, protein_idx)
    with model.inference_lock:
        model.eval()
        edges = dict(data.edge_index_dict)
        ei = edges[dti_edge_type]
        matches = (ei[0] == drug_idx) & (ei[1] == protein_idx)
        existing = bool(matches.any())
        if not existing:
            pair = ei.new_tensor([[drug_idx], [protein_idx]])
            edges[dti_edge_type] = torch.cat([ei, pair], dim=1)
            if REVERSE_DTI in edges:
                edges[REVERSE_DTI] = torch.cat([edges[REVERSE_DTI], pair.flip(0)], dim=1)
        model.encode(data.x_dict, edges)
        weights = extract_layer_attention(model, edges, dti_edge_type).mean(-1)
        index = int(matches.nonzero()[0]) if existing else -1
        return weights[index].item(), weights if existing else weights[:-1]


def _restrict_neighbors(data, drug_idx, retained, dti_edge_type=DTI):
    """Remove every excluded pair in both directions, including duplicates."""
    edges = dict(data.edge_index_dict)
    ei = edges[dti_edge_type]
    retained = ei.new_tensor(list(retained))
    edges[dti_edge_type] = ei[:, (ei[0] != drug_idx) | torch.isin(ei[1], retained)]
    if REVERSE_DTI in edges:
        rev = edges[REVERSE_DTI]
        edges[REVERSE_DTI] = rev[:, (rev[1] != drug_idx) | torch.isin(rev[0], retained)]
    return edges


@torch.no_grad()
def faithfulness_check(model, data, drug_idx, k=3, dti_edge_type=DTI, seed=0, *,
                       protein_idx=None, anchor="drug"):
    """Check fixed-pair faithfulness, or legacy embedding preservation without a pair."""
    if protein_idx is not None:
        if dti_edge_type != DTI:
            raise ValueError("Fixed-pair faithfulness supports the project's DTI relation only.")
        return pair_faithfulness(model, data, drug_idx, protein_idx, anchor=anchor,
                                 k_values=(k,), seeds=tuple(seed + i for i in range(5)))
    with model.inference_lock:
        model.eval()
        full = model.encode(data.x_dict, data.edge_index_dict)["drug"][drug_idx]
        weights = extract_layer_attention(model, data.edge_index_dict, dti_edge_type).mean(-1)
        ranking = top_attended_proteins_for_drug(data, weights, drug_idx,
                                               k=max(1, len(weights)), dti_edge_type=dti_edge_type)
        ids = list(dict.fromkeys(pid for pid, _ in ranking))
        if k < 1 or len(ids) <= k:
            raise ValueError("Need more unique neighbors than positive k.")
        subsets = {"top_k": ids[:k], "random_k": random.Random(seed).sample(ids, k),
                   "bottom_k": ids[-k:]}
        return {name: F.cosine_similarity(
            full, model.encode(data.x_dict, _restrict_neighbors(data, drug_idx, selected,
                                                               dti_edge_type))["drug"][drug_idx], dim=0
        ).item() for name, selected in subsets.items()}


@torch.no_grad()
def leave_one_out_importance(model, data, drug_idx, dti_edge_type=DTI, protein_idx=None,
                             max_neighbors=20):
    """Paired-edge occlusion: embedding L2, or absolute queried logit change."""
    with model.inference_lock:
        model.eval()
        full = model.encode(data.x_dict, data.edge_index_dict)
        ei = data[dti_edge_type].edge_index
        ids = sorted(set(ei[1, ei[0] == drug_idx].tolist()))
        if max_neighbors is not None:
            if max_neighbors < 1:
                raise ValueError("max_neighbors must be positive or None.")
            ids = ids[:max_neighbors]
        pair = ei.new_tensor([[drug_idx], [protein_idx]]) if protein_idx is not None else None
        if protein_idx is not None:
            _validate_pair(data, drug_idx, protein_idx)
        base = model.predictor(full["drug"], full["protein"], pair) if pair is not None else full["drug"][drug_idx]
        all_ids = set(ei[1, ei[0] == drug_idx].tolist())
        result = {}
        for pid in ids:
            z = model.encode(data.x_dict, _restrict_neighbors(data, drug_idx, all_ids - {pid}, dti_edge_type))
            changed = model.predictor(z["drug"], z["protein"], pair) if pair is not None else z["drug"][drug_idx]
            result[pid] = (base - changed).norm().item()
        return result


@torch.no_grad()
def compare_attention_vs_perturbation(model, data, drug_idx, dti_edge_type=DTI,
                                     protein_idx=None, max_neighbors=20, *, anchor="drug"):
    """Report per-case Spearman agreement; undefined correlation becomes None."""
    from scipy.stats import spearmanr
    if protein_idx is not None:
        _validate_pair(data, drug_idx, protein_idx)
        if anchor not in {"drug", "protein"}:
            raise ValueError("anchor must be drug or protein.")
        if max_neighbors is not None and (isinstance(max_neighbors, bool) or not isinstance(max_neighbors, int) or max_neighbors < 1):
            raise ValueError("max_neighbors must be positive or None.")
        if dti_edge_type != DTI:
            raise ValueError("Fixed-pair comparison supports the project's DTI relation only.")
        relation = REVERSE_DTI if anchor == "drug" else DTI
        center = drug_idx if anchor == "drug" else protein_idx
        ei = data[relation].edge_index
        count = len(set(ei[0, ei[1] == center].tolist())) if max_neighbors is None else max_neighbors
        report = pair_faithfulness(model, data, drug_idx, protein_idx, anchor=anchor,
                                   k_values=(max(1, count),), seeds=(0,))
        loo = report["loo"]
        valid = report["spearman_rho"] is not None
        p = float(spearmanr([r["attention"] for r in loo],
                            [r["absolute_logit_change"] for r in loo]).pvalue) if valid else None
        return {"n": len(loo), "spearman_rho": report["spearman_rho"], "p_value": p,
                "importance_measure": "absolute_logit_change", "anchor": anchor,
                "attention_relation": report["attention_relation"], "note": report["loo_scope"] if loo else report["note"],
                "attention_scores": {r["neighbor_idx"]: r["attention"] for r in loo},
                "loo_scores": {r["neighbor_idx"]: r["absolute_logit_change"] for r in loo}}
    with model.inference_lock:
        model.eval()
        model.encode(data.x_dict, data.edge_index_dict)
        weights = extract_layer_attention(model, data.edge_index_dict, dti_edge_type).mean(-1)
        ei = data[dti_edge_type].edge_index
        scores = {}
        for pid, weight in zip(ei[1, ei[0] == drug_idx].tolist(), weights[ei[0] == drug_idx].tolist()):
            scores[pid] = scores.get(pid, 0.0) + weight
        loo = leave_one_out_importance(model, data, drug_idx, dti_edge_type, protein_idx, max_neighbors)
        ids = sorted(loo)
        a, b = [scores[p] for p in ids], [loo[p] for p in ids]
        valid = len(ids) >= 3 and len(set(a)) > 1 and len(set(b)) > 1
        rho, p = spearmanr(a, b) if valid else (None, None)
        return {"n": len(ids), "spearman_rho": float(rho) if rho is not None else None,
                "p_value": float(p) if p is not None else None,
                "importance_measure": "absolute_logit_change" if protein_idx is not None else "embedding_l2",
                "note": "Per-case heuristic comparison; no causal or statistical generalization.",
                "attention_scores": {pid: scores[pid] for pid in ids}, "loo_scores": loo}


@torch.no_grad()
def pair_faithfulness(model, data, drug_idx, protein_idx, *, anchor="drug",
                      k_values=(1, 3, 5), seeds=(0, 1, 2, 3, 4), layer=-1, head=None):
    """Measure fixed-pair logit changes after paired-edge retention or deletion."""
    _validate_pair(data, drug_idx, protein_idx)
    if anchor not in {"drug", "protein"}:
        raise ValueError("anchor must be drug or protein.")
    ks, seeds = list(k_values), list(seeds)
    if not ks or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("k_values must contain positive integers.")
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise ValueError("Provide integer random seeds.")
    relation = REVERSE_DTI if anchor == "drug" else DTI
    if relation not in data.edge_types or DTI not in data.edge_types or REVERSE_DTI not in data.edge_types:
        raise ValueError("Both forward and reverse DTI relations are required.")
    ei = data[DTI].edge_index
    rev = data[REVERSE_DTI].edge_index
    if set(map(tuple, ei.t().tolist())) != set(map(tuple, rev.flip(0).t().tolist())):
        raise ValueError("Forward and reverse DTI pairs must match before paired-edge perturbation.")
    device = data["drug"].x.device
    query = ei.new_tensor([[drug_idx], [protein_idx]])
    center = drug_idx if anchor == "drug" else protein_idx
    with model.inference_lock:
        model.eval()
        base_logit = model(data.x_dict, data.edge_index_dict, query).item()
        alpha = extract_layer_attention(model, data.edge_index_dict, relation, layer)
        if head is not None and (isinstance(head, bool) or not isinstance(head, int) or not 0 <= head < alpha.size(1)):
            raise ValueError("head must be None or an available head index.")
        weights = alpha.mean(-1) if head is None else alpha[:, head]
        incoming = data[relation].edge_index
        scores = {}
        for neighbor, weight in zip(incoming[0, incoming[1] == center].tolist(),
                                    weights[incoming[1] == center].tolist()):
            scores[neighbor] = scores.get(neighbor, 0.0) + weight
        ranked = sorted(scores, key=lambda neighbor: (-scores[neighbor], neighbor))
        result = {"drug_idx": drug_idx, "protein_idx": protein_idx, "anchor": anchor,
                  "attention_relation": relation, "layer": layer, "head": head,
                  "base_logit": base_logit, "n_neighbors": len(ranked),
                  "ranking": [{"neighbor_idx": n, "attention": scores[n]} for n in ranked],
                  "rows": [], "loo": [], "spearman_rho": None,
                  "status": "ok" if ranked else "no_training_neighbors",
                  "note": "Context-edge perturbations; no candidate edge is inserted. Signed drops can be negative."}
        if not ranked:
            return result

        def changed_logit(selected, operation):
            selected = torch.tensor(sorted(selected), dtype=torch.long, device=device)
            # Match each pair in both directions; auxiliary relations stay fixed.
            forward_incident = ei[0] == drug_idx if anchor == "drug" else ei[1] == protein_idx
            forward_neighbor = ei[1] if anchor == "drug" else ei[0]
            reverse_incident = rev[1] == drug_idx if anchor == "drug" else rev[0] == protein_idx
            reverse_neighbor = rev[0] if anchor == "drug" else rev[1]
            masks = []
            for incident, neighbors in ((forward_incident, forward_neighbor), (reverse_incident, reverse_neighbor)):
                chosen = incident & torch.isin(neighbors, selected)
                masks.append((~incident | chosen) if operation == "retain" else ~chosen)
            edges = dict(data.edge_index_dict)
            edges[DTI], edges[REVERSE_DTI] = ei[:, masks[0]], rev[:, masks[1]]
            return model(data.x_dict, edges, query).item()

        # Cache repeated subsets (e.g. k >= degree); retain every seed in the report.
        cache = {}
        for requested in sorted(set(ks)):
            k = min(requested, len(ranked))
            selections = [("top_k", None, ranked[:k]), ("bottom_k", None, ranked[-k:])]
            selections += [("random_k", seed, random.Random(seed).sample(sorted(ranked), k)) for seed in seeds]
            for strategy, seed, selected in selections:
                for operation in ("retain", "delete"):
                    key = (operation, tuple(sorted(selected)))
                    if key not in cache:
                        cache[key] = changed_logit(selected, operation)
                    logit = cache[key]
                    result["rows"].append({"strategy": strategy, "seed": seed, "operation": operation,
                                           "requested_k": requested, "effective_k": k,
                                           "selected_neighbors": sorted(selected), "logit": logit,
                                           "signed_logit_drop": base_logit - logit,
                                           "absolute_logit_change": abs(base_logit - logit)})
        # Use the same attention ranking, without truncating by arbitrary node ID.
        for neighbor in ranked[:max(ks)]:
            key = ("delete", (neighbor,))
            logit = cache.get(key)
            if logit is None:
                logit = changed_logit([neighbor], "delete")
            result["loo"].append({"neighbor_idx": neighbor, "attention": scores[neighbor],
                                  "signed_logit_drop": base_logit - logit,
                                  "absolute_logit_change": abs(base_logit - logit)})
        values = result["loo"]
        a = [row["attention"] for row in values]
        b = [row["absolute_logit_change"] for row in values]
        if len(values) >= 3 and len(set(a)) > 1 and len(set(b)) > 1:
            from scipy.stats import spearmanr
            rho = float(spearmanr(a, b).statistic)
            result["spearman_rho"] = rho if math.isfinite(rho) else None
        result["loo_scope"] = f"Top {min(max(ks), len(ranked))} neighbors by the selected attention; not all graph edges."
        return result


def attribution_stability(first, second, k=10):
    """Compare signed token scores on finite positions shared by two IG runs."""
    import numpy as np
    from scipy.stats import spearmanr
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("Provide equal one-dimensional arrays and a positive integer k.")
    valid = np.isfinite(a) & np.isfinite(b)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return {"n": 0, "top_k_overlap": None, "spearman_rho": None, "relative_l1_change": None}
    a, b = a[valid], b[valid]
    effective = min(k, len(ids))
    top_a = set(np.argsort(-np.abs(a), kind="stable")[:effective])
    top_b = set(np.argsort(-np.abs(b), kind="stable")[:effective])
    rho = float(spearmanr(a, b).statistic) if len(ids) >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0 else None
    zero = bool(np.abs(a).sum() == 0 or np.abs(b).sum() == 0)
    return {"n": len(ids), "effective_k": effective,
            "top_k_overlap": None if zero else len(top_a & top_b) / effective,
            "spearman_rho": rho if rho is not None and math.isfinite(rho) else None,
            "relative_l1_change": float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-12))}


def k_hop_subgraph(data, seed_nodes, num_hops):
    """Collect incoming dependencies of seed nodes and preserve the full schema."""
    if num_hops < 0:
        raise ValueError("num_hops must be non-negative.")
    included = {nt: torch.zeros(data[nt].num_nodes, dtype=torch.bool, device=data[nt].x.device)
                for nt in data.node_types}
    for nt, idx in seed_nodes:
        if nt not in included or not 0 <= idx < len(included[nt]):
            raise ValueError(f"Invalid seed {(nt, idx)}.")
        included[nt][idx] = True
    for _ in range(num_hops):
        expanded = {nt: mask.clone() for nt, mask in included.items()}
        for (src, _, dst), ei in data.edge_index_dict.items():
            expanded[src][ei[0, included[dst][ei[1]]]] = True
        included = expanded
    sub, mapping, reindex = HeteroData(), {}, {}
    for nt, mask in included.items():
        ids = mask.nonzero(as_tuple=True)[0]
        sub[nt].x = data[nt].x[ids]
        reindex[nt] = torch.full((len(mask),), -1, dtype=torch.long, device=mask.device)
        reindex[nt][ids] = torch.arange(len(ids), device=mask.device)
        mapping.update({(nt, old): new for new, old in enumerate(ids.tolist())})
    for et, ei in data.edge_index_dict.items():
        src, _, dst = et
        keep = included[src][ei[0]] & included[dst][ei[1]]
        sub[et].edge_index = torch.stack([reindex[src][ei[0, keep]], reindex[dst][ei[1, keep]]])
    return sub, mapping


@contextmanager
def _fixed_parameters(model):
    """Avoid parameter-gradient storage and restore flags even after failures."""
    states = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, required in states:
            parameter.requires_grad_(required)


@contextmanager
def _encoder_attention_capture(encoder):
    """Capture native weights with eager attention, restoring the fast backend."""
    config = getattr(encoder, "config", None)
    previous = getattr(config, "_attn_implementation", None)
    changed = previous is not None and previous != "eager" and hasattr(encoder, "set_attn_implementation")
    try:
        if changed:
            encoder.set_attn_implementation("eager")
        yield
    finally:
        if changed:
            encoder.set_attn_implementation(previous)


class TokenExplainer:
    """Explain fixed-pair logits through the original encoder and training context."""

    ENCODERS = {
        "drug": ("seyonec/ChemBERTa-zinc-base-v1", 512),
        "protein": ("facebook/esm2_t12_35M_UR50D", 1024),
    }

    def __init__(self, model, data, entity, *, encoder=None, tokenizer=None,
                 hf_name=None, max_length=None, cache_dir=None):
        if entity not in self.ENCODERS:
            raise ValueError("entity must be 'drug' or 'protein'.")
        default_name, default_length = self.ENCODERS[entity]
        self.entity, self.model, self.data = entity, model, data
        self.device = next(model.parameters()).device
        self.max_length = max_length if max_length is not None else default_length
        if not isinstance(self.max_length, int) or self.max_length < 3:
            raise ValueError("max_length must be an integer of at least three.")
        if (encoder is None) != (tokenizer is None):
            raise ValueError("Supply both encoder and tokenizer, or neither.")
        if encoder is None:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            name = hf_name or default_name
            tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, cache_dir=cache_dir)
            # Mean pooling uses last_hidden_state, not an unused/random pooler head.
            config = AutoConfig.from_pretrained(name, cache_dir=cache_dir)
            if config.model_type == "roberta" and "RobertaForMaskedLM" in (config.architectures or []):
                from safetensors import safe_open
                from safetensors.torch import load_file
                from transformers.utils.hub import cached_file

                # Restore every encoder tensor strictly, including safetensors tied aliases.
                path = cached_file(name, "model.safetensors", cache_dir=cache_dir)
                weights = load_file(path, device="cpu")
                with safe_open(path, framework="pt", device="cpu") as stream:
                    aliases = stream.metadata() or {}
                encoder = AutoModel.from_config(config, add_pooling_layer=False)
                encoder_state = {}
                for key in encoder.state_dict():
                    source = f"{encoder.base_model_prefix}.{key}"
                    source = source if source in weights else aliases.get(source, source)
                    if source not in weights:
                        raise ValueError(f"The encoder checkpoint is missing {key}.")
                    encoder_state[key] = weights[source]
                encoder.load_state_dict(encoder_state, strict=True)
            else:
                encoder = AutoModel.from_pretrained(
                    name, use_safetensors=True, cache_dir=cache_dir, add_pooling_layer=False,
                )
        self.tokenizer = tokenizer
        self.encoder = encoder.to(self.device).eval()
        self.encoder.requires_grad_(False)
        self.embedding = self.encoder.get_input_embeddings()

    def _pool(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        # The original extractor includes special tokens and excludes padding.
        return ((hidden * weights).sum(1) / weights.sum(1).clamp_min(1e-9))[0]

    @torch.no_grad()
    def residue_attention(self, sequence, protein_idx):
        """Mean incoming last-layer ESM attention over amino-acid queries/heads."""
        import numpy as np

        if self.entity != "protein":
            raise ValueError("Residue token attention requires the protein encoder.")
        sequence = "".join(str(sequence).split()).upper().rstrip("*")
        if not 10 <= len(sequence) <= 1024 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError("Expected a valid source protein sequence of 10–1024 residues.")
        if not 0 <= protein_idx < self.data["protein"].num_nodes:
            raise ValueError("Protein index is outside the graph.")
        tokens = self.tokenizer(
            sequence, return_tensors="pt", truncation=True, max_length=self.max_length,
            return_special_tokens_mask=True,
        )
        ids = tokens["input_ids"].to(self.device)
        mask = tokens["attention_mask"].to(self.device)
        content = (~tokens["special_tokens_mask"][0].bool() & mask[0].cpu().bool()).nonzero(as_tuple=True)[0]
        names = self.tokenizer.convert_ids_to_tokens(ids[0, content.to(self.device)].tolist())
        if "".join(names) != sequence[:len(content)]:
            raise ValueError("The encoder does not provide a one-token-per-residue mapping.")
        with self.model.inference_lock, _encoder_attention_capture(self.encoder):
            self.encoder.eval()
            output = self.encoder(input_ids=ids, attention_mask=mask, output_attentions=True)
            weights = mask.unsqueeze(-1).to(output.last_hidden_state.dtype)
            rebuilt = ((output.last_hidden_state * weights).sum(1) / weights.sum(1).clamp_min(1e-9))[0]
            stored = self.data["protein"].x[protein_idx].to(self.device)
            if not torch.allclose(rebuilt, stored, atol=1e-4, rtol=1e-3):
                raise ValueError("The source sequence/encoder features do not match this protein node.")
            if not output.attentions or output.attentions[-1] is None:
                raise ValueError("This encoder did not return attention matrices.")
            positions = content.to(self.device)
            attention = output.attentions[-1][0][:, positions][:, :, positions].mean(dim=(0, 1))
            attention = attention / attention.sum().clamp_min(1e-12)
        scores = np.full(len(sequence), np.nan)
        scores[:len(content)] = attention.cpu().numpy()
        return {"sequence": sequence, "residue_scores": scores, "method": "esm_attention",
                "layer": "last", "aggregation": "mean heads and content queries; normalized content keys"}

    def attribute(self, drug_idx, protein_idx, text, n_steps=128, *, need_offsets=False,
                  max_steps=None, atol=1e-3, rtol=0.05):
        """Compute IG with completeness diagnostics and optional bounded refinement."""
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")
        limit = n_steps if max_steps is None else max_steps
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < n_steps:
            raise ValueError("max_steps must be an integer at least n_steps.")
        if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
            raise ValueError("Completeness tolerances must be finite and non-negative.")
        history, previous = [], None
        steps = n_steps
        while True:
            result = self._attribute_once(drug_idx, protein_idx, text, steps, need_offsets=need_offsets)
            change = result["logit"] - result["baseline_logit"]
            residual = abs(result["delta"])
            finite = all(math.isfinite(v) for v in (change, residual)) and bool(torch.isfinite(torch.as_tensor(result["token_scores"])).all())
            passed = finite and residual <= atol + rtol * abs(change)
            stability = attribution_stability(previous, result["token_scores"]) if previous is not None else None
            relative = residual / abs(change) if abs(change) > 1e-12 else None
            history.append({"n_steps": steps, "absolute_residual": residual,
                            "relative_residual": relative, "completeness_passed": passed,
                            "stability_vs_previous": stability})
            if passed or steps >= limit or not finite:
                config = getattr(self.encoder, "config", None)
                result.update({"completeness_passed": passed, "relative_delta": relative,
                               "completeness_atol": atol, "completeness_rtol": rtol,
                               "convergence_status": "completeness_passed" if passed else
                                   "non_finite" if not finite else "step_limit_reached",
                               "convergence_history": history,
                               "quality_note": "Completeness is a numerical check; assess ranking stability separately.",
                               "entity": self.entity, "max_length": self.max_length,
                               "encoder_name": getattr(config, "_name_or_path", None),
                               "encoder_revision": getattr(config, "_commit_hash", None),
                               "tokenizer_name": getattr(self.tokenizer, "name_or_path", None),
                               "source_sha256": hashlib.sha256(text.encode()).hexdigest()})
                return result
            previous = result["token_scores"]
            steps = min(steps * 2, limit)

    def _attribute_once(self, drug_idx, protein_idx, text, n_steps, *, need_offsets=False):
        """Integrate token gradients through the encoder and fixed-pair HGT logit."""
        _validate_pair(self.data, drug_idx, protein_idx)
        from numpy.polynomial.legendre import leggauss
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")
        if not isinstance(text, str) or not text:
            raise ValueError("A non-empty source sequence is required.")
        if need_offsets and not getattr(self.tokenizer, "is_fast", False):
            raise ValueError("Atom mapping requires a fast tokenizer with exact character offsets.")
        encoded = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_length,
            return_special_tokens_mask=True, return_offsets_mapping=need_offsets,
        )
        ids = encoded["input_ids"].to(self.device)
        mask = encoded["attention_mask"].to(self.device)
        special = encoded["special_tokens_mask"][0].bool().to(self.device)
        offsets = encoded["offset_mapping"][0].tolist() if need_offsets else None
        context = self.data
        local_drug, local_protein = drug_idx, protein_idx
        if hasattr(self.model, "convs"):
            context, index_map = k_hop_subgraph(
                self.data, [("drug", drug_idx), ("protein", protein_idx)], len(self.model.convs)
            )
            local_drug = index_map[("drug", drug_idx)]
            local_protein = index_map[("protein", protein_idx)]
        node_idx = local_drug if self.entity == "drug" else local_protein
        pair = ids.new_tensor([[local_drug], [local_protein]])
        x_dict = {nt: x.detach().to(self.device) for nt, x in context.x_dict.items()}
        edges = {et: ei.to(self.device) for et, ei in context.edge_index_dict.items()}

        def score(vector):
            features = dict(x_dict)
            rows = features[self.entity].clone()
            rows[node_idx] = vector
            features[self.entity] = rows
            return self.model(features, edges, pair).reshape(())

        with self.model.inference_lock, torch.enable_grad(), _fixed_parameters(self.model):
            self.model.eval()
            self.encoder.eval()
            with torch.no_grad():
                rebuilt = self._pool(ids, mask)
                reference = x_dict[self.entity][node_idx]
                if rebuilt.shape != reference.shape or not torch.isfinite(rebuilt).all():
                    raise ValueError("Recreated encoder features have an invalid shape or values.")
                error = (rebuilt - reference).abs().max().item()
                if not torch.allclose(rebuilt, reference, atol=1e-4, rtol=1e-3):
                    raise ValueError(
                        f"Encoder features do not match the stored {self.entity} node "
                        f"(max absolute error {error:.6g}). Check the source text, node ID, "
                        "encoder revision, pooling, and truncation settings."
                    )
                reference_logit = self.model(x_dict, edges, pair).item()
                if context is not self.data:
                    full_x = {nt: x.to(self.device) for nt, x in self.data.x_dict.items()}
                    full_edges = {et: ei.to(self.device) for et, ei in self.data.edge_index_dict.items()}
                    full_logit = self.model(full_x, full_edges, ids.new_tensor([[drug_idx], [protein_idx]])).item()
                    if not math.isclose(reference_logit, full_logit, rel_tol=1e-5, abs_tol=1e-5):
                        raise ValueError("The local receptive field does not reproduce the full-graph logit.")
                    reference_logit = full_logit
                    del full_x, full_edges
                inputs = self.embedding(ids).detach()
                base_ids = ids.clone()
                pad = self.tokenizer.pad_token_id
                if pad is None:
                    raise ValueError("The encoder tokenizer must define a PAD token.")
                base_ids[0, ~special & mask[0].bool()] = pad
                baseline = self.embedding(base_ids).detach()
            difference = inputs - baseline
            gradient_sum = torch.zeros_like(inputs)
            hook_state = {}

            def replace_embeddings(_module, _args, _output):
                return hook_state["value"]

            handle = self.embedding.register_forward_hook(replace_embeddings)
            try:
                with torch.no_grad():
                    hook_state["value"] = baseline
                    baseline_logit = score(self._pool(ids, mask)).item()
                    hook_state["value"] = inputs
                    input_logit = score(self._pool(ids, mask)).item()
                nodes, weights = leggauss(n_steps)
                for fraction, weight in zip((nodes + 1) / 2, weights / 2):
                    value = (baseline + difference * float(fraction)).detach().requires_grad_(True)
                    hook_state["value"] = value
                    logit = score(self._pool(ids, mask))
                    gradient, = torch.autograd.grad(logit, value)
                    gradient_sum += gradient.detach() * float(weight)
                    hook_state.clear()
                    del logit, value, gradient
            finally:
                handle.remove()
            token_scores = (difference * gradient_sum).sum(-1)[0].detach().cpu()
        return {
            "token_scores": token_scores.numpy(),
            "tokens": self.tokenizer.convert_ids_to_tokens(ids[0].tolist()),
            "special_mask": special.cpu().tolist(), "offsets": offsets,
            "logit": input_logit, "prob": torch.sigmoid(torch.tensor(input_logit)).item(),
            "baseline_logit": baseline_logit,
            "delta": token_scores.sum().item() - (input_logit - baseline_logit),
            "reference_logit": reference_logit, "feature_max_abs_error": error,
            "n_steps": n_steps, "method": "integrated_gradients",
            "quadrature": "gauss_legendre",
            "baseline": "PAD content embeddings; special tokens and attention mask held fixed",
        }


def map_attention_to_smiles_atoms(explainer, drug_idx, protein_idx, smiles, n_steps=128, **ig_options):
    """Project canonical-SMILES token IG onto atoms by character overlap."""
    from rdkit import Chem
    import numpy as np

    if explainer.entity != "drug":
        raise ValueError("Use a TokenExplainer configured for entity='drug'.")
    mol = Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("A valid, non-empty SMILES string is required.")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    mol = Chem.MolFromSmiles(canonical)
    spans = [match.span() for match in re.finditer(r"\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops*]", canonical)]
    if len(spans) != mol.GetNumAtoms():
        raise ValueError("SMILES atom spans do not match RDKit atom ordering.")
    raw = explainer.attribute(drug_idx, protein_idx, canonical, n_steps, need_offsets=True, **ig_options)
    scores = np.zeros(len(spans), dtype=np.float64)
    covered = np.zeros(len(spans), dtype=bool)
    unassigned = 0.0
    assignments, character_counts = [], np.zeros(len(spans), dtype=np.int64)
    for token_index, ((start, end), special, value) in enumerate(zip(raw["offsets"], raw["special_mask"], raw["token_scores"])):
        if special or end <= start:
            continue
        if not 0 <= start < end <= len(canonical):
            raise ValueError("Tokenizer offsets fall outside the canonical SMILES.")
        overlaps = np.array([max(0, min(end, right) - max(start, left)) for left, right in spans])
        atom_ids = np.flatnonzero(overlaps).tolist()
        assignments.append({"token_index": token_index, "offset": [start, end],
                            "atom_indices": atom_ids, "multi_atom": len(atom_ids) > 1,
                            "contains_syntax": int(overlaps.sum()) < end - start})
        character_counts += overlaps
        if overlaps.sum():
            scores += float(value) * overlaps / overlaps.sum()
            covered |= overlaps > 0
        else:
            unassigned += float(value)
    scores[~covered] = np.nan
    return {
        "atom_scores": scores, "atom_symbols": [atom.GetSymbol() for atom in mol.GetAtoms()],
        "canonical_smiles": canonical, "mol": mol, "covered_mask": covered,
        "unassigned_mass": unassigned, "raw": raw,
        "logit": raw["logit"], "prob": raw["prob"], "delta": raw["delta"],
        "method": raw["method"],
        "mapping_method": "character_overlap_projection",
        "mapping_note": "Multi-atom token scores are shared by character overlap; not independent atom-level IG.",
        "token_atom_assignments": assignments,
        "multi_atom_token_count": sum(row["multi_atom"] for row in assignments),
        "coverage_fraction": float(covered.mean()),
        "fully_covered_mask": character_counts >= np.array([right - left for left, right in spans]),
        "projection_mass_error": float(np.nansum(scores) + unassigned - sum(raw["token_scores"])),
        "completeness_passed": raw["completeness_passed"],
        "convergence_status": raw["convergence_status"],
    }


def map_attention_to_protein_residues(explainer, drug_idx, protein_idx, sequence, n_steps=128, **ig_options):
    """Map ESM token IG one-to-one to residues; truncated residues receive NaN."""
    import numpy as np

    if explainer.entity != "protein":
        raise ValueError("Use a TokenExplainer configured for entity='protein'.")
    if not isinstance(sequence, str):
        raise ValueError("A protein sequence string is required.")
    sequence = "".join(sequence.split()).upper().rstrip("*")
    if not 10 <= len(sequence) <= 1024 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Expected 10–1024 standard amino acids, matching dataset.py preprocessing.")
    raw = explainer.attribute(drug_idx, protein_idx, sequence, n_steps, **ig_options)
    positions = [i for i, special in enumerate(raw["special_mask"]) if not special]
    kept = len(positions)
    if "".join(raw["tokens"][i] for i in positions) != sequence[:kept]:
        raise ValueError("The tokenizer does not give an exact one-token-per-residue mapping.")
    scores = np.full(len(sequence), np.nan, dtype=np.float64)
    scores[:kept] = raw["token_scores"][positions]
    return {
        "residue_scores": scores, "residues": list(sequence), "sequence": sequence,
        "truncated_from": kept if kept < len(sequence) else None,
        "covered_mask": np.arange(len(sequence)) < kept, "raw": raw,
        "logit": raw["logit"], "prob": raw["prob"], "delta": raw["delta"],
        "method": raw["method"],
        "coverage_fraction": float(kept / len(sequence)),
        "completeness_passed": raw["completeness_passed"],
        "convergence_status": raw["convergence_status"],
    }


def load_trained_weights(model, checkpoint_path):
    """Strictly load a raw state dict or a supported wrapped project checkpoint."""
    state = _read_checkpoint_state(checkpoint_path)
    # Relation order also determines packed k_rel/v_rel tensor semantics.
    expected = [key.split(".p_rel.", 1)[1] for key in state if key.startswith("convs.0.p_rel.")]
    actual = [key.split(".p_rel.", 1)[1] for key in model.state_dict()
              if key.startswith("convs.0.p_rel.")]
    if expected != actual:
        raise ValueError(
            f"HGT relation schema differs: checkpoint={expected}, model={actual}. "
            "Call align_data_to_checkpoint on the inference context before constructing the model."
        )
    with getattr(model, "inference_lock", nullcontext()):
        model.load_state_dict(state, strict=True)
        return model.eval()


def prepare_pdb_structure(pdb_text, *, require_ligand=True):
    """Parse one PDB model and keep distinct ligand instances and residue IDs."""
    if not isinstance(pdb_text, str) or len(pdb_text.encode("utf-8")) > 10 * 1024 * 1024:
        raise ValueError("Provide a PDB text file smaller than 10 MB.")
    selected, annotations = {}, []
    for line in pdb_text.splitlines():
        record = line[:6].strip()
        if record == "ENDMDL":
            break
        if record in {"HEADER", "TITLE", "HELIX", "SHEET", "CONECT"}:
            annotations.append(line)
        if record not in {"ATOM", "HETATM"}:
            continue
        try:
            serial = int(line[6:11])
            position = int(line[22:26])
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            occupancy = float(line[54:60].strip() or "0")
        except ValueError as error:
            raise ValueError("Invalid PDB atom serial, residue number, or coordinates.") from error
        if not all(math.isfinite(value) for value in xyz + [occupancy]):
            raise ValueError("PDB coordinates and occupancies must be finite.")
        name = line[12:16].strip()
        element = line[76:78].strip().upper() or name.lstrip("0123456789")[:1].upper()
        if element in {"H", "D"}:
            continue
        atom = {
            "serial": serial, "record": record, "name": name,
            "resname": line[17:20].strip(), "chain": line[21:22].strip(),
            "position": position, "icode": line[26:27].strip(), "xyz": xyz,
            "line": line[:16] + " " + line[17:],
        }
        key = (record, atom["chain"], position, atom["icode"], atom["resname"], name)
        alt = line[16:17].strip()
        priority = (occupancy, 2 if not alt else 1 if alt == "A" else 0)
        if key not in selected or priority > selected[key][0]:
            selected[key] = (priority, atom)
    atoms = [value[1] for value in selected.values()]
    if not any(atom["record"] == "ATOM" for atom in atoms):
        raise ValueError("No protein ATOM coordinates were found in the first PDB model.")
    ligands = {}
    for atom in atoms:
        if atom["record"] != "HETATM" or atom["resname"] in {"HOH", "WAT", "DOD"}:
            continue
        identity = json.dumps([atom["chain"], atom["position"], atom["icode"], atom["resname"]])
        if identity not in ligands:
            ligands[identity] = {
                "resname": atom["resname"], "chain": atom["chain"],
                "position": atom["position"], "icode": atom["icode"], "serials": [],
            }
        ligands[identity]["serials"].append(atom["serial"])
    if not ligands and require_ligand:
        raise ValueError("No non-water HETATM ligand was found. Use a protein–ligand complex PDB.")
    # Render exactly the same model/conformers used in the distance calculation.
    sanitized = "\n".join(annotations + [atom["line"] for atom in atoms] + ["END"])
    return {"atoms": atoms, "ligands": ligands, "pdb": sanitized}


def _structure_http_bytes(url, *, timeout=12):
    """Read bounded public structure data from the supported HTTPS providers."""
    from urllib.error import HTTPError, URLError
    from urllib.parse import urlparse
    from urllib.request import Request, urlopen

    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {
        "search.rcsb.org", "files.rcsb.org", "alphafold.ebi.ac.uk",
    }:
        raise ValueError("Structure URLs must use an approved RCSB/AlphaFold HTTPS endpoint.")
    try:
        with urlopen(Request(url, headers={"User-Agent": "DTI-Predictor/1.0"}), timeout=timeout) as response:
            content = response.read(10 * 1024 * 1024 + 1)
    except HTTPError as error:
        if error.code in {404, 410}:
            return b""
        raise ValueError(f"{parsed.hostname} returned HTTP {error.code}.") from error
    except (URLError, TimeoutError, OSError) as error:
        raise ValueError(f"Could not reach {parsed.hostname}. Check the network or upload a PDB file.") from error
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("The structure response exceeds the 10 MB viewer limit.")
    return content


def _atomic_structure_cache(path, content):
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def find_protein_structure(protein_id, sequence, *, cache_dir=None,
                            use_pdb=True, use_alphafold=True, timeout=30.0, max_pdb_candidates=2):
    """Resolve a matching experimental PDB chain, then a predicted AlphaFold chain."""
    from urllib.parse import urlencode
    import time

    if not 1 <= max_pdb_candidates <= 4 or not 1 <= timeout <= 60:
        raise ValueError("Use 1–4 PDB candidates and a 1–60 second lookup budget.")
    deadline = time.monotonic() + timeout

    def fetch(url):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("Structure lookup timed out; retry with cached data or upload a PDB.")
        return _structure_http_bytes(url, timeout=min(8, remaining))

    protein_id = str(protein_id).strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{6,10}(?:-[0-9]+)?", protein_id) or protein_id in {"NAN", "NONE"}:
        raise ValueError("Automatic lookup needs a valid UniProt accession. Use a manual PDB for other IDs.")
    sequence = "".join(str(sequence).split()).upper().rstrip("*")
    if not 10 <= len(sequence) <= 10000 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWYXUO"):
        raise ValueError("Automatic lookup requires a valid protein sequence of 10–10,000 residues.")
    if not use_pdb and not use_alphafold:
        raise ValueError("Enable at least one structure provider.")
    sequence_hash = hashlib.sha256(sequence.encode()).hexdigest()
    key = hashlib.sha256(f"{protein_id}|{sequence_hash}|{use_pdb}|{use_alphafold}".encode()).hexdigest()[:24]
    folder = Path(cache_dir) if cache_dir is not None else None
    index_path = folder / f"lookup_{key}.json" if folder is not None else None

    def validate(text, metadata):
        structure = prepare_pdb_structure(text, require_ligand=False)
        candidates = []
        for chain in sorted({atom["chain"] for atom in structure["atoms"] if atom["record"] == "ATOM"}):
            try:
                mapping = map_pdb_chain_to_sequence(structure, sequence, chain)
            except ValueError:
                continue
            matched = len(mapping["sequence_indices"])
            if matched >= min(30, len(sequence)):
                candidates.append((matched / len(sequence), mapping["identity"], chain))
        if not candidates:
            raise ValueError("No chain matches the selected protein's source sequence.")
        coverage, identity, chain = max(candidates, key=lambda candidate: candidate[:2])
        return dict(metadata, structure=structure, chain=chain, coverage=coverage,
                    identity=identity, protein_id=protein_id, sequence_sha256=sequence_hash)

    if index_path is not None and index_path.is_file():
        try:
            metadata = json.loads(index_path.read_text(encoding="utf-8"))
            filename = metadata["cache_file"]
            if (Path(filename).name == filename and metadata["protein_id"] == protein_id
                    and metadata["sequence_sha256"] == sequence_hash):
                return validate((folder / filename).read_text(encoding="utf-8"), metadata)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def candidate(url, provider, structure_id, predicted):
        filename = "structure_" + hashlib.sha256(url.encode()).hexdigest()[:24] + ".pdb"
        path = folder / filename if folder is not None else None
        metadata = {"provider": provider, "structure_id": structure_id, "source_url": url,
                    "predicted": predicted, "cache_file": filename}
        if path is not None and path.is_file():
            try:
                return validate(path.read_text(encoding="utf-8"), metadata)
            except (OSError, ValueError):
                pass
        content = fetch(url)
        if not content:
            return None
        text = content.decode("utf-8", errors="replace")
        result = validate(text, metadata)
        if path is not None:
            _atomic_structure_cache(path, text)
        return result

    def finish(result):
        if index_path is not None:
            metadata = {k: v for k, v in result.items() if k != "structure"}
            _atomic_structure_cache(index_path, json.dumps(metadata, indent=2))
        return result

    problems, partial = [], None
    if use_pdb:
        query = {
            "query": {"type": "group", "logical_operator": "and", "nodes": [
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                    "operator": "exact_match", "value": protein_id}},
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
                    "operator": "exact_match", "value": "UniProt"}},
            ]},
            "return_type": "entry", "request_options": {
                "paginate": {"start": 0, "rows": max_pdb_candidates}, "results_content_type": ["experimental"]},
        }
        try:
            content = fetch("https://search.rcsb.org/rcsbsearch/v2/query?" + urlencode({"json": json.dumps(query)}))
            response = json.loads(content) if content else {}
            if not isinstance(response, dict):
                raise ValueError("Unexpected PDB search response.")
            hits = response.get("result_set", [])
            for hit in hits[:max_pdb_candidates]:
                if not isinstance(hit, dict):
                    continue
                pdb_id = str(hit.get("identifier", "")).upper()
                if not re.fullmatch(r"[A-Z0-9]{4}", pdb_id):
                    continue
                try:
                    result = candidate(f"https://files.rcsb.org/download/{pdb_id}.pdb", "RCSB PDB", pdb_id, False)
                except (OSError, ValueError) as error:
                    problems.append(f"PDB {pdb_id}: {error}")
                    continue
                if result is not None:
                    if result["coverage"] >= 0.8:
                        return finish(result)
                    if partial is None or result["coverage"] > partial["coverage"]:
                        partial = result
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"PDB search: {error}")
    if use_alphafold:
        try:
            content = fetch(f"https://alphafold.ebi.ac.uk/api/prediction/{protein_id}")
            models = json.loads(content) if content else []
            if not isinstance(models, list):
                raise ValueError("Unexpected AlphaFold search response.")
            for model in models[:1]:
                if not isinstance(model, dict):
                    continue
                url = model.get("pdbUrl")
                if not url:
                    continue
                try:
                    result = candidate(url, "AlphaFold DB", str(model.get("entryId", protein_id)), True)
                except (OSError, ValueError) as error:
                    problems.append(f"AlphaFold: {error}")
                    continue
                if result is not None and (partial is None or result["coverage"] >= partial["coverage"]):
                    return finish(result)
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"AlphaFold search: {error}")
    if partial is not None:
        # A low-coverage fragment is worth showing once, but it must not be cached
        # as this protein's answer: a later attempt may still reach AlphaFold.
        return finish(partial) if partial["coverage"] >= 0.8 else partial
    detail = " ".join(problems[-2:]) if problems else "No matching coordinates were returned by PDB or AlphaFold."
    raise ValueError(f"No verified 3D structure found for {protein_id}. {detail} You can upload a matching PDB manually.")


def render_unscored_protein_3d(structure):
    """Show a protein-only PDB before scores are computed; no ligand is needed."""
    focus = [atom["serial"] for atom in structure["atoms"] if atom["record"] == "ATOM"]
    return _molecular_viewer_frame({
        "pdb": structure["pdb"], "ligand": [], "pocket": [], "labels": False,
        "mode": "structure", "residues": [], "focus": focus,
    })


def render_pdb_pocket_3d(structure, ligand_id, cutoff=4.5, show_labels=True, *, whole_complex=False):
    """Create a 3Dmol.js iframe and a geometric pocket table, as in Visual.ipynb."""
    import numpy as np

    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not 2 <= cutoff <= 8:
        raise ValueError("Pocket radius must be between 2 and 8 angstroms.")
    if ligand_id not in structure["ligands"]:
        raise ValueError("Select a ligand instance from the loaded structure.")
    ligand = structure["ligands"][ligand_id]
    serials = set(ligand["serials"])
    ligand_atoms = [atom for atom in structure["atoms"] if atom["serial"] in serials]
    protein_atoms = [atom for atom in structure["atoms"] if atom["record"] == "ATOM"]
    coordinates = np.array([atom["xyz"] for atom in protein_atoms])
    distances = np.full(len(protein_atoms), np.inf)
    for atom in ligand_atoms:
        distances = np.minimum(distances, np.linalg.norm(coordinates - atom["xyz"], axis=1))
    pocket_keys = {
        (atom["chain"], atom["position"], atom["icode"], atom["resname"])
        for atom, distance in zip(protein_atoms, distances) if distance <= cutoff
    }
    groups = {}
    for atom, distance in zip(protein_atoms, distances):
        key = (atom["chain"], atom["position"], atom["icode"], atom["resname"])
        if key not in pocket_keys:
            continue
        if key not in groups:
            groups[key] = {"atoms": [], "distance": float(distance)}
        groups[key]["atoms"].append(atom)
        groups[key]["distance"] = min(groups[key]["distance"], float(distance))
    pocket, rows = [], []
    for (chain, number, icode, resname), group in sorted(groups.items()):
        distance = group["distance"]
        color = "#e17055" if distance <= 3 else "#6c5ce7" if distance <= 4.5 else "#0984e3"
        center = next((atom["xyz"] for atom in group["atoms"] if atom["name"] == "CA"), None)
        if center is None:
            center = np.mean([atom["xyz"] for atom in group["atoms"]], axis=0).tolist()
        pocket.append({
            "serials": [atom["serial"] for atom in group["atoms"]], "color": color,
            "label": f"{resname}{number}{icode} · {chain or '-'}",
            "position": dict(zip(("x", "y", "z"), center)),
        })
        rows.append([chain or "—", resname, f"{number}{icode}", round(distance, 3)])
    payload = {
        "pdb": structure["pdb"], "ligand": ligand["serials"],
        "pocket": pocket, "labels": bool(show_labels),
        "mode": "distance", "residues": [],
        "whole_complex": bool(whole_complex),
    }
    if whole_complex:
        payload["focus"] = [atom["serial"] for atom in protein_atoms] + ligand["serials"]
    return {"html": _molecular_viewer_frame(payload), "rows": rows,
            "ligand": ligand, "residue_count": len(rows)}


def map_pdb_chain_to_sequence(structure, sequence, chain):
    """Map PDB residues to source positions; require 95% observed-chain agreement."""
    from difflib import SequenceMatcher

    codes = dict(zip(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
        "ARNDCQEGHILKMFPSTWYV",
    ))
    sequence = "".join(str(sequence).split()).upper().rstrip("*")
    residues = {}
    for atom in structure["atoms"]:
        if atom["record"] == "ATOM" and atom["chain"] == chain:
            key = (atom["position"], atom["icode"], atom["resname"])
            residues.setdefault(key, []).append(atom)
    if not residues:
        raise ValueError(f"Protein chain '{chain}' was not found in this structure.")
    keys = list(residues)
    observed = "".join(codes.get(key[2], "X") for key in keys)
    if len(observed) < 10:
        raise ValueError("At least ten observed residues are required to map a protein chain.")
    if observed in sequence and sequence.find(observed) != sequence.rfind(observed):
        raise ValueError("This chain maps to multiple repeated sequence regions; use a more specific structure.")
    matcher = SequenceMatcher(None, observed, sequence, autojunk=False)
    mapping = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            index = block.a + offset
            if observed[index] != "X":
                mapping[keys[index]] = block.b + offset
    identity = len(mapping) / len(keys)
    if identity < 0.95:
        raise ValueError(
            f"PDB chain {chain or '(blank)'} does not match the selected protein sequence "
            f"({identity:.1%} of observed residues match; at least 95% required). "
            "Choose the correct protein chain/PDB or source sequence."
        )
    return {"residues": residues, "sequence_indices": mapping, "identity": identity}


def render_residue_attribution_3d(structure, sequence, residue_scores, chain,
                                 protein_id="", drug_id="", pair_attention=None,
                                 attention_context="", score_type="ig"):
    """Color a protein cartoon with IG or encoder attention and hover values."""
    import numpy as np

    mapping = map_pdb_chain_to_sequence(structure, sequence, chain)
    if score_type not in {"ig", "esm_attention"}:
        raise ValueError("Unsupported residue score type.")
    if pair_attention is not None and (not math.isfinite(pair_attention) or not 0 <= pair_attention <= 1):
        raise ValueError("Pair attention must be a finite normalized weight between zero and one.")
    scores = np.asarray(residue_scores, dtype=float)
    clean_sequence = "".join(sequence.split()).upper().rstrip("*")
    if scores.ndim != 1 or len(scores) != len(clean_sequence) or np.isinf(scores).any():
        raise ValueError("Provide one finite or NaN attribution value per source residue.")
    if score_type == "esm_attention" and ((scores[np.isfinite(scores)] < 0).any() or (scores[np.isfinite(scores)] > 1).any()):
        raise ValueError("Encoder attention weights must lie between zero and one.")
    scale = float(np.max(np.abs(scores[np.isfinite(scores)]))) if np.isfinite(scores).any() else 0.0
    scale = scale or 1.0
    attention_low = float(np.min(scores[np.isfinite(scores)])) if np.isfinite(scores).any() else 0.0
    attention_high = float(np.max(scores[np.isfinite(scores)])) if np.isfinite(scores).any() else 0.0
    annotations, rows, focus = [], [], []
    for key, atoms in mapping["residues"].items():
        number, icode, resname = key
        source_index = mapping["sequence_indices"].get(key)
        value = float(scores[source_index]) if source_index is not None else float("nan")
        valid = math.isfinite(value)
        ratio = min(abs(value) / scale, 1.0) if valid else 0.0
        if score_type == "esm_attention" and valid:
            ratio = (value - attention_low) / (attention_high - attention_low) if attention_high > attention_low else 0.5
        neutral = (27, 131, 190) if score_type == "esm_attention" and valid else (226, 232, 240)
        target = (245, 185, 0) if value >= 0 else (27, 131, 190)
        rgb = [round(a + (b - a) * ratio) for a, b in zip(neutral, target)]
        color = "#" + "".join(f"{component:02x}" for component in rgb)
        description = f"Protein {protein_id} | Drug {drug_id}\n{resname}{number}{icode} | chain {chain or '-'}"
        if source_index is not None:
            description += f"\nSource sequence position: {source_index + 1}"
        score_label = "ESM-2 residue attention" if score_type == "esm_attention" else "Residue attribution (IG)"
        description += f"\n{score_label}: {value:.6g}" if valid else "\nResidue score unavailable (unmapped or encoder-truncated)"
        if pair_attention is not None:
            description += f"\nPair HGT attention: {pair_attention:.6g} ({attention_context})"
        serials = [atom["serial"] for atom in atoms]
        focus.extend(serials)
        annotations.append({
            "serials": serials, "color": color, "text": description,
            "label": f"{resname}{number}{icode} ({chain or '-'})",
            "center_serial": next((atom["serial"] for atom in atoms if atom["name"] == "CA"), serials[0]),
        })
        rows.append([chain or "—", resname, f"{number}{icode}",
                     source_index + 1 if source_index is not None else None, value if valid else None])
    count = sum(row[4] is not None for row in rows)
    if count == 0:
        raise ValueError("No structure residues have valid attribution values; check encoder truncation.")
    payload = {
        "pdb": structure["pdb"], "ligand": [], "pocket": [], "labels": False,
        "mode": "attribution", "residues": annotations, "focus": focus,
        "scored_count": count, "chain": chain, "score_type": score_type,
    }
    return {"html": _molecular_viewer_frame(payload), "rows": rows,
            "mapped_count": count, "observed_count": len(rows), "identity": mapping["identity"]}


def render_drug_3d(smiles, atom_scores=None, *, drug_id="", protein_id=""):
    """Generate a reproducible drug conformer with optional canonical-atom IG colors."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) else None
    if mol is None or not 1 <= mol.GetNumAtoms() <= 200:
        raise ValueError("Provide valid SMILES with 1–200 atoms for the drug 3D viewer.")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    mol = Chem.MolFromSmiles(canonical)
    scores = None if atom_scores is None else np.asarray(atom_scores, dtype=float)
    if scores is not None and (scores.ndim != 1 or len(scores) != mol.GetNumAtoms() or np.isinf(scores).any()):
        raise ValueError("Provide one finite or NaN IG score per canonical SMILES atom.")
    for index, atom in enumerate(mol.GetAtoms()):
        atom.SetIntProp("_xaiAtomIndex", index)
    geometry = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed, params.numThreads, params.maxIterations = 42, 1, 300
    if hasattr(params, "timeout"):
        params.timeout = 15
    embedded = AllChem.EmbedMolecule(geometry, params)
    if embedded < 0:
        params.useRandomCoords = True
        embedded = AllChem.EmbedMolecule(geometry, params)
    if embedded < 0:
        raise ValueError("Could not generate a 3D conformer for this molecule; try a smaller valid molecule.")
    optimization, converged = "embedding only", None
    if AllChem.MMFFHasAllMoleculeParams(geometry):
        optimization = "MMFF94"
        converged = AllChem.MMFFOptimizeMolecule(geometry, maxIters=200) == 0
    elif AllChem.UFFHasAllMoleculeParams(geometry):
        optimization = "UFF"
        converged = AllChem.UFFOptimizeMolecule(geometry, maxIters=200) == 0
    # Remove only added hydrogens; keep the original canonical atom order intact.
    geometry = Chem.RemoveHs(geometry)
    if (len(geometry.GetAtoms()) != mol.GetNumAtoms()
            or any(not atom.HasProp("_xaiAtomIndex") or atom.GetIntProp("_xaiAtomIndex") != index
                   for index, atom in enumerate(geometry.GetAtoms()))
            or not np.isfinite(geometry.GetConformer().GetPositions()).all()):
        raise ValueError("Conformer atom mapping or coordinates are invalid.")
    scale = float(np.max(np.abs(scores[np.isfinite(scores)]))) if scores is not None and np.isfinite(scores).any() else 1.0
    annotations, rows = [], []
    for index, atom in enumerate(mol.GetAtoms()):
        value = float(scores[index]) if scores is not None else float("nan")
        valid = math.isfinite(value)
        ratio = min(abs(value) / (scale or 1.0), 1.0) if valid else 0.0
        target = (245, 185, 0) if value >= 0 else (27, 131, 190)
        rgb = [round(a + (b - a) * ratio) for a, b in zip((226, 232, 240), target)]
        label = f"{atom.GetSymbol()}{index + 1}"
        text = f"Drug {drug_id or '(SMILES preview)'} | Protein {protein_id or '(not selected)'}\n{label} | canonical atom index: {index}"
        text += f"\nAtom attribution (IG projection): {value:.6g}" if valid else "\nIG not computed" if scores is None else "\nAttribution unavailable (uncovered or encoder-truncated)"
        annotations.append({"index": index, "label": label, "text": text,
                            "color": "#" + "".join(f"{component:02x}" for component in rgb)})
        rows.append([index, atom.GetSymbol(), value if valid else None])
    payload = {"mode": "drug", "sdf": Chem.MolToMolBlock(geometry), "pdb": "", "ligand": [],
               "pocket": [], "residues": [], "atoms": annotations, "scored": scores is not None,
               "scored_count": sum(row[2] is not None for row in rows)}
    return {"html": _molecular_viewer_frame(payload), "rows": rows, "canonical_smiles": canonical,
            "molblock": payload["sdf"], "atom_count": mol.GetNumAtoms(),
            "optimization": optimization, "optimization_converged": converged,
            "fragment_count": len(Chem.GetMolFrags(mol)),
            "note": "RDKit-generated conformer (ETKDGv3, seed 42); not an experimental structure or protein binding pose. Stereochemistry follows the project's non-isomeric canonical SMILES."}


def render_protein_drug_3d(structure, smiles, chain, *, drug_id="", protein_id="",
                           prefer_complex=True, ligand_id=None, cutoff=4.5):
    """Show a matching PDB ligand pose, or separate protein/drug conformers together."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    template = Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) else None
    if template is None or not 1 <= template.GetNumAtoms() <= 200:
        raise ValueError("Provide valid source drug SMILES with 1–200 atoms.")
    canonical = Chem.MolToSmiles(template, canonical=True, isomericSmiles=False)
    template = Chem.MolFromSmiles(canonical)
    protein_atoms = [atom for atom in structure["atoms"] if atom["record"] == "ATOM" and atom["chain"] == chain]
    if not protein_atoms:
        raise ValueError("The selected protein chain has no coordinates.")
    candidates = list(structure["ligands"])
    if ligand_id in candidates:
        candidates.remove(ligand_id)
        candidates.insert(0, ligand_id)
    if prefer_complex:
        for identity in candidates:
            ligand = structure["ligands"][identity]
            if len(ligand["serials"]) != template.GetNumAtoms():
                continue
            selected = set(ligand["serials"])
            atoms = [atom for atom in structure["atoms"] if atom["serial"] in selected]
            # Require a pocket near the selected protein chain, not a different assembly copy.
            xyz = np.asarray([atom["xyz"] for atom in protein_atoms])
            distance = min(float(np.linalg.norm(xyz - atom["xyz"], axis=1).min()) for atom in atoms)
            if distance > cutoff:
                continue
            pdb = "\n".join([atom["line"] for atom in atoms] + ["END"])
            try:
                candidate = Chem.MolFromPDBBlock(pdb, sanitize=False, removeHs=False, proximityBonding=True)
                if candidate is None:
                    continue
                candidate = AllChem.AssignBondOrdersFromTemplate(template, candidate)
                if Chem.MolToSmiles(candidate, canonical=True, isomericSmiles=False) != canonical:
                    continue
            except (ValueError, RuntimeError):
                continue
            pocket = render_pdb_pocket_3d(structure, identity, cutoff, show_labels=False, whole_complex=True)
            return dict(pocket, mode="matched_complex", canonical_smiles=canonical, ligand_id=identity,
                        note=f"Protein {protein_id}, chain {chain or '(blank)'}, with drug {drug_id}. "
                             f"PDB ligand {ligand['resname']} matches the drug's non-isomeric molecular graph. "
                             "Original PDB coordinates are preserved; this does not validate stereochemistry, protonation, affinity, or XAI scores.")

    drug = render_drug_3d(canonical, drug_id=drug_id, protein_id=protein_id)
    molecule = Chem.MolFromMolBlock(drug["molblock"], removeHs=False)
    coordinates = np.asarray([atom["xyz"] for atom in protein_atoms])
    conformer = molecule.GetConformer()
    drug_coordinates = conformer.GetPositions()
    # A visible spatial gap prevents the preview from implying a predicted contact pose.
    shift = (coordinates.min(0) + coordinates.max(0)) / 2 - drug_coordinates.mean(0)
    shift[0] = coordinates[:, 0].max() + 10.0 - drug_coordinates[:, 0].min()
    for index, position in enumerate(drug_coordinates + shift):
        conformer.SetAtomPosition(index, position.tolist())
    annotations = [{"index": atom.GetIdx(), "label": f"{atom.GetSymbol()}{atom.GetIdx()+1}",
                    "text": f"Drug {drug_id}\n{atom.GetSymbol()}{atom.GetIdx()+1} | canonical atom index: {atom.GetIdx()}\nGenerated conformer; no binding pose or IG score"}
                   for atom in molecule.GetAtoms()]
    payload = {"mode": "assembly", "pdb": structure["pdb"], "sdf": Chem.MolToMolBlock(molecule),
               "chain": chain, "drug_id": str(drug_id), "protein_id": str(protein_id),
               "atoms": annotations, "residues": [], "ligand": [], "pocket": []}
    return {"html": _molecular_viewer_frame(payload), "mode": "separate_conformers", "rows": [],
            "canonical_smiles": canonical, "ligand_id": None, "molblock": payload["sdf"],
            "note": f"Protein {protein_id} and drug {drug_id} share one viewer. "
                    "The generated drug conformer is placed 10 Å beyond the protein's bounding box for comparison. "
                    "This is not a bound complex or docking result. No matching ligand pose was used. "
                    "Other PDB ligands are hidden to avoid confusing them with the selected drug."}


def _molecular_viewer_frame(payload):
    """Share the frame implementation between geometric and model-score views."""
    # Protect both the script context and the enclosing srcdoc attribute.
    encoded = json.dumps(payload).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    initial_legend = (
        "Loading protein and drug together; separate conformers, not a binding pose." if payload["mode"] == "assembly" else
        "Drug conformer viewer. Loading atom styles and hover controls…" if payload["mode"] == "drug" else
        '<b>Ligand:</b> green sticks · <b>Protein:</b> gray cartoon<br>'
        '<b>Minimum heavy-atom distance:</b> <span style="color:#e17055">≤3 Å</span> · '
        '<span style="color:#6c5ce7">3–4.5 Å</span> · <span style="color:#0984e3">&gt;4.5 Å</span><br>'
        'Geometric contacts; colors do not represent HGT attribution or confirmed bond types.'
    )
    document = """<!doctype html><html><head><meta charset="utf-8">
<style>
body{margin:0;font:14px Arial,sans-serif;background:#fff;color:#334155}
#viewer{width:100%;height:540px;position:relative}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;padding:10px 12px;border-bottom:1px solid #e2e8f0}
button{padding:6px 12px;cursor:pointer;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc}
#status{padding:12px;color:#64748b}.legend{padding:8px 12px;line-height:1.8}
#tooltip{display:none;position:absolute;top:12px;left:12px;z-index:20;white-space:pre-line;
background:rgba(255,255,255,.95);border:1px solid #cbd5e1;border-radius:8px;padding:10px;
font-size:13px;line-height:1.5;pointer-events:none;max-width:90%}
</style></head><body>
<div class="toolbar"><button id="pocket">Pocket view</button><button id="whole">Whole structure</button>
<label id="residue-control" style="display:none">Residue <select id="residue-selector" aria-label="Inspect residue"></select></label>
<span>Drag to rotate · Scroll to zoom</span></div>
<div id="status">Loading molecular viewer…</div><div id="viewer"><div id="tooltip"></div></div>
<div id="legend" class="legend">__INITIAL_LEGEND__</div>
<script src="https://3dmol.org/build/3Dmol-min.js"
onerror="document.getElementById('status').textContent='Could not load 3Dmol.js. Check your internet connection and reload the structure.'"></script>
<script>
const data=__PAYLOAD__;
if(typeof $3Dmol!=='undefined'){
 try{
  const viewer=$3Dmol.createViewer(document.getElementById('viewer'),{backgroundColor:'white'});
  if(data.mode==='assembly'){
   viewer.addModel(data.pdb,'pdb');viewer.addModel(data.sdf,'sdf');
  }else viewer.addModel(data.sdf||data.pdb,data.sdf?'sdf':'pdb');
  viewer.setStyle({hetflag:false},{cartoon:{color:'lightgray'}});
  if(data.ligand.length) viewer.addStyle({serial:data.ligand},data.whole_complex?{stick:{colorscheme:'greenCarbon',radius:0.28},sphere:{colorscheme:'greenCarbon',scale:0.3}}:{stick:{colorscheme:'greenCarbon',radius:0.18}});
  if(data.whole_complex) document.getElementById('pocket').textContent='Fit complex';
  const lookup={};
  for(const residue of data.residues){
   for(const serial of residue.serials) lookup[serial]=residue;
  }
  if(data.mode==='attribution'){
   viewer.setStyle({hetflag:false},{cartoon:{colorfunc:atom=>lookup[atom.serial]?.color||'#d1d5db'}});
   // Small alpha-carbon spheres also provide a reliable hover target on ribbons.
   viewer.addStyle({atom:'CA',chain:data.chain},{sphere:{radius:0.3,colorfunc:atom=>lookup[atom.serial]?.color||'#d1d5db'}});
   const tooltip=document.getElementById('tooltip');
   const show=atom=>{
    const entry=lookup[atom.serial];
    tooltip.textContent=entry?entry.text:atom.resn+atom.resi+' | chain '+atom.chain+String.fromCharCode(10)+'Attribution unavailable';
    tooltip.style.display='block';
   };
   viewer.setHoverable({hetflag:false},true,show,()=>{tooltip.style.display='none'});
   viewer.setClickable({hetflag:false},true,show);
   const selector=document.getElementById('residue-selector');
   const placeholder=document.createElement('option');placeholder.value='';placeholder.textContent='Inspect a residue…';selector.appendChild(placeholder);
   data.residues.forEach((residue,index)=>{
    const option=document.createElement('option');option.value=String(index);option.textContent=residue.label;selector.appendChild(option);
   });
   selector.onchange=()=>{
    if(selector.value==='') return;
    const residue=data.residues[Number(selector.value)];
    viewer.zoomTo({serial:[residue.center_serial]});viewer.render();show({serial:residue.center_serial});
   };
   document.getElementById('residue-control').style.display='inline';
   document.getElementById('legend').innerHTML='<b>Residue attribution (Integrated Gradients)</b><br><span style="color:#1b83be">Blue: negative</span> · Gray: zero/unavailable · <span style="color:#b38600">Yellow: positive</span><br>Hover or click a residue for its name and raw score. Scores are relative to a PAD-embedding baseline, not HGT edge attention.';
   if(data.score_type==='esm_attention') document.getElementById('legend').innerHTML='<b>ESM-2 residue attention</b><br>Blue: lower weight · Yellow: higher weight · Gray: unavailable (color scale within this protein)<br>Mean incoming attention in the last ESM layer, normalized over retained amino-acid tokens. This signal is protein-specific, not drug-conditioned. Pair HGT attention is listed separately in each tooltip.';
   document.getElementById('pocket').textContent='Scored chain';
  }
  if(data.mode==='structure'){
   document.getElementById('legend').textContent='Protein structure loaded. Compute residue scores to enable score colors and hover values.';
   document.getElementById('pocket').textContent='Protein view';
  }
  if(data.mode==='drug'){
   const tooltip=document.getElementById('tooltip');
   const atoms=viewer.selectedAtoms({});
   if(atoms.length!==data.atoms.length) throw new Error('Conformer atom count differs from canonical atom mapping');
   atoms.forEach((atom,index)=>{atom.drugEntry=data.atoms[index]});
   const show=atom=>{tooltip.textContent=atom.drugEntry.text;tooltip.style.display='block'};
   const color=atom=>data.scored?atom.drugEntry.color:undefined;
   viewer.setStyle({},data.scored?{stick:{radius:0.18,colorfunc:color},sphere:{scale:0.28,colorfunc:color}}:{stick:{radius:0.18},sphere:{scale:0.28}});
   viewer.setHoverable({},true,show,()=>{tooltip.style.display='none'});
   viewer.setClickable({},true,show);
   const selector=document.getElementById('residue-selector');selector.setAttribute('aria-label','Inspect atom');
   const label=document.getElementById('residue-control');label.firstChild.textContent='Atom ';label.style.display='inline';
   const empty=document.createElement('option');empty.value='';empty.textContent='Inspect an atom…';selector.appendChild(empty);
   data.atoms.forEach((entry,index)=>{const option=document.createElement('option');option.value=String(index);option.textContent=entry.label;selector.appendChild(option)});
   selector.onchange=()=>{if(selector.value!==''){const atom=atoms[Number(selector.value)];viewer.zoomTo({index:atom.index});viewer.render();show(atom)}};
   document.getElementById('pocket').textContent='Fit molecule';
   document.getElementById('legend').textContent=data.scored?'Atom IG projection: blue = negative; yellow = positive; gray = zero/unavailable. Scores explain the pair logit relative to the PAD baseline, not HGT atom attention.':'Element colors; IG has not been computed. Hover or click an atom to inspect it.';
  }
  if(data.mode==='assembly'){
   viewer.setStyle({},{});
   viewer.setStyle({model:0,chain:data.chain,hetflag:false},{cartoon:{color:'#74b9cf'}});
   viewer.setStyle({model:1},{stick:{radius:0.22,colorscheme:'greenCarbon'},sphere:{scale:0.28,colorscheme:'greenCarbon'}});
   const tooltip=document.getElementById('tooltip');
   const atoms=viewer.selectedAtoms({model:1});
   if(atoms.length!==data.atoms.length) throw new Error('Drug conformer atom mapping differs');
   atoms.forEach((atom,index)=>{atom.drugEntry=data.atoms[index]});
   const show=atom=>{tooltip.textContent=atom.drugEntry?atom.drugEntry.text:'Protein '+data.protein_id+String.fromCharCode(10)+atom.resn+atom.resi+' | chain '+atom.chain+String.fromCharCode(10)+'No residue score in this comparison view';tooltip.style.display='block'};
   viewer.setHoverable({model:0,chain:data.chain,hetflag:false},true,show,()=>{tooltip.style.display='none'});
   viewer.setClickable({model:0,chain:data.chain,hetflag:false},true,show);
   viewer.setHoverable({model:1},true,show,()=>{tooltip.style.display='none'});
   viewer.setClickable({model:1},true,show);
   const selector=document.getElementById('residue-selector');selector.setAttribute('aria-label','Inspect drug atom');
   const label=document.getElementById('residue-control');label.firstChild.textContent='Drug atom ';label.style.display='inline';
   const empty=document.createElement('option');empty.value='';empty.textContent='Inspect drug atom…';selector.appendChild(empty);
   data.atoms.forEach((entry,index)=>{const option=document.createElement('option');option.value=String(index);option.textContent=entry.label;selector.appendChild(option)});
   selector.onchange=()=>{if(selector.value!==''){const atom=atoms[Number(selector.value)];viewer.zoomTo({model:1,index:atom.index});viewer.render();show(atom)}};
   for(const [text,selection] of [['Protein',{model:0,chain:data.chain,hetflag:false}],['Drug',{model:1}]]){
    const button=document.createElement('button');button.textContent=text;button.onclick=()=>{viewer.zoomTo(selection);viewer.render()};document.querySelector('.toolbar').appendChild(button);
   }
   document.getElementById('pocket').textContent='Fit both';
   document.getElementById('legend').textContent='Protein: blue cartoon. Selected drug: green sticks. Separate conformers placed alongside each other; NOT a binding pose or docking prediction. Other PDB ligands are hidden.';
  }
  for(const residue of data.pocket){
   viewer.addStyle({serial:residue.serials},{stick:{color:residue.color,radius:0.13}});
   if(data.labels) viewer.addLabel(residue.label,{
    position:residue.position,fontSize:11,fontColor:'#1e293b',backgroundColor:'white',backgroundOpacity:0.8
   });
  }
  const focus=data.focus||data.ligand.concat(data.pocket.flatMap(residue=>residue.serials));
  const focusSelection=data.mode==='assembly'?{or:[{model:0,chain:data.chain,hetflag:false},{model:1}]}:data.mode==='drug'?{}:{serial:focus};
  document.getElementById('pocket').onclick=()=>{viewer.zoomTo(focusSelection);viewer.render()};
  document.getElementById('whole').onclick=()=>{viewer.zoomTo();viewer.render()};
  viewer.zoomTo(focusSelection);viewer.render();
  document.getElementById('status').textContent=data.mode==='attribution'?data.scored_count+' scored residues · chain '+data.chain:data.mode==='structure'?'Protein structure · scores not yet computed':data.pocket.length+' pocket residues';
  if(data.mode==='drug') document.getElementById('status').textContent=data.atoms.length+' atoms · '+(data.scored?data.scored_count+' with IG scores':'conformer preview');
  if(data.mode==='assembly') document.getElementById('status').textContent='Protein '+data.protein_id+' + drug '+data.drug_id+' · separate conformers';
  window.addEventListener('resize',()=>{viewer.resize();viewer.render()});
 }catch(error){document.getElementById('status').textContent='Viewer error: '+error.message}
}
</script></body></html>""".replace("__PAYLOAD__", encoded).replace("__INITIAL_LEGEND__", initial_legend)
    title = "Protein and selected drug 3D" if payload["mode"] == "assembly" else "Drug atom attribution 3D" if payload["mode"] == "drug" else "Protein residue attribution 3D" if payload["mode"] == "attribution" else "Protein–ligand 3D pocket"
    frame = (
        f'<iframe title="{title}" sandbox="allow-scripts" '
        'style="width:100%;height:715px;border:1px solid #e2e8f0;border-radius:12px;" '
        f'srcdoc="{html.escape(document, quote=True)}"></iframe>'
    )
    return frame
