"""Interactive DTI demo backed by a trained HGT checkpoint.

Set DTI_DATA_PATH when the real graph is stored outside the repository. The
graph and checkpoint are loaded locally; no biomedical data is uploaded.
"""

import html
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from functools import lru_cache, wraps
from pathlib import Path

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# A handler that fails inside Gradio shows only a bare "Error" chip, and a server
# started behind a pipe loses its stderr, so failures used to vanish. Every
# unexpected failure is written here instead, keyed by a code shown to the user.
LOG_PATH = Path(os.environ.get("DTI_LOG_PATH", ROOT / "logs" / "app.log"))
LOGGER = logging.getLogger("dti.app")


def _configure_logging():
    LOGGER.setLevel(logging.INFO)
    if LOGGER.handlers:
        return
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    except OSError:
        # A read-only checkout still runs; it just keeps the log on the console.
        file_handler = None
    else:
        file_handler.setFormatter(formatter)
        LOGGER.addHandler(file_handler)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    LOGGER.addHandler(console)


_configure_logging()


def _short(value, limit=120):
    """Describe one handler argument without dumping a whole graph or structure."""
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001 - a broken __repr__ must not hide the real failure
        return f"<unprintable {type(value).__name__}>"
    return text if len(text) <= limit else text[:limit] + f"…({len(text)} chars)"


def guarded(label):
    """Log an unexpected handler failure with a code, and show that code to the user.

    gr.Error messages are written on purpose, so they pass through untouched.
    """
    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except gr.Error:
                raise
            except BaseException as error:
                code = uuid.uuid4().hex[:8]
                LOGGER.exception("handler %s failed [%s] args=%s", label, code,
                                 ", ".join(_short(argument) for argument in args))
                raise gr.Error(
                    f"{label} failed unexpectedly — error code {code}. "
                    f"Send this code along with {LOG_PATH.name}; the traceback is in it."
                ) from error
        return wrapper
    return decorate

from utils.xai import (  # noqa: E402
    DTI,
    TokenExplainer,
    align_data_to_checkpoint,
    build_inference_context,
    compute_hypothetical_attention,
    extract_layer_attention,
    load_hetero_data,
    load_real_checkpoint,
    map_attention_to_protein_residues,
    map_attention_to_smiles_atoms,
    predict_pair,
    prepare_pdb_structure,
    map_pdb_chain_to_sequence,
    render_pdb_pocket_3d,
    render_residue_attribution_3d,
    render_unscored_protein_3d,
    find_protein_structure,
    render_drug_3d,
    render_protein_drug_3d,
)
from utils.graph_viz import plot_graph_overview_3d, plot_node_subgraph_3d  # noqa: E402
from utils.molecular_sources import (  # noqa: E402
    load_name_index,
    protein_accession,
    resolve_drug_smiles,
    resolve_protein_sequence,
    search_drugs,
    search_local_names,
    search_proteins,
)


DATA_PATH = Path(os.environ.get("DTI_DATA_PATH", ROOT / "data/processed/real_hetero_data.pt"))
MAPPINGS_PATH = Path(os.environ.get("DTI_ENTITY_MAPPINGS", ROOT / "data/processed/entity_mappings.json"))
CHECKPOINT_PATH = Path(os.environ.get(
    "DTI_CHECKPOINT_PATH", ROOT / "checkpoints/best_hgt_cold_drug_bilinear.pt"
))
SPLIT_MODE = "cold_drug"
GRAPH_VERSION = os.environ.get("DTI_GRAPH_VERSION", "v1")
SEED = int(os.environ.get("DTI_SEED", "42"))


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} not found: {path}. Set the corresponding DTI_*_PATH environment variable."
        )


_require_file(DATA_PATH, "Heterogeneous graph")
_require_file(MAPPINGS_PATH, "Entity mapping")
_require_file(CHECKPOINT_PATH, "Trained HGT checkpoint")

CHECKPOINT_PACKAGE = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
CHECKPOINT_SPEC = CHECKPOINT_PACKAGE.get("spec", {}) if isinstance(CHECKPOINT_PACKAGE, dict) else {}
CHECKPOINT_DEFAULTS = CHECKPOINT_PACKAGE.get("model_defaults", {}) if isinstance(CHECKPOINT_PACKAGE, dict) else {}
HIDDEN_CHANNELS = int(os.environ.get(
    "DTI_HIDDEN_CHANNELS", str(CHECKPOINT_SPEC.get("hidden_channels", CHECKPOINT_DEFAULTS.get("hidden_channels", 96)))
))
NUM_HEADS = int(os.environ.get("DTI_NUM_HEADS", str(CHECKPOINT_SPEC.get("num_heads", 4))))
NUM_LAYERS = int(os.environ.get("DTI_NUM_LAYERS", str(CHECKPOINT_SPEC.get("num_layers", 2))))
DROPOUT = float(os.environ.get(
    "DTI_DROPOUT",
    str(CHECKPOINT_SPEC.get("dropout", CHECKPOINT_DEFAULTS.get("dropout", 0.4))),
))
DECODER_TYPE = os.environ.get(
    "DTI_DECODER", CHECKPOINT_SPEC.get("decoder_type", CHECKPOINT_DEFAULTS.get("decoder_type", "bilinear"))
)
DECISION_THRESHOLD = float(os.environ.get(
    "DTI_DECISION_THRESHOLD", str(CHECKPOINT_PACKAGE.get("threshold", 0.5)
                                    if isinstance(CHECKPOINT_PACKAGE, dict) else 0.5)
))

RAW_DATA = load_hetero_data(DATA_PATH)
INFERENCE_DATA = build_inference_context(
    RAW_DATA, split_mode=SPLIT_MODE, seed=SEED, graph_version=GRAPH_VERSION
)
INFERENCE_DATA = align_data_to_checkpoint(INFERENCE_DATA, CHECKPOINT_PATH)
MODEL = load_real_checkpoint(
    INFERENCE_DATA,
    CHECKPOINT_PATH,
    hidden_channels=HIDDEN_CHANNELS,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    decoder_type=DECODER_TYPE,
)

with MAPPINGS_PATH.open(encoding="utf-8") as stream:
    ENTITY_MAPPINGS = json.load(stream)


def _mapping_for(node_type: str):
    mapping = ENTITY_MAPPINGS.get(node_type)
    if mapping is None and node_type == "protein":
        mapping = ENTITY_MAPPINGS.get("target")
    if not isinstance(mapping, dict):
        raise ValueError(f"No '{node_type}' entity mapping is available in {MAPPINGS_PATH}.")
    return mapping


def _resolve_index(raw_id, node_type: str) -> int:
    text = str(raw_id or "").strip()
    if not text:
        raise ValueError(
            f"Choose a {node_type} first: search by name above, or paste "
            f"{'a PubChem CID' if node_type == 'drug' else 'a UniProt accession'}."
        )
    mapping = _mapping_for(node_type)
    if text in mapping:
        return int(mapping[text])
    # Drug IDs are stored as floating-point strings in some mapping exports.
    try:
        numeric_id = float(text)
        matches = [int(idx) for key, idx in mapping.items() if float(key) == numeric_id]
    except ValueError:
        matches = []
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"{text} is not one of the {len(mapping)} {node_type}s in the training graph, "
        "so it cannot be predicted or explained. 3D preview still works for it."
    )


def _external_id(node_type: str, node_idx: int) -> str:
    return next((str(key) for key, value in _mapping_for(node_type).items()
                 if int(value) == node_idx), f"index {node_idx}")


def _attention_snapshot():
    with MODEL.inference_lock:
        MODEL.eval()
        MODEL.encode(INFERENCE_DATA.x_dict, INFERENCE_DATA.edge_index_dict)
        return extract_layer_attention(MODEL, INFERENCE_DATA.edge_index_dict, DTI).mean(-1)


DTI_ATTENTION = _attention_snapshot()
N_DRUGS = INFERENCE_DATA["drug"].num_nodes
N_PROTEINS = INFERENCE_DATA["protein"].num_nodes


CHECKPOINT_SHA256 = hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()


def _protocol_v3_metrics(path, checkpoint_hash):
    with path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    for seed, result in report.get("runs", {}).get("S2", {}).get("HGT", {}).items():
        if result.get("meta", {}).get("checkpoint_sha256") == checkpoint_hash:
            metrics = result.get("test", {})
            return {
                "S2 · AUROC": metrics.get("auroc"),
                "S2 · AUPRC": metrics.get("auprc"),
                "S2 · F1 (validation threshold)": metrics.get("f1_at_val_thr"),
            }, f"Drug cold-start test · seed {seed} · exact checkpoint match · {path.name}"
    return {}, ""


# Each scenario is evaluated from its own trained checkpoint; the app itself only
# loads one of them for prediction. Reports are trusted only when their recorded
# SHA-256 still matches the checkpoint file they name.
SCENARIO_REPORTS = (
    ("Warm-start", "app_random_bilinear_test_metrics.json"),
    ("Drug Cold-start", "app_cold_drug_bilinear_test_metrics.json"),
    ("Target Cold-start", "app_cold_protein_bilinear_test_metrics.json"),
)


def _verified_report(path):
    """Return a report only when it names a checkpoint whose bytes still hash to it."""
    with path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    recorded = report.get("checkpoint_sha256")
    # Reports may be written on Windows; accept either separator.
    relative = str(report.get("checkpoint", "")).replace("\\", "/")
    if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        return None
    checkpoint = ROOT.joinpath(*Path(relative).parts)
    if not isinstance(recorded, str) or not checkpoint.is_file():
        return None
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != recorded:
        return None
    return report


def load_scenario_metrics():
    """Collect ROC-AUC and PR-AUC per evaluation scenario, verified per checkpoint."""
    cards, sources, missing = [], [], []
    for label, filename in SCENARIO_REPORTS:
        path = Path(ROOT / "data/processed" / filename)
        report = None
        if path.is_file():
            try:
                report = _verified_report(path)
            except (ValueError, KeyError, TypeError, OSError):
                report = None
        if report is None:
            missing.append(label)
            cards.extend([(f"ROC-AUC ({label})", None, False), (f"PR-AUC ({label})", None, False)])
            continue
        metrics = report.get("all_test_at_validation_threshold") or report.get("all_test_at_0_5") or {}
        loaded = report.get("checkpoint_sha256") == CHECKPOINT_SHA256
        cards.append((f"ROC-AUC ({label})", metrics.get("auroc"), loaded))
        cards.append((f"PR-AUC ({label})", metrics.get("auprc_average_precision"), loaded))
        sources.append(f"{label}: {metrics.get('n', '?')} held-out pairs "
                       f"({metrics.get('positive', '?')} positive) · {Path(report['checkpoint']).name}")
    if sources:
        note = ("Held-out test results, each from its own checkpoint (SHA-256 verified). "
                + " · ".join(sources)
                + " The scenario whose checkpoint this app loads for prediction is marked \"loaded\"; "
                "the others describe sibling checkpoints, each trained and tested on its own split.")
    else:
        note = "No verified evaluation report was found, so every card is blank."
    if missing:
        note += (f"\n\nNo verified report for: {', '.join(missing)}. A card stays blank rather than "
                 "showing a number this app cannot tie to the checkpoint that produced it. "
                 "Regenerate the reports from the checkpoints in this clone by running "
                 "`python src/evaluate_app_metrics.py`, then restart the app.")
    return cards, note


def load_model_metrics():
    """Show test metrics only when their report records this exact checkpoint."""
    path = Path(os.environ.get("DTI_METRICS_PATH", ROOT / "experiments/baselines/metrics_protocol_v3.json"))
    if path.is_file():
        try:
            metrics, source = _protocol_v3_metrics(path, CHECKPOINT_SHA256)
            if metrics:
                return [(name, value, True) for name, value in metrics.items()], source
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
    return load_scenario_metrics()


MODEL_METRICS, MODEL_METRICS_SOURCE = load_model_metrics()


def load_decision_threshold():
    """Prefer the validation-selected threshold recorded for this exact checkpoint."""
    if "DTI_DECISION_THRESHOLD" in os.environ or (isinstance(CHECKPOINT_PACKAGE, dict)
                                                  and "threshold" in CHECKPOINT_PACKAGE):
        return DECISION_THRESHOLD, "checkpoint/environment setting"
    for _, filename in SCENARIO_REPORTS:
        path = Path(ROOT / "data/processed" / filename)
        if not path.is_file():
            continue
        try:
            report = _verified_report(path)
            if report is None or report.get("checkpoint_sha256") != CHECKPOINT_SHA256:
                continue
            value = float(report["threshold_selected_on_validation"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if 0 < value < 1:
            return value, f"selected on validation · {path.name}"
    return DECISION_THRESHOLD, "default 0.5 (no verified report for this checkpoint)"


DECISION_THRESHOLD, DECISION_THRESHOLD_SOURCE = load_decision_threshold()
CUSTOM_CSS = """
.gradio-container { font-family: 'Inter', 'Segoe UI', sans-serif !important; }
.metric-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
.metric-card { background:#F8F9FA; border-radius:12px; padding:14px; text-align:center; border:1px solid #E9ECEF; }
.metric-value { font-size:22px; font-weight:700; color:#6C5CE7; }
.metric-label { font-size:12px; color:#636E72; margin-top:4px; }
.metric-card.is-loaded { border-color:#6C5CE7; box-shadow:0 0 0 1px #6C5CE7 inset; }
.metric-badge { display:inline-block; margin-top:6px; padding:1px 8px; border-radius:999px;
                font-size:10px; font-weight:600; letter-spacing:.04em; text-transform:uppercase;
                background:#6C5CE7; color:#fff; }
.metric-card.is-missing .metric-value { color:#B2BEC3; }
.result-card { padding:16px; border-radius:12px; color:white; background:linear-gradient(135deg,#6C5CE7,#A29BFE); }
.result-error { background:#FFEAA7; color:#2D3436; }
"""


def metric_card_html() -> str:
    cards = []
    for name, value, loaded in MODEL_METRICS:
        known = isinstance(value, (float, int)) and not isinstance(value, bool)
        classes = "metric-card" + (" is-loaded" if loaded and known else "" if known else " is-missing")
        badge = '<div class="metric-badge">loaded</div>' if loaded and known else ""
        cards.append(
            f'<div class="{classes}"><div class="metric-value">{f"{value:.3f}" if known else "—"}</div>'
            f'<div class="metric-label">{html.escape(name)}</div>{badge}</div>'
        )
    if not cards:
        return f"<p>{html.escape(MODEL_METRICS_SOURCE)}</p>"
    return (
        '<div class="metric-grid">' + "".join(cards) + "</div>"
        f"<p><small>{html.escape(MODEL_METRICS_SOURCE)}</small></p>"
    )


def predict(drug_id, protein_id):
    try:
        drug_idx = _resolve_index(drug_id, "drug")
        protein_idx = _resolve_index(protein_id, "protein")
        if drug_idx >= N_DRUGS or protein_idx >= N_PROTEINS:
            raise ValueError("The selected identifier is outside the loaded graph.")

        result = predict_pair(MODEL, INFERENCE_DATA, drug_idx, protein_idx)
        edge_index = INFERENCE_DATA[DTI].edge_index
        matches = (edge_index[0] == drug_idx) & (edge_index[1] == protein_idx)
        if matches.any():
            attention = DTI_ATTENTION[matches.nonzero(as_tuple=True)[0][0]].item()
            note = "This interaction is present in the reconstructed training context."
            figure = plot_node_subgraph_3d(INFERENCE_DATA, DTI_ATTENTION, drug_idx)
        else:
            attention, _ = compute_hypothetical_attention(MODEL, INFERENCE_DATA, drug_idx, protein_idx)
            note = "Candidate edge is evaluated separately and is not added to the prediction context."
            figure = plot_node_subgraph_3d(
                INFERENCE_DATA, DTI_ATTENTION, drug_idx,
                predicted_protein_idx=protein_idx, predicted_attn=attention,
            )
        label = "Above checkpoint threshold" if result["prob"] >= DECISION_THRESHOLD else "Below checkpoint threshold"
        drug_external = _external_id("drug", drug_idx)
        protein_external = _external_id("protein", protein_idx)
        drug_name = display_name(drug_external, "drug")
        protein_name = display_name(protein_external, "protein")
        drug_label = f"{drug_name} ({drug_external})" if drug_name else f"Drug ID {drug_external}"
        protein_label = f"{protein_name} ({protein_external})" if protein_name else f"Protein ID {protein_external}"
        body = (
            f"<div class='result-card'><h3>{label}</h3>"
            f"<p>Model probability: <b>{result['prob']:.4f}</b> · decision threshold: {DECISION_THRESHOLD:.4f} "
            f"({html.escape(DECISION_THRESHOLD_SOURCE)}) · logit: {result['logit']:.4f}</p>"
            f"<p>{html.escape(drug_label)} · {html.escape(protein_label)}</p>"
            f"<p>Mean last-layer attention: <b>{attention:.5f}</b></p><p>{note}</p>"
            "<small>Attention is a model-internal heuristic, not causal or biological evidence. "
            "The probability is the checkpoint output and may require calibration.</small></div>"
        )
        return body, figure
    except (TypeError, ValueError, KeyError) as error:
        return f"<div class='result-card result-error'>{html.escape(str(error))}</div>", None


@lru_cache(maxsize=2)
def _token_explainer(entity):
    try:
        cache = os.environ.get("DTI_ENCODER_CACHE", str(ROOT / "data/raw/hf_cache/hub"))
        local = ROOT / "data/raw/encoders" / entity
        name = os.environ.get(f"DTI_{entity.upper()}_ENCODER")
        if name is None and (local / "model.safetensors").is_file():
            name = str(local)
        return TokenExplainer(MODEL, INFERENCE_DATA, entity, cache_dir=cache, hf_name=name)
    except ImportError as error:
        raise gr.Error(
            "Encoder dependencies are missing or incompatible. Use the project's .venv "
            "or install compatible Transformers dependencies in the app environment. "
            f"Details: {error}"
        ) from error


@lru_cache(maxsize=128)
def _source_protein_sequence(protein_id):
    """Use the same first valid source row used to create this graph node."""
    from rdkit import Chem

    path = Path(os.environ.get("DTI_RAW_DATA_PATH", ROOT / "data/raw/dti_raw.csv"))
    if not path.is_file():
        raise ValueError("Enter the source protein sequence, or provide data/raw/dti_raw.csv.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            identity = str(row.get("Target_ID", "")).strip() or "NaN"
            if identity != protein_id:
                continue
            sequence = "".join(str(row.get("Target", "")).split()).upper().rstrip("*")
            if not 10 <= len(sequence) <= 1024 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
                continue
            if Chem.MolFromSmiles(str(row.get("Drug", "")).strip()) is not None:
                return sequence
    raise ValueError("No valid source sequence was found for the selected protein. Enter its original sequence.")


@lru_cache(maxsize=8)
def _protein_residue_scores(drug_idx, protein_idx, sequence, n_steps):
    return map_attention_to_protein_residues(
        _token_explainer("protein"), drug_idx, protein_idx, sequence, n_steps
    )


@lru_cache(maxsize=8)
def _protein_encoder_attention(protein_idx, sequence):
    return _token_explainer("protein").residue_attention(sequence, protein_idx)


def color_protein_structure(drug_id, protein_id, sequence, n_steps, state, chain, signal="ig"):
    if not state:
        raise gr.Error("Load the selected protein's PDB structure before computing residue scores.")
    try:
        drug_idx = _resolve_index(drug_id, "drug")
        protein_idx = _resolve_index(protein_id, "protein")
        actual_protein_id = _external_id("protein", protein_idx)
        sequence = (sequence or "").strip() or _source_protein_sequence(actual_protein_id)
        chain = str(chain or "").strip()
        overlay_key = {
            "drug": str(drug_id or "").strip(), "protein": str(protein_id or "").strip(),
            "chain": chain, "sequence": "".join(sequence.split()).upper().rstrip("*"),
        }
        # Fail a wrong structural mapping before loading an encoder or running IG.
        map_pdb_chain_to_sequence(state["structure"], sequence, chain)
        if signal == "esm_attention":
            result = _protein_encoder_attention(protein_idx, sequence)
        else:
            result = _protein_residue_scores(drug_idx, protein_idx, sequence, int(n_steps))
        edges = INFERENCE_DATA[DTI].edge_index
        existing = (edges[0] == drug_idx) & (edges[1] == protein_idx)
        if existing.any():
            pair_attention = DTI_ATTENTION[existing.nonzero(as_tuple=True)[0][0]].item()
            attention_context = "training context"
        else:
            pair_attention, _ = compute_hypothetical_attention(MODEL, INFERENCE_DATA, drug_idx, protein_idx)
            attention_context = "counterfactual edge"
        view = render_residue_attribution_3d(
            state["structure"], result["sequence"], result["residue_scores"], chain,
            actual_protein_id, _external_id("drug", drug_idx), pair_attention, attention_context,
            score_type=signal,
        )
        if signal == "esm_attention":
            note = (
                f"**ESM-2 residue attention** · Protein `{actual_protein_id}` · Chain `{chain or '(blank)'}`\n\n"
                f"{view['mapped_count']}/{view['observed_count']} observed residues have attention weights. "
                f"Sequence match: {view['identity']:.1%}.\n\n"
                f"**Pair HGT attention:** {pair_attention:.6g} ({attention_context}), shared by all residues.\n\n"
                "Hover or click the protein to see the residue name and its encoder attention. "
                "Blue is lower; yellow is higher. ESM attention describes the protein sequence "
                "and is independent of the selected drug. Use Integrated Gradients for pair-conditioned residue attribution."
            )
            note = _structure_source_note(state) + "\n\n" + note
            return view["html"], note, view["rows"], result["sequence"], overlay_key
        note = (
            f"**Residue attribution (IG)** · Drug `{_external_id('drug', drug_idx)}` · "
            f"Protein `{actual_protein_id}` · Chain `{chain or '(blank)'}`\n\n"
            f"{view['mapped_count']}/{view['observed_count']} observed residues have scores. "
            f"Sequence match: {view['identity']:.1%}. "
            f"Model probability: {result['prob']:.4f}. Completeness residual: {result['delta']:.4g}.\n\n"
            f"**Pair HGT attention:** {pair_attention:.6g} ({attention_context}). "
            "This pair-level weight is shared by all residues; the IG score varies by residue.\n\n"
            "Hover or click a residue to see its name, sequence position, and signed score. "
            "Blue is negative; yellow is positive. Unmapped/truncated residues are gray. "
            "The ligand pose is hidden in this protein-score view."
        )
        raw = result["raw"]
        relative = raw["relative_delta"]
        relative_text = f"{relative:.2%}" if relative is not None else "undefined (near-zero logit change)"
        note += f"\n\n**Integration check:** {raw['convergence_status']}; residual {raw['delta']:.4g}; relative error {relative_text}."
        if not raw["completeness_passed"]:
            note += " Increase integration steps and inspect convergence before interpreting individual residue scores."
        note = _structure_source_note(state) + "\n\n" + note
        return view["html"], note, view["rows"], result["sequence"], overlay_key
    except gr.Error:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


def color_encoder_attention(drug_id, protein_id, sequence, state, chain):
    return color_protein_structure(drug_id, protein_id, sequence, 0, state, chain, signal="esm_attention")


def _structure_source_note(state):
    source = f"**Structure:** {state['source']}"
    if "coverage" in state:
        source += f" · **Source sequence coverage:** {state['coverage']:.1%} · **Chain:** `{state['chain'] or '(blank)'}`"
    coverage = state.get("coverage")
    if isinstance(coverage, float) and coverage < 0.5:
        source += ("\n\n⚠️ This entry covers only part of the source sequence — it is a fragment, "
                   "not the whole protein. Search again to retry a full-length AlphaFold model, "
                   "or upload a matching PDB.")
    if state.get("predicted"):
        source += "\n\nAlphaFold predicted structure; not an experimentally measured complex or a predicted ligand binding pose."
    elif state.get("provider"):
        source += "\n\nExperimental PDB coordinates. A ligand in this entry is not automatically the selected drug."
    return source


def _ligand_options(structure):
    choices = [
        (f"{ligand['resname']} · chain {ligand['chain'] or '—'} · "
         f"residue {ligand['position']}{ligand['icode']} · {len(ligand['serials'])} heavy atoms", identity)
        for identity, ligand in structure["ligands"].items()
    ]
    selected = max(structure["ligands"], key=lambda identity: len(structure["ligands"][identity]["serials"]), default=None)
    return gr.update(choices=choices, value=selected, interactive=bool(choices))


_PREVIEW_STRUCTURE_FAILURES = {}
MOLECULAR_METADATA_CACHE = ROOT / "data/raw/molecular_metadata"


NAME_INDEX_PATH = Path(os.environ.get("DTI_NAME_INDEX", ROOT / "data/processed/entity_names.json"))
NAME_INDEX = load_name_index(NAME_INDEX_PATH)
NAME_INDEX_SIZE = {entity: len(NAME_INDEX.get(entity) or {}) for entity in ("drug", "protein")}


def _in_graph(identity, entity) -> bool:
    try:
        _resolve_index(identity, entity)
        return True
    except ValueError:
        return False


def display_name(identity, entity) -> str:
    """Return the offline display name for an ID, or an empty string."""
    text = str(identity or "").strip()
    if not text:
        return ""
    entry = (NAME_INDEX.get(entity) or {}).get(text.split(".")[0] if entity == "drug" else text.upper())
    return str(entry.get("name", "")) if isinstance(entry, dict) else ""


def _selection_note(identity, entity) -> str:
    """Describe a chosen identifier: its name and whether prediction is possible."""
    text = str(identity or "").strip()
    if not text:
        return ""
    name = display_name(text, entity)
    label = f"**{html.escape(name)}** (`{html.escape(text)}`)" if name else f"`{html.escape(text)}`"
    if _in_graph(text, entity):
        return f"✅ {label} — in the prediction graph: prediction, Integrated Gradients and 3D are available."
    return f"ℹ️ {label} — outside the training graph: **3D preview only**, no prediction or IG."


def _candidate_choices(entries, entity):
    """Build dropdown labels, listing graph-mapped entries first."""
    choices = []
    for entry in entries:
        identity = entry["id"]
        parts = [str(entry.get("name") or identity)]
        if entry.get("genes"):
            parts.append(str(entry["genes"]))
        if entry.get("organism"):
            parts.append(str(entry["organism"]))
        parts.append(identity)
        mapped = _in_graph(identity, entity)
        parts.append("✅ in prediction graph" if mapped else "3D preview only")
        choices.append((" · ".join(parts), identity))
    choices.sort(key=lambda item: "✅" not in item[0])
    return choices


@guarded("Drug search")
def find_drugs_by_name(name):
    """List compound candidates by name or CID, offline index first."""
    query = str(name or "").strip()
    if not query:
        return gr.update(choices=[], value=None), "Enter a drug name, brand name, or PubChem CID."
    local = search_local_names(NAME_INDEX, query, "drug", limit=20)
    problem = ""
    try:
        remote = search_drugs(query, cache_dir=MOLECULAR_METADATA_CACHE)
    except (ValueError, OSError) as error:
        remote, problem = [], str(error)
    merged, seen = [], set()
    for entry in local + remote:
        if entry["id"] not in seen:
            seen.add(entry["id"])
            merged.append(entry)
    choices = _candidate_choices(merged, "drug")
    if choices:
        note = f"{len(choices)} match(es). Choose one below; ✅ entries can be predicted and explained."
        if problem:
            note += f"\n\n_PubChem lookup unavailable, showing offline matches only: {html.escape(problem)}_"
    elif problem:
        note = (f"No offline match and PubChem is unavailable: {html.escape(problem)}\n\n"
                "You can still paste a PubChem CID into **Selected drug** directly.")
    else:
        note = "No match. Try the generic name (e.g. *imatinib*), a brand name, or a PubChem CID."
    return gr.update(choices=choices, value=None), note


@guarded("Protein search")
def find_proteins_by_name(name, organism):
    """Show names, species and graph availability before choosing a target."""
    query = str(name or "").strip()
    if not query:
        return gr.update(choices=[], value=None), "Enter a protein name or gene symbol."
    local = search_local_names(NAME_INDEX, query, "protein", organism=organism, limit=20)
    problem = ""
    try:
        remote = search_proteins(query, organism=organism, cache_dir=MOLECULAR_METADATA_CACHE)
    except (ValueError, OSError) as error:
        remote, problem = [], str(error)
    merged, seen = [], set()
    for entry in local + remote:
        if entry["id"] not in seen:
            seen.add(entry["id"])
            merged.append(entry)
    try:
        # A typed accession is always offerable: its 3D preview needs no provider search.
        accession = protein_accession(query)
    except ValueError:
        accession = ""
    if accession and accession not in seen:
        merged.append({"id": accession, "name": accession, "genes": "",
                       "organism": "", "source": "Entered accession"})
    choices = _candidate_choices(merged, "protein")
    if choices:
        note = ("Up to 20 matches. Choose the correct protein and species below; "
                "✅ entries can be predicted and explained.")
        if problem:
            note += f"\n\n_UniProt lookup unavailable, showing offline matches only: {html.escape(problem)}_"
    elif problem:
        note = (f"No offline match and UniProt is unavailable: {html.escape(problem)}\n\n"
                "You can still paste a UniProt accession into **Selected protein** directly.")
    else:
        note = "No matches. Try a protein name, gene symbol, or a different species filter."
    return gr.update(choices=choices, value=None), note


def _preview_identity(value, entity):
    """Use graph identifiers when mapped, retaining external IDs for previews."""
    text = str(value or "").strip()
    try:
        return _external_id(entity, _resolve_index(text, entity))
    except ValueError:
        return text


@lru_cache(maxsize=128)
def _preview_protein_source(protein_id):
    """Prefer training source sequences, then resolve an external UniProt entry."""
    identity = protein_accession(_preview_identity(protein_id, "protein"))
    try:
        return identity, _source_protein_sequence(identity), "Local training source"
    except ValueError:
        record = resolve_protein_sequence(identity, cache_dir=MOLECULAR_METADATA_CACHE)
        return record["id"], record["sequence"], record["source"]


@lru_cache(maxsize=128)
def _preview_drug_source(drug_id, smiles):
    """Resolve preview SMILES without requiring a graph node."""
    identity = _preview_identity(drug_id, "drug")
    if str(smiles or "").strip():
        return identity, str(smiles).strip(), "Entered SMILES"
    if not identity:
        raise ValueError("Enter a PubChem CID, compound name, or Drug 3D SMILES.")
    try:
        return identity, _source_drug_smiles(identity), "Local training source"
    except ValueError:
        record = resolve_drug_smiles(identity, cache_dir=MOLECULAR_METADATA_CACHE)
        return record["id"], record["smiles"], record["source"]


@lru_cache(maxsize=16)
def _preview_drug_view(smiles, drug_id, protein_id):
    """Reuse bounded conformer previews for repeated selections."""
    return render_drug_3d(smiles, drug_id=drug_id, protein_id=protein_id)


def _matching_structure_for_selection(protein_id, sequence, state=None):
    identity, sequence, sequence_source = _preview_protein_source(protein_id)
    signature = hashlib.sha256(sequence.encode()).hexdigest()
    if state and state.get("protein_id") == identity and state.get("sequence_sha256") == signature:
        return state, sequence
    key = (identity, signature)
    failure = _PREVIEW_STRUCTURE_FAILURES.get(key)
    if failure and time.monotonic() < failure[0]:
        raise ValueError(failure[1])
    try:
        result = find_protein_structure(identity, sequence, cache_dir=ROOT / "data/raw/structures")
    except (ValueError, OSError) as error:
        if len(_PREVIEW_STRUCTURE_FAILURES) >= 128:
            _PREVIEW_STRUCTURE_FAILURES.pop(next(iter(_PREVIEW_STRUCTURE_FAILURES)))
        _PREVIEW_STRUCTURE_FAILURES[key] = (time.monotonic() + 60, str(error))
        raise
    _PREVIEW_STRUCTURE_FAILURES.pop(key, None)
    result["sequence_source"] = sequence_source
    result["source"] = f"{result['provider']} {result['structure_id']}"
    return result, sequence


def find_structure_for_selection(protein_id, sequence):
    """Load a verified protein fold without assuming a ligand pose for the drug."""
    try:
        state, sequence = _matching_structure_for_selection(protein_id, sequence)
        return (
            state, _ligand_options(state["structure"]),
            state["structure_id"] if not state["predicted"] else "", state["chain"],
            render_unscored_protein_3d(state["structure"]), _structure_source_note(state), [],
            sequence, [], False, "",
        )
    except (OSError, ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


def _show_scores_with_lookup(drug_id, protein_id, sequence, n_steps, state, chain, automatic, signal):
    try:
        _resolve_index(drug_id, "drug")
        if automatic:
            state, sequence = _matching_structure_for_selection(protein_id, sequence, state)
            chain = state["chain"]
        result = color_protein_structure(drug_id, protein_id, sequence, n_steps, state, chain, signal=signal)
        pdb_id = state.get("structure_id", "") if not state.get("predicted") else ""
        return (*result, state, chain, pdb_id if automatic else gr.skip(),
                _ligand_options(state["structure"]), [])
    except gr.Error:
        raise
    except (OSError, ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


def show_encoder_attention(drug_id, protein_id, sequence, state, chain, automatic):
    return _show_scores_with_lookup(drug_id, protein_id, sequence, 0, state, chain, automatic, "esm_attention")


def show_pair_attribution(drug_id, protein_id, sequence, n_steps, state, chain, automatic):
    return _show_scores_with_lookup(drug_id, protein_id, sequence, n_steps, state, chain, automatic, "ig")


@guarded("Clearing the residue overlay")
def clear_residue_overlay(active, state, ligand_id, cutoff, show_labels,
                          drug_id, protein_id, chain, sequence):
    if not active:
        return (gr.skip(),) * 5
    current = {
        "drug": str(drug_id or "").strip(), "protein": str(protein_id or "").strip(),
        "chain": str(chain or "").strip(),
        "sequence": "".join(str(sequence or "").split()).upper().rstrip("*"),
    }
    if current == active:
        return (gr.skip(),) * 5
    if state:
        if ligand_id in state["structure"]["ligands"]:
            viewer, summary, _ = show_structure_pocket(state, ligand_id, cutoff, show_labels)
        else:
            viewer = render_unscored_protein_3d(state["structure"])
            summary = _structure_source_note(state)
    else:
        viewer, summary = "Load a structure to open the 3D viewer.", ""
    return viewer, summary, [], "Inputs changed. Recompute residue scores for the new pair.", False


@lru_cache(maxsize=128)
def _source_drug_smiles(drug_id):
    """Read the first valid source molecule used to build the selected drug node."""
    from rdkit import Chem

    path = Path(os.environ.get("DTI_RAW_DATA_PATH", ROOT / "data/raw/dti_raw.csv"))
    if not path.is_file():
        raise ValueError("Enter source SMILES, or provide data/raw/dti_raw.csv.")
    target = float(drug_id) if str(drug_id).replace(".", "", 1).isdigit() else str(drug_id)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            identity = str(row.get("Drug_ID", "")).strip()
            try:
                identity = float(identity) if isinstance(target, float) else identity
            except ValueError:
                continue
            if identity != target:
                continue
            sequence = "".join(str(row.get("Target", "")).split()).upper().rstrip("*")
            mol = Chem.MolFromSmiles(str(row.get("Drug", "")).strip())
            if mol is not None and 10 <= len(sequence) <= 1024 and set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
                return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    raise ValueError("No valid source molecule was found for this drug; enter its source SMILES.")


def show_drug_3d(drug_id, protein_id, smiles, n_steps=128, explain=False):
    """Preview a source drug conformer or color it using pair-conditioned atom IG."""
    try:
        drug_idx = _resolve_index(drug_id, "drug") if explain else None
        protein_idx = _resolve_index(protein_id, "protein") if explain else None
        identity, text, source = _preview_drug_source(drug_id, smiles)
        result = None
        attribution_error = None
        if explain:
            try:
                result = map_attention_to_smiles_atoms(_token_explainer("drug"), drug_idx, protein_idx, text, int(n_steps))
                text = result["canonical_smiles"]
            except ValueError as error:
                if "Encoder features do not match the stored" not in str(error):
                    raise
                attribution_error = str(error)
        view = (render_drug_3d(text, result["atom_scores"], drug_id=identity, protein_id=str(protein_id or "").strip())
                if result is not None else _preview_drug_view(text, identity, str(protein_id or "").strip()))
        note = f"**Molecule source:** {source} · **Drug:** `{html.escape(identity)}`\n\n{view['note']}\n\n**Canonical SMILES:** `{view['canonical_smiles']}`\n\n**Geometry:** {view['optimization']}"
        if view["optimization_converged"] is False:
            note += " (iteration limit reached; geometry is approximate)"
        if view["fragment_count"] > 1:
            note += ". Multiple disconnected fragments: their relative placement is arbitrary."
        if result is not None:
            note += (f"\n\n**Pair score:** {result['prob']:.4f} · **IG check:** {result['convergence_status']} "
                     f"· residual {result['delta']:.4g}\n\n{result['mapping_note']} "
                     f"Multi-atom tokens: {result['multi_atom_token_count']}; "
                     f"unassigned attribution: {result['unassigned_mass']:.4g}.")
            if not result["completeness_passed"]:
                note += " Increase integration steps before interpreting atom scores."
        elif attribution_error:
            note += ("\n\n**Atom IG unavailable — structure preview only.** The current encoder does not reproduce "
                     "the selected graph drug features. Use the original ChemBERTa weights/tokenizer and extraction "
                     "settings that created this graph. No attribution colors or values have been assigned.\n\n"
                     + attribution_error)
        else:
            note += "\n\nElement colors only. Choose **Explain drug atoms in 3D** to compute pair-conditioned IG."
        key = [str(drug_id or "").strip(), str(protein_id or "").strip(), view["canonical_smiles"]]
        return view["html"], note, view["rows"], view["canonical_smiles"], key
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        raise gr.Error(str(error)) from error


def explain_drug_3d(drug_id, protein_id, smiles, n_steps):
    """Compute atom IG for the selected pair and render the drug conformer."""
    return show_drug_3d(drug_id, protein_id, smiles, n_steps, explain=True)


def show_protein_and_drug(drug_id, protein_id, smiles, sequence, state, chain, automatic, prefer_complex, ligand_id):
    """Show independently resolved molecules, retaining a partial view on failure."""
    drug, protein, problems = None, None, []
    try:
        drug_name, source, drug_source = _preview_drug_source(drug_id, smiles)
        drug = _preview_drug_view(source, drug_name, str(protein_id or "").strip())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        problems.append("Drug: " + str(error))
    try:
        if automatic:
            state, sequence = _matching_structure_for_selection(protein_id, sequence, state)
            chain, protein_name = state["chain"], state["protein_id"]
        else:
            if not state:
                raise ValueError("Load a protein structure first, or enable automatic lookup.")
            if str(protein_id or "").strip():
                protein_name, sequence, _ = _preview_protein_source(protein_id)
                map_pdb_chain_to_sequence(state["structure"], sequence, chain)
            else:
                protein_name = "Uploaded protein"
        protein = render_unscored_protein_3d(state["structure"])
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        problems.append("Protein: " + str(error))
    if drug is not None and protein is not None:
        try:
            result = render_protein_drug_3d(state["structure"], source, chain,
                drug_id=drug_name, protein_id=protein_name,
                prefer_complex=prefer_complex, ligand_id=ligand_id)
            mode = "Matched PDB complex" if result["mode"] == "matched_complex" else "Separate conformers (not docking)"
            note = _structure_source_note(state) + "\n\n**Drug source:** " + drug_source
            note += "\n\n**View mode:** " + mode + "\n\n" + result["note"]
            return result["html"], note
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            problems.append("Combined view: " + str(error))
    # Failed lookups never erase an independently available molecule or invent a pose.
    if drug is not None:
        return drug["html"], "**Drug-only preview.** " + "\n\n".join(html.escape(message) for message in problems)
    if protein is not None:
        return protein, _structure_source_note(state) + "\n\n**Protein-only preview.** " + "\n\n".join(html.escape(message) for message in problems)
    return "No 3D coordinates are available for these inputs.", "\n\n".join(html.escape(message) for message in problems)


@guarded("Clearing the drug 3D view")
def clear_drug_3d(active, drug_id, protein_id, smiles):
    """Clear the drug view when its input identifiers or source SMILES change."""
    key = [str(drug_id or "").strip(), str(protein_id or "").strip(), str(smiles or "").strip()]
    if not active or key == active:
        return (gr.skip(),) * 5
    source = "" if key[0] != active[0] else str(smiles or "").strip()
    return "Load the drug conformer again for the new inputs.", "Inputs changed; previous atom scores were cleared.", [], None, source


def explain_molecule(drug_id, protein_id, smiles, n_steps):
    """Attribute a known graph drug's prediction to its source molecule."""
    from io import BytesIO
    from PIL import Image
    from rdkit.Chem.Draw import rdMolDraw2D

    try:
        drug_idx = _resolve_index(drug_id, "drug")
        protein_idx = _resolve_index(protein_id, "protein")
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Enter the selected drug's source SMILES.")
        result = map_attention_to_smiles_atoms(
            _token_explainer("drug"), drug_idx, protein_idx, smiles, int(n_steps)
        )
        scores = result["atom_scores"]
        covered = result["covered_mask"]
        scale = max((abs(float(score)) for score in scores[covered]), default=0.0) or 1.0
        colors = {}
        for index, (score, observed) in enumerate(zip(scores, covered)):
            if observed:
                value = max(-1.0, min(1.0, float(score) / scale))
                colors[index] = (1 - 0.8 * value, 1, 1 - 0.8 * value) if value >= 0 else (1, 1 + 0.8 * value, 1 + 0.8 * value)
        drawing = rdMolDraw2D.MolDraw2DCairo(650, 450)
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawing, result["mol"], highlightAtoms=list(colors), highlightAtomColors=colors,
        )
        drawing.FinishDrawing()
        image = Image.open(BytesIO(drawing.GetDrawingText())).copy()
        note = (
            f"Model score: {result['prob']:.4f} · Completeness residual: {result['delta']:.4g}\n\n"
            f"Integration status: {result['convergence_status']}\n\n"
            f"Canonical SMILES: `{result['canonical_smiles']}`\n\n"
            f"Non-atom token attribution: {result['unassigned_mass']:.4g}. "
            f"Uncovered atoms: {int((~covered).sum())}. "
            "Green supports the interaction logit; red opposes it relative to the baseline."
            f"\n\n{result['mapping_note']} Multi-atom tokens: {result['multi_atom_token_count']}."
        )
        if not result["completeness_passed"]:
            note += "\n\nIncrease integration steps before interpreting atom scores."
        return image, note
    except (TypeError, ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


def explain_protein(drug_id, protein_id, sequence, n_steps):
    import plotly.graph_objects as go

    try:
        drug_idx = _resolve_index(drug_id, "drug")
        protein_idx = _resolve_index(protein_id, "protein")
        if not isinstance(sequence, str) or not sequence.strip():
            raise ValueError("Enter the selected target's source amino-acid sequence.")
        result = map_attention_to_protein_residues(
            _token_explainer("protein"), drug_idx, protein_idx, sequence, int(n_steps)
        )
        scores = result["residue_scores"]
        positions = list(range(1, len(scores) + 1))
        figure = go.Figure(go.Bar(
            x=positions, y=scores,
            marker_color=["#00B894" if score >= 0 else "#D63031" for score in scores],
            text=[f"{residue}{position}" for residue, position in zip(result["residues"], positions)],
            hovertemplate="%{text}<br>Attribution: %{y:.5f}<extra></extra>",
        ))
        figure.update_layout(xaxis_title="Residue position", yaxis_title="Signed logit attribution")
        note = (f"Model score: {result['prob']:.4f} · Completeness residual: {result['delta']:.4g} · "
                f"Integration status: {result['convergence_status']}")
        if not result["completeness_passed"]:
            note += "\n\nIncrease integration steps before interpreting residue scores."
        if result["truncated_from"] is not None:
            note += f"\n\nResidues after position {result['truncated_from']} were truncated by the encoder and have no attribution."
        return figure, note
    except (TypeError, ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


@lru_cache(maxsize=4)
def _download_pdb(pdb_id):
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    pdb_id = str(pdb_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{4}", pdb_id):
        raise ValueError("Enter a four-character PDB ID, such as 1M17, or upload a PDB file.")
    request = Request(f"https://files.rcsb.org/download/{pdb_id}.pdb", headers={"User-Agent": "DTI-Predictor/1.0"})
    try:
        with urlopen(request, timeout=20) as response:
            content = response.read(10 * 1024 * 1024 + 1)
    except (URLError, TimeoutError) as error:
        raise ValueError(f"Could not download PDB {pdb_id}. Check the ID/network or upload the file.") from error
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("The PDB file exceeds the 10 MB viewer limit.")
    return content.decode("utf-8", errors="replace")


def show_structure_pocket(state, ligand_id, cutoff, show_labels):
    if not state:
        raise gr.Error("Load a PDB structure first.")
    try:
        if not state["structure"]["ligands"]:
            return (
                render_unscored_protein_3d(state["structure"]),
                "Protein-only structure loaded. Choose **Show residue attention in 3D** to color its residues; no ligand pose is required.",
                [],
            )
        result = render_pdb_pocket_3d(state["structure"], ligand_id, cutoff, show_labels)
        ligand = result["ligand"]
        summary = (
            f"**Structure:** {state['source']} · **Ligand:** {ligand['resname']} · "
            f"**Chain:** {ligand['chain'] or '—'} · "
            f"**Residue:** {ligand['position']}{ligand['icode']}\n\n"
            f"**Pocket:** {result['residue_count']} residues within {cutoff:g} Å of this ligand instance. "
            "The table and colors describe geometric proximity in the supplied structure."
        )
        return result["html"], summary, result["rows"]
    except (TypeError, ValueError, KeyError) as error:
        raise gr.Error(str(error)) from error


def load_molecular_structure(pdb_id, pdb_file, cutoff, show_labels):
    try:
        if pdb_file:
            path = Path(pdb_file)
            if path.stat().st_size > 10 * 1024 * 1024:
                raise ValueError("Upload a PDB file smaller than 10 MB.")
            text = path.read_text(encoding="utf-8", errors="replace")
            source = path.name.replace("`", "")
        else:
            text = _download_pdb(pdb_id)
            source = str(pdb_id).strip().upper()
        structure = prepare_pdb_structure(text, require_ligand=False)
        choices = [
            (f"{ligand['resname']} · chain {ligand['chain'] or '—'} · "
             f"residue {ligand['position']}{ligand['icode']} · {len(ligand['serials'])} heavy atoms", identity)
            for identity, ligand in structure["ligands"].items()
        ]
        selected = next(
            (identity for identity, ligand in structure["ligands"].items() if ligand["resname"] == "AQ4"),
            max(structure["ligands"], key=lambda identity: len(structure["ligands"][identity]["serials"]), default=None),
        )
        state = {"structure": structure, "source": source}
        viewer, summary, rows = show_structure_pocket(state, selected, cutoff, show_labels)
        return state, gr.update(choices=choices, value=selected, interactive=bool(choices)), viewer, summary, rows
    except (OSError, TypeError, ValueError) as error:
        raise gr.Error(str(error)) from error


def _example_pairs(count=4):
    """Offer ready-to-run pairs that exist in the reconstructed training context."""
    drug_names = {int(index): str(key) for key, index in _mapping_for("drug").items()}
    protein_names = {int(index): str(key) for key, index in _mapping_for("protein").items()}
    edges = INFERENCE_DATA[DTI].edge_index
    pairs, seen_drugs, seen_proteins = [], set(), set()
    for position in range(edges.size(1)):
        drug_idx, protein_idx = int(edges[0, position]), int(edges[1, position])
        drug_id, protein_id = drug_names.get(drug_idx), protein_names.get(protein_idx)
        # One example per protein keeps the list representative of the graph.
        if not drug_id or not protein_id or drug_idx in seen_drugs or protein_idx in seen_proteins:
            continue
        try:
            protein_accession(protein_id)
        except ValueError:
            continue
        seen_drugs.add(drug_idx)
        seen_proteins.add(protein_idx)
        pairs.append([drug_id, protein_id])
        if len(pairs) >= count:
            break
    return pairs


EXAMPLE_PAIRS = _example_pairs()

theme = gr.themes.Soft(primary_hue="violet", secondary_hue="teal", neutral_hue="gray")

with gr.Blocks(title="DTI Predictor") as demo:
    gr.HTML("""
    <header style="text-align:center; padding:24px 12px 32px;">
        <h1 style="margin:0 0 8px; font-size:32px; font-weight:700;">DTI Predictor</h1>
        <p style="margin:0; color:#636E72; font-size:16px; line-height:1.5;">
            Drug-Target Interaction &middot; Heterogeneous Graph Transformer &middot; Explainable AI
        </p>
    </header>
    """)
    with gr.Tabs():
        with gr.Tab("Evaluation"):
            gr.Markdown("### HGT test metrics")
            gr.HTML(metric_card_html())
            gr.Markdown("### Training-context interaction overview")
            gr.Plot(plot_graph_overview_3d(INFERENCE_DATA, DTI_ATTENTION, max_drugs=15))
        with gr.Tab("Predict and explain"):
            gr.Markdown(
                f"The prediction uses the checkpoint's reconstructed training graph "
                f"({N_DRUGS} drugs · {N_PROTEINS} proteins). A candidate pair is not added to that graph "
                "when its score is computed. 3D previews also accept external molecules; "
                "prediction and Integrated Gradients require identifiers that exist in the graph (marked ✅).\n\n"
                + (f"_Offline name index: {NAME_INDEX_SIZE['drug']} drugs, {NAME_INDEX_SIZE['protein']} proteins. "
                   "Search works without network access._"
                   if any(NAME_INDEX_SIZE.values()) else
                   "_No offline name index found; name search needs PubChem/UniProt. "
                   "Build one once with `python -m utils.molecular_sources` from `src/`._")
            )
            structure_state = gr.State()
            residue_overlay_active = gr.State(False)
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown(
                        "### 1 · Choose a drug\n"
                        "Search by name, or paste a PubChem CID. Press Enter to search."
                    )
                    with gr.Row():
                        drug_name_input = gr.Textbox(
                            label="Drug name or PubChem CID", scale=3,
                            placeholder="e.g. aspirin, imatinib, Gleevec, or 176870",
                        )
                        drug_search_button = gr.Button("Search", scale=1, variant="secondary")
                    drug_matches = gr.Dropdown(label="Matching compounds", choices=[], interactive=True)
                    drug_search_note = gr.Markdown()
                    drug_input = gr.Textbox(
                        label="Selected drug ID", placeholder="Chosen above, or paste a PubChem CID",
                    )
                    drug_selection_note = gr.Markdown()
                    gr.Markdown(
                        "### 2 · Choose a target protein\n"
                        "Search by protein name or gene symbol, or paste a UniProt accession."
                    )
                    with gr.Row():
                        protein_name_input = gr.Textbox(
                            label="Protein name or gene symbol", scale=3,
                            placeholder="e.g. EGFR, carbonic anhydrase 2",
                        )
                        protein_search_button = gr.Button("Search", scale=1, variant="secondary")
                    species_input = gr.Textbox(label="Species (optional)", placeholder="e.g. Homo sapiens")
                    protein_matches = gr.Dropdown(label="Matching proteins", choices=[], interactive=True)
                    protein_search_note = gr.Markdown()
                    protein_input = gr.Textbox(
                        label="Selected protein ID", placeholder="Chosen above, or paste a UniProt accession",
                    )
                    protein_selection_note = gr.Markdown()
                    gr.Markdown("### 3 · Predict")
                    gr.Examples(
                        examples=EXAMPLE_PAIRS,
                        inputs=[drug_input, protein_input],
                        label="Example pairs from the training graph",
                    )
                    predict_button = gr.Button("Predict interaction", variant="primary")
                    result_output = gr.HTML()
                    gr.Markdown("### 3D structure")
                    automatic_structure = gr.Checkbox(value=True, label="Find a matching structure automatically")
                    auto_structure_button = gr.Button("Find matching 3D structure", variant="primary")
                    gr.Markdown("Works with UniProt IDs outside the training graph. Local data and cached structures are reused; PDB/AlphaFold are queried only on demand.")
                    pdb_id_input = gr.Textbox(label="Manual PDB ID", value="", placeholder="e.g. 1CA2", max_lines=1)
                    with gr.Accordion("Upload and pocket settings", open=False):
                        pdb_file_input = gr.File(
                            label="Or upload a protein structure / complex (.pdb)",
                            file_types=[".pdb"], type="filepath",
                        )
                        gr.Markdown("An uploaded file takes priority over the PDB ID.")
                        pocket_radius = gr.Slider(2, 8, value=4.5, step=0.5, label="Pocket radius (Å)")
                        residue_labels = gr.Checkbox(value=True, label="Show residue labels")
                        protein_chain_input = gr.Textbox(label="Protein chain for residue scores", value="A", max_lines=1)
                    load_structure_button = gr.Button("Load manual structure")
                    ligand_input = gr.Dropdown(label="Ligand instance", choices=[], interactive=True)
                    update_pocket_button = gr.Button("Update pocket view")
                    color_attention_button = gr.Button("Show residue attention in 3D", variant="primary")
                    color_residues_button = gr.Button("Explain pair with Integrated Gradients")
                    attribution_notice = gr.Markdown()
                with gr.Column(scale=2):
                    with gr.Tabs():
                        with gr.Tab("Molecular 3D"):
                            gr.Markdown(
                                "Choose **Find matching 3D structure** to preview a UniProt protein, including IDs outside the graph. "
                                "The structure and chain are validated against its local or UniProt sequence. "
                                "For mapped graph pairs, residue attention describes the protein and Integrated Gradients explains the pair. "
                                "If no structure is available, upload a matching PDB under **Upload and pocket settings**."
                            )
                            molecular_viewer = gr.HTML(
                                '<div style="min-height:540px;display:flex;align-items:center;'
                                'justify-content:center;border:1px dashed #cbd5e1;border-radius:12px;'
                                'color:#64748b;text-align:center;padding:24px;">'
                                'Enter a protein ID, then click Find matching 3D structure or Show residue attention in 3D.</div>'
                            )
                            structure_summary = gr.Markdown()
                            with gr.Accordion("Pocket residues", open=False):
                                pocket_table = gr.Dataframe(
                                    headers=["Chain", "Residue", "Position", "Minimum distance (Å)"],
                                    datatype=["str", "str", "str", "number"], interactive=False,
                                    label="Pocket residues",
                                )
                            with gr.Accordion("Residue attention / attribution values", open=False):
                                residue_attribution_table = gr.Dataframe(
                                    headers=["Chain", "Residue", "PDB position", "Sequence position", "Residue score"],
                                    datatype=["str", "str", "str", "number", "number"],
                                    interactive=False, label="Mapped residue scores",
                                )
                        with gr.Tab("HGT attention"):
                            graph_output = gr.Plot(label="HGT attention neighborhood")
                        with gr.Tab("Protein + drug"):
                            gr.Markdown("View the selected protein and drug together. A matching ligand in the loaded PDB keeps its original coordinates; otherwise the generated drug is shown alongside the protein, without implying a binding pose.")
                            joint_prefer_complex = gr.Checkbox(value=True, label="Use matching PDB ligand coordinates when available")
                            joint_button = gr.Button("Show protein + drug together", variant="primary")
                            joint_viewer = gr.HTML("Enter Drug ID and Target ID, then choose Show protein + drug together.")
                            joint_note = gr.Markdown()
                            gr.Markdown("**Bound-complex example:** Drug ID `1986`, Target ID `P00918`, manual PDB `3HS4`, chain `A`. Choose **Load manual structure**, then **Show protein + drug together**. [RCSB structure](https://www.rcsb.org/structure/3HS4)")
                        with gr.Tab("Drug 3D"):
                            gr.Markdown("Preview a drug independently of the training graph, or compute atom IG for a mapped pair. Use a PubChem CID or compound name, or enter SMILES below. Local source data is preferred; external records and conformers are cached.")
                            drug_3d_state = gr.State()
                            drug_3d_smiles = gr.Textbox(label="Drug 3D SMILES", lines=2, placeholder="Optional with any PubChem CID/name; or enter SMILES for a preview")
                            drug_3d_steps = gr.Slider(8, 512, value=128, step=8, label="Drug IG integration steps")
                            with gr.Row():
                                drug_preview_button = gr.Button("Load drug 3D", variant="primary")
                                drug_ig_button = gr.Button("Explain drug atoms in 3D")
                            drug_3d_viewer = gr.HTML("Enter a Drug ID or SMILES, then choose Load drug 3D.")
                            drug_3d_note = gr.Markdown()
                            with gr.Accordion("Canonical atom scores", open=False):
                                drug_3d_table = gr.Dataframe(headers=["Canonical atom index (0-based)", "Element", "IG projection"], datatype=["number", "str", "number"], interactive=False)
            for trigger in (drug_search_button.click, drug_name_input.submit):
                trigger(find_drugs_by_name, [drug_name_input], [drug_matches, drug_search_note],
                        concurrency_limit=1, concurrency_id="molecular_preview")
            for trigger in (protein_search_button.click, protein_name_input.submit, species_input.submit):
                trigger(find_proteins_by_name, [protein_name_input, species_input],
                        [protein_matches, protein_search_note],
                        concurrency_limit=1, concurrency_id="molecular_preview")
            drug_matches.input(guarded("Choosing a drug")(lambda identity: identity or ""),
                               [drug_matches], [drug_input], queue=False)
            protein_matches.input(guarded("Choosing a protein")(lambda identity: identity or ""),
                                  [protein_matches], [protein_input], queue=False)
            drug_input.change(guarded("Reading the drug selection")(
                                  lambda identity: _selection_note(identity, "drug")),
                              [drug_input], [drug_selection_note], queue=False)
            protein_input.change(guarded("Reading the protein selection")(
                                     lambda identity: _selection_note(identity, "protein")),
                                 [protein_input], [protein_selection_note], queue=False)
            drug_name_input.input(lambda: (gr.update(choices=[], value=None), "Search again to update matches."),
                                  outputs=[drug_matches, drug_search_note], queue=False)
            for search_field in (protein_name_input, species_input):
                search_field.input(lambda: (gr.update(choices=[], value=None), "Search again to update matches."),
                                   outputs=[protein_matches, protein_search_note], queue=False)
            predict_button.click(predict, [drug_input, protein_input], [result_output, graph_output])
            drug_outputs = [drug_3d_viewer, drug_3d_note, drug_3d_table, drug_3d_smiles, drug_3d_state]
            drug_preview_event = drug_preview_button.click(show_drug_3d, [drug_input, protein_input, drug_3d_smiles], drug_outputs,
                                                          concurrency_limit=1, concurrency_id="molecular_preview")
            drug_ig_event = drug_ig_button.click(explain_drug_3d, [drug_input, protein_input, drug_3d_smiles, drug_3d_steps], drug_outputs)
            drug_preview_button.click(fn=None, cancels=[drug_ig_event])
            for editable in (drug_input, protein_input, drug_3d_smiles):
                on_edit = editable.input if editable in (drug_input, protein_input) else editable.blur
                on_edit(clear_drug_3d, [drug_3d_state, drug_input, protein_input, drug_3d_smiles],
                        [drug_3d_viewer, drug_3d_note, drug_3d_table, drug_3d_state, drug_3d_smiles],
                        cancels=[drug_preview_event, drug_ig_event], queue=False)
            load_structure_event = load_structure_button.click(
                load_molecular_structure,
                [pdb_id_input, pdb_file_input, pocket_radius, residue_labels],
                [structure_state, ligand_input, molecular_viewer, structure_summary, pocket_table],
            )
            update_pocket_event = update_pocket_button.click(
                show_structure_pocket,
                [structure_state, ligand_input, pocket_radius, residue_labels],
                [molecular_viewer, structure_summary, pocket_table],
            )
            with gr.Accordion("Atom and residue attribution", open=False):
                gr.Markdown(
                    "Use the same drug and target identifiers selected above, then supply the "
                    "drug's SMILES or the target's source sequence. Integrated Gradients explains "
                    "the pair's interaction logit through ChemBERTa or ESM-2. "
                    "Source features must match the stored graph node. The first request loads "
                    "the encoder weights; attribution can take several minutes."
                )
                steps = gr.Slider(8, 512, value=128, step=8, label="Integration steps")
                with gr.Tab("Drug atoms"):
                    smiles_input = gr.Textbox(label="Drug SMILES", lines=2)
                    atom_button = gr.Button("Explain drug atoms")
                    atom_image = gr.Image(label="Signed atom attribution", type="pil")
                    atom_note = gr.Markdown()
                with gr.Tab("Protein residues"):
                    sequence_input = gr.Textbox(
                        label="Target amino-acid sequence", lines=4,
                        placeholder="Optional for 3D scoring: read from data/raw/dti_raw.csv when empty.",
                    )
                    residue_button = gr.Button("Explain protein residues")
                    residue_plot = gr.Plot(label="Signed residue attribution")
                    residue_note = gr.Markdown()
                atom_button.click(
                    explain_molecule, [drug_input, protein_input, smiles_input, steps],
                    [atom_image, atom_note],
                )
                residue_button.click(
                    explain_protein, [drug_input, protein_input, sequence_input, steps],
                    [residue_plot, residue_note],
                )
            joint_event = joint_button.click(
                show_protein_and_drug,
                [drug_input, protein_input, drug_3d_smiles, sequence_input, structure_state,
                 protein_chain_input, automatic_structure, joint_prefer_complex, ligand_input],
                [joint_viewer, joint_note],
                concurrency_limit=1, concurrency_id="molecular_preview",
            )
            for editable in (drug_input, protein_input, drug_3d_smiles, sequence_input,
                             protein_chain_input, automatic_structure, joint_prefer_complex):
                on_edit = editable.blur if editable in (drug_3d_smiles, sequence_input, protein_chain_input) else editable.input
                on_edit(lambda: ("Inputs changed. Reload the protein + drug view.", ""),
                        outputs=[joint_viewer, joint_note], cancels=[joint_event], queue=False)
            for source_event in (load_structure_event, update_pocket_event):
                source_event.success(lambda: ("Structure changed. Reload the protein + drug view.", ""),
                                     outputs=[joint_viewer, joint_note])
            color_residues_event = color_residues_button.click(
                show_pair_attribution,
                [drug_input, protein_input, sequence_input, steps, structure_state, protein_chain_input, automatic_structure],
                [molecular_viewer, structure_summary, residue_attribution_table, sequence_input, residue_overlay_active,
                 structure_state, protein_chain_input, pdb_id_input, ligand_input, pocket_table],
            )
            color_residues_event.success(lambda: "", outputs=attribution_notice)
            color_attention_event = color_attention_button.click(
                show_encoder_attention,
                [drug_input, protein_input, sequence_input, structure_state, protein_chain_input, automatic_structure],
                [molecular_viewer, structure_summary, residue_attribution_table, sequence_input, residue_overlay_active,
                 structure_state, protein_chain_input, pdb_id_input, ligand_input, pocket_table],
            )
            color_attention_event.success(lambda: "", outputs=attribution_notice)
            auto_structure_event = auto_structure_button.click(
                find_structure_for_selection, [protein_input, sequence_input],
                [structure_state, ligand_input, pdb_id_input, protein_chain_input, molecular_viewer,
                 structure_summary, pocket_table, sequence_input, residue_attribution_table, residue_overlay_active, attribution_notice],
                concurrency_limit=1, concurrency_id="molecular_preview",
            )
            auto_structure_event.success(lambda: True, outputs=automatic_structure)
            auto_structure_event.success(lambda: ("Structure changed. Reload the protein + drug view.", ""),
                                         outputs=[joint_viewer, joint_note])
            load_structure_event.success(lambda: False, outputs=automatic_structure)
            color_attention_button.click(fn=None, cancels=[color_residues_event])
            color_residues_button.click(fn=None, cancels=[color_attention_event])
            for reset_event in (load_structure_event, update_pocket_event):
                reset_event.success(
                    lambda: ([], "", False),
                    outputs=[residue_attribution_table, attribution_notice, residue_overlay_active],
                )
            for editable in (drug_input, protein_input, protein_chain_input, sequence_input):
                # Backend updates to the chain/sequence must not invalidate their own overlay.
                on_edit = editable.change if editable in (drug_input, protein_input) else editable.blur
                on_edit(
                    clear_residue_overlay,
                    [residue_overlay_active, structure_state, ligand_input, pocket_radius, residue_labels,
                     drug_input, protein_input, protein_chain_input, sequence_input],
                    [molecular_viewer, structure_summary, residue_attribution_table, attribution_notice, residue_overlay_active],
                    cancels=[color_residues_event, color_attention_event],
                )
            for source_button in (load_structure_button, update_pocket_button, auto_structure_button):
                source_button.click(fn=None, cancels=[color_residues_event, color_attention_event, joint_event])


if __name__ == "__main__":
    # A public share link exposes the local model and data; opt in explicitly.
    demo.launch(theme=theme, css=CUSTOM_CSS,
                share=os.environ.get("DTI_SHARE", "0").lower() in {"1", "true", "yes"})
