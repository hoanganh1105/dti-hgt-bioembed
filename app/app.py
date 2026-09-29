"""
DTI Predictor - Web Demo (Gradio)
Role: Member D - XAI, Demo App & Technical Report Lead

Two tabs, per team request:
  - Overview:   model evaluation metrics (placeholder until Member C's
                results are ready) + a graph-level 3D overview.
  - Prediction: pick a drug/protein pair, get a (mock) binding score plus
                a node-level 3D attention subgraph. If the pair is NOT an
                existing edge in the graph, a new dashed gold edge is drawn
                for it (the hypothetical/predicted interaction).

Install: pip install torch torch_geometric gradio plotly networkx
Run:     python app/app.py
"""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import gradio as gr

from utils.xai import (
    load_hetero_data, SimpleHeteroXAIEncoder, run_encoder,
    predict_binding_score, compute_hypothetical_attention,
)
from utils.graph_viz import plot_node_subgraph_3d, plot_graph_overview_3d

# ============================================================
# 1. LOAD DATA + MODEL ONCE AT STARTUP
# ============================================================

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dummy", "dummy_hetero_data.pt")
HIDDEN = 64
DTI_EDGE = ("drug", "binds", "protein")

DATA = load_hetero_data(DATA_PATH)
IN_DIMS = {nt: DATA[nt].x.size(1) for nt in DATA.node_types}
MODEL = SimpleHeteroXAIEncoder(DATA.metadata(), IN_DIMS, hidden=HIDDEN)
# TODO: load_trained_weights(MODEL, "checkpoint.pt")  # once Member B ships one
OUT_DICT, ATTN_DICT = run_encoder(MODEL, DATA)
DTI_ATTN = ATTN_DICT[DTI_EDGE]

N_DRUGS = DATA["drug"].x.size(0)
N_PROTEINS = DATA["protein"].x.size(0)

# TODO: replace with Member C's real evaluation numbers once available (Week 44-45+)
METRICS_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "experiments",
    "baselines",
    "metrics_v2_96_4models.json",
)


def load_model_metrics():
    with open(METRICS_PATH, "r") as f:
        results = json.load(f)

    return {
        "ROC-AUC (Warm-start)": results["S1"]["HGT"]["test"]["auroc"],
        "PR-AUC (Warm-start)": results["S1"]["HGT"]["test"]["auprc"],

        "ROC-AUC (Drug Cold-start)": results["S2"]["HGT"]["test"]["auroc"],
        "PR-AUC (Drug Cold-start)": results["S2"]["HGT"]["test"]["auprc"],

        "ROC-AUC (Target Cold-start)": results["S3"]["HGT"]["test"]["auroc"],
        "PR-AUC (Target Cold-start)": results["S3"]["HGT"]["test"]["auprc"],
    }


MODEL_METRICS = load_model_metrics()

# ============================================================
# 2. THEME & STYLE
# ============================================================

CUSTOM_CSS = """
.gradio-container { font-family: 'Inter', 'Segoe UI', sans-serif !important; }
.metric-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
.metric-card {
    background: #F8F9FA; border-radius: 12px; padding: 14px; text-align: center;
    border: 1px solid #E9ECEF;
}
.metric-value { font-size: 22px; font-weight: 700; color: #6C5CE7; }
.metric-label { font-size: 12px; color: #636E72; margin-top: 4px; }
.result-card { padding: 16px; border-radius: 12px; color: white; }
.result-existing { background: linear-gradient(135deg, #00B894 0%, #00CEC9 100%); }
.result-new { background: linear-gradient(135deg, #6C5CE7 0%, #A29BFE 100%); }
.result-error { background: #FFEAA7; color: #2D3436; }
"""

theme = gr.themes.Soft(primary_hue="violet", secondary_hue="teal", neutral_hue="gray")


def metric_card_html() -> str:
    cards = ""
    for name, value in MODEL_METRICS.items():
        display = f"{value:.3f}" if value is not None else "\u2014"
        cards += (f'<div class="metric-card"><div class="metric-value">{display}</div>'
                  f'<div class="metric-label">{name}</div></div>')
    return f'<div class="metric-grid">{cards}</div>'


# ============================================================
# 3. PREDICTION LOGIC
# ============================================================

def predict(drug_idx, protein_idx):
    try:
        drug_idx, protein_idx = int(drug_idx), int(protein_idx)
    except (TypeError, ValueError):
        return "<div class='result-card result-error'>Please enter valid integer indices.</div>", None

    if not (0 <= drug_idx < N_DRUGS) or not (0 <= protein_idx < N_PROTEINS):
        msg = f"Drug index must be 0-{N_DRUGS - 1}, protein index 0-{N_PROTEINS - 1}."
        return f"<div class='result-card result-error'>{msg}</div>", None

    score = predict_binding_score(OUT_DICT, drug_idx, protein_idx, HIDDEN)
    label = "Interacts" if score >= 0.5 else "Does not interact"

    edge_index = DATA[DTI_EDGE].edge_index
    exists_mask = (edge_index[0] == drug_idx) & (edge_index[1] == protein_idx)

    if exists_mask.any():
        idx = exists_mask.nonzero(as_tuple=True)[0].item()
        attn_value = DTI_ATTN[idx].item()
        note = "This pair already exists in the graph."
        fig = plot_node_subgraph_3d(DATA, DTI_ATTN, drug_idx)
        css_class = "result-existing"
    else:
        attn_value, _ = compute_hypothetical_attention(MODEL, DATA, drug_idx, protein_idx)
        note = "New pair, not yet in the graph \u2014 shown as a dashed gold edge below."
        fig = plot_node_subgraph_3d(DATA, DTI_ATTN, drug_idx,
                                     predicted_protein_idx=protein_idx, predicted_attn=attn_value)
        css_class = "result-new"

    result_html = f"""
    <div class="result-card {css_class}">
        <h3 style="margin:0 0 6px 0;">{label}</h3>
        <p style="margin:0; font-size:14px;">Binding score (mock, untrained model): <b>{score:.3f}</b></p>
        <p style="margin:4px 0 0 0; font-size:13px; opacity:0.9;">Attention: <b>{attn_value:.4f}</b> \u2014 {note}</p>
    </div>
    """
    return result_html, fig


# ============================================================
# 4. LAYOUT
# ============================================================

with gr.Blocks(title="DTI Predictor") as demo:
    gr.HTML("""
    <div style="text-align:center; padding:8px 0 16px 0;">
        <h1 style="margin-bottom:4px;">DTI Predictor</h1>
        <p style="color:#636E72; font-size:15px;">
            Drug-Target Interaction &middot; Heterogeneous Graph Transformer &middot; Explainable AI
        </p>
    </div>
    """)

    with gr.Tabs():
        with gr.Tab("Overview"):
            gr.Markdown("### Model evaluation metrics")
            gr.Markdown(
                "*Placeholder \u2014 wired up to real numbers once Member C's "
                "evaluation results are ready (Week 44-45+).*"
            )
            gr.HTML(metric_card_html())

            gr.Markdown("### Graph overview (sample)")
            gr.Plot(plot_graph_overview_3d(DATA, DTI_ATTN, max_drugs=15))

        with gr.Tab("Prediction"):
            gr.Markdown(
                "*Index-based selection for now: `dummy_hetero_data.pt` has no "
                "linked SMILES/FASTA identity yet, so free-text drug/protein "
                "input can't be connected to the graph. Switch to text input "
                "once Member A's ChemBERTa/ESM-2 pipeline is wired in.*"
            )
            with gr.Row():
                with gr.Column(scale=1):
                    drug_input = gr.Number(label=f"Drug index (0-{N_DRUGS - 1})", value=0, precision=0)
                    protein_input = gr.Number(label=f"Protein index (0-{N_PROTEINS - 1})", value=1, precision=0)
                    predict_btn = gr.Button("Predict interaction", variant="primary")
                    result_output = gr.HTML()
                with gr.Column(scale=2):
                    node_plot = gr.Plot(label="Attention subgraph")

            predict_btn.click(fn=predict, inputs=[drug_input, protein_input],
                               outputs=[result_output, node_plot])

if __name__ == "__main__":
    demo.launch(theme=theme, css=CUSTOM_CSS, share = True)