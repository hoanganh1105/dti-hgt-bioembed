"""
================================================================================
GRAPH_VIZ — Interactive 3D attention visualization (Plotly)
Role: Member D — XAI, Demo App & Technical Report Lead

Two-tier design, per team request:
  - Node-level  (plot_node_subgraph_3d):  one drug + its attended proteins,
    used in the app's "Prediction" tab. Can also draw a NEW/hypothetical
    predicted interaction as a highlighted edge.
  - Graph-level (plot_graph_overview_3d): a sample of the whole graph, used
    in the app's "Overview" tab.

Visual encoding (consistent across both):
  - Node color  = node TYPE (drug / protein / disease)
  - Edge color + width = ATTENTION SCORE (darker & thicker = higher attention)
  - Hovering an edge shows its exact attention value
  - A predicted/hypothetical edge is drawn dashed in gold, clearly distinct
    from real graph edges

Requires: pip install plotly networkx
================================================================================
"""

import networkx as nx
import plotly.graph_objects as go

# Same palette as the rest of the project (README / earlier Gradio demo)
COLOR_DRUG = (108, 92, 231)      # purple  #6C5CE7
COLOR_PROTEIN = (0, 184, 148)    # teal    #00B894
COLOR_DISEASE = (253, 121, 168)  # pink    #FD79A8 (only used in the overview graph)
COLOR_PREDICTED = (253, 203, 110)  # gold   #FDCB6E — new/hypothetical edge


def _rgb(t):
    return f"rgb({t[0]},{t[1]},{t[2]})"


def _attention_to_edge_style(value: float, max_value: float, base_rgb=COLOR_PROTEIN):
    """Map an attention weight to (color, width). Low attention -> pale &
    thin, high attention -> saturated & thick. `max_value` is the largest
    attention value in the CURRENT plot, so the strongest edge shown is
    always fully saturated (relative contrast within one drug's neighbours,
    which is what actually matters for reading the plot)."""
    t = 0.0 if max_value <= 0 else min(value / max_value, 1.0)
    light = tuple(int(c + (255 - c) * 0.85) for c in base_rgb)
    color = tuple(int(light[i] + (base_rgb[i] - light[i]) * t) for i in range(3))
    width = 2 + 8 * t
    return _rgb(color), width


def _empty_scene_layout(title: str):
    return dict(
        title=title,
        showlegend=False,
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
        ),
    )


# ============================================================
# NODE-LEVEL: one drug + its attended proteins
# ============================================================

def plot_node_subgraph_3d(data, dti_attn, center_drug_idx: int,
                           predicted_protein_idx: int = None, predicted_attn: float = None,
                           dti_edge_type=("drug", "binds", "protein")):
    """
    Node-level view for the Prediction tab: `center_drug_idx` plus every
    protein it has a real 'binds' edge to (edge color/width = attention,
    hover shows the exact score). If `predicted_protein_idx` is given, an
    extra dashed gold edge is added for that hypothetical interaction —
    this is how a NEW prediction gets drawn onto the graph rather than only
    ever showing edges that already existed in dummy_hetero_data.pt.
    """
    edge_index = data[dti_edge_type].edge_index
    mask = edge_index[0] == center_drug_idx
    protein_ids = edge_index[1][mask].tolist()
    weights = dti_attn[mask].tolist()

    G = nx.Graph()
    drug_key = ("drug", center_drug_idx)
    G.add_node(drug_key)
    for pid in protein_ids:
        G.add_node(("protein", pid))
        G.add_edge(drug_key, ("protein", pid))
    if predicted_protein_idx is not None:
        G.add_node(("protein", predicted_protein_idx))
        if not G.has_edge(drug_key, ("protein", predicted_protein_idx)):
            G.add_edge(drug_key, ("protein", predicted_protein_idx))

    pos = nx.spring_layout(G, dim=3, seed=0)
    max_w = max(weights) if weights else 1.0

    fig = go.Figure()

    # real edges (existing graph)
    for pid, w in zip(protein_ids, weights):
        x0, y0, z0 = pos[drug_key]
        x1, y1, z1 = pos[("protein", pid)]
        color, width = _attention_to_edge_style(w, max_w)
        fig.add_trace(go.Scatter3d(
            x=[x0, x1], y=[y0, y1], z=[z0, z1], mode="lines",
            line=dict(color=color, width=width),
            hoverinfo="text", hovertext=f"Drug #{center_drug_idx} - Protein #{pid}<br>Attention: {w:.4f}",
            showlegend=False,
        ))

    # predicted/hypothetical edge (drawn distinctly)
    if predicted_protein_idx is not None:
        x0, y0, z0 = pos[drug_key]
        x1, y1, z1 = pos[("protein", predicted_protein_idx)]
        fig.add_trace(go.Scatter3d(
            x=[x0, x1], y=[y0, y1], z=[z0, z1], mode="lines",
            line=dict(color=_rgb(COLOR_PREDICTED), width=7, dash="dash"),
            hoverinfo="text",
            hovertext=f"PREDICTED: Drug #{center_drug_idx} - Protein #{predicted_protein_idx}<br>Attention: {predicted_attn:.4f}",
            showlegend=False,
        ))

    # nodes on top of edges
    node_keys = list(G.nodes())
    xs = [pos[n][0] for n in node_keys]
    ys = [pos[n][1] for n in node_keys]
    zs = [pos[n][2] for n in node_keys]
    colors = [_rgb(COLOR_DRUG) if n[0] == "drug" else _rgb(COLOR_PROTEIN) for n in node_keys]
    labels = [f"Drug #{n[1]}" if n[0] == "drug" else f"Protein #{n[1]}" for n in node_keys]
    sizes = [14 if n[0] == "drug" else 10 for n in node_keys]

    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="markers+text",
        marker=dict(size=sizes, color=colors, line=dict(color="white", width=1)),
        text=labels, textposition="top center", textfont=dict(size=9),
        hoverinfo="text", hovertext=labels, showlegend=False,
    ))

    fig.update_layout(**_empty_scene_layout(f"Attention subgraph - Drug #{center_drug_idx}"))
    return fig


# ============================================================
# GRAPH-LEVEL: sample overview of the whole graph
# ============================================================

def plot_graph_overview_3d(data, dti_attn, max_drugs: int = 15,
                            dti_edge_type=("drug", "binds", "protein")):
    """
    Graph-level view for the Overview tab: samples the first `max_drugs`
    drugs (by node index) and shows all of their real 'binds' edges to
    proteins. Kept small on purpose — a full 293-edge render would be too
    cluttered to read or rotate smoothly in the browser.
    """
    edge_index = data[dti_edge_type].edge_index
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    keep_drugs = set(range(min(max_drugs, data["drug"].x.size(0))))

    G = nx.Graph()
    edges_kept = []
    for s, d, w in zip(src, dst, dti_attn.tolist()):
        if s in keep_drugs:
            G.add_node(("drug", s))
            G.add_node(("protein", d))
            G.add_edge(("drug", s), ("protein", d))
            edges_kept.append((s, d, w))

    pos = nx.spring_layout(G, dim=3, seed=0, k=0.6)
    max_w = max((w for _, _, w in edges_kept), default=1.0)

    fig = go.Figure()
    for s, d, w in edges_kept:
        x0, y0, z0 = pos[("drug", s)]
        x1, y1, z1 = pos[("protein", d)]
        color, width = _attention_to_edge_style(w, max_w)
        fig.add_trace(go.Scatter3d(
            x=[x0, x1], y=[y0, y1], z=[z0, z1], mode="lines",
            line=dict(color=color, width=max(width, 1.5)),
            hoverinfo="text", hovertext=f"Drug #{s} - Protein #{d}<br>Attention: {w:.4f}",
            showlegend=False,
        ))

    node_keys = list(G.nodes())
    xs = [pos[n][0] for n in node_keys]
    ys = [pos[n][1] for n in node_keys]
    zs = [pos[n][2] for n in node_keys]
    colors = [_rgb(COLOR_DRUG) if n[0] == "drug" else _rgb(COLOR_PROTEIN) for n in node_keys]
    sizes = [10 if n[0] == "drug" else 6 for n in node_keys]
    labels = [f"Drug #{n[1]}" if n[0] == "drug" else f"Protein #{n[1]}" for n in node_keys]

    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="markers",
        marker=dict(size=sizes, color=colors, line=dict(color="white", width=0.5)),
        hoverinfo="text", hovertext=labels, showlegend=False,
    ))

    fig.update_layout(**_empty_scene_layout(f"Graph overview - first {len(keep_drugs)} drugs"))
    return fig


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # add src/, so `utils.xai` resolves
    from utils.xai import load_hetero_data, SimpleHeteroXAIEncoder, extract_dti_attention, compute_hypothetical_attention

    data = load_hetero_data(os.path.join(os.path.dirname(__file__), "..", "..", "data", "dummy", "dummy_hetero_data.pt"))
    in_dims = {nt: data[nt].x.size(1) for nt in data.node_types}
    model = SimpleHeteroXAIEncoder(data.metadata(), in_dims, hidden=64)
    attn_dict, dti_attn = extract_dti_attention(model, data)

    new_attn, _ = compute_hypothetical_attention(model, data, drug_idx=0, protein_idx=1)
    fig1 = plot_node_subgraph_3d(data, dti_attn, center_drug_idx=0,
                                  predicted_protein_idx=1, predicted_attn=new_attn)
    fig1.write_html("node_subgraph_test.html")
    print("node-level figure OK, traces:", len(fig1.data))

    fig2 = plot_graph_overview_3d(data, dti_attn, max_drugs=15)
    fig2.write_html("graph_overview_test.html")
    print("graph-level figure OK, traces:", len(fig2.data))