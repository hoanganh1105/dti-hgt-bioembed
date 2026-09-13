"""
DTI Predictor — Demo giao diện Web (Gradio)
Đề tài: Dự đoán Tương tác Thuốc - Mục tiêu sinh học (HGT + Bio-Embeddings)
Vai trò: Thành viên D — XAI, Demo App & Technical Report Lead

LƯU Ý: Đây là bản NHÁP (draft) đúng theo lộ trình Tuần 36-38 ("dựng giao diện
nháp Gradio" + "Attention Weights nháp"). Các hàm predict_dti() và
plot_attention() hiện dùng dữ liệu GIẢ LẬP (mock) để test giao diện.
Khi Thành viên B huấn luyện xong mô hình HGT thật (~Tuần 41-42), thay thế các
đoạn được đánh dấu "TODO" bên dưới bằng inference thực tế.

Cài đặt: pip install gradio matplotlib numpy --break-system-packages
Chạy:    python gradio_dti_demo.py
"""

import gradio as gr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. MÀU SẮC & THEME
#    Bảng màu: Tím (#6C5CE7) = AI/Tech, Xanh ngọc (#00B894/#00CEC9) = Sinh học
#    Đổi primary_hue / secondary_hue bên dưới để thử bảng màu khác.
# ============================================================
CUSTOM_CSS = """
.gradio-container { font-family: 'Inter', 'Segoe UI', sans-serif !important; }
#title-block { text-align: center; padding: 8px 0 18px 0; }
.result-positive {
    background: linear-gradient(135deg, #00B894 0%, #00CEC9 100%);
    color: white; padding: 16px; border-radius: 12px;
}
.result-negative {
    background: linear-gradient(135deg, #636E72 0%, #2D3436 100%);
    color: white; padding: 16px; border-radius: 12px;
}
.result-warning {
    background: #FFEAA7; color: #2D3436; padding: 16px; border-radius: 12px;
}
"""

theme = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="teal",
    neutral_hue="gray",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    button_primary_background_fill="#6C5CE7",
    button_primary_background_fill_hover="#5849c4",
    button_primary_text_color="white",
    block_title_text_weight="600",
)


# ============================================================
# 2. HÀM DỰ ĐOÁN — MOCK (thay bằng model thật khi có)
# ============================================================

def validate_smiles(smiles: str) -> bool:
    """TODO (Thành viên A): thay bằng kiểm tra thật với RDKit:
        from rdkit import Chem
        return Chem.MolFromSmiles(smiles) is not None
    """
    return len(smiles.strip()) > 0


def predict_dti(smiles: str, protein_seq: str):
    """
    TODO (Thành viên B/D): thay toàn bộ thân hàm bằng:
        drug_emb = chemberta_encode(smiles)           # -> vector 768 chiều
        protein_emb = esm2_encode(protein_seq)         # -> vector 480 chiều
        score, attn_weights = hgt_model.predict(drug_emb, protein_emb, graph)
    Hiện tại: sinh kết quả giả lập (mock) để dựng và test giao diện trước.
    """
    if not smiles.strip() or not protein_seq.strip():
        return (
            "<div class='result-warning'>⚠️ Vui lòng nhập đầy đủ SMILES và chuỗi Protein (FASTA).</div>",
            None,
        )
    if not validate_smiles(smiles):
        return (
            "<div class='result-warning'>❌ SMILES có vẻ không hợp lệ, vui lòng kiểm tra lại.</div>",
            None,
        )

    rng = np.random.default_rng(abs(hash(smiles + protein_seq)) % (2**32))
    score = float(rng.uniform(0.15, 0.95))
    label = "CÓ tương tác" if score >= 0.5 else "KHÔNG có tương tác"
    css_class = "result-positive" if score >= 0.5 else "result-negative"

    result_html = f"""
    <div class="{css_class}">
        <h3 style="margin:0 0 8px 0;">Kết quả: {label}</h3>
        <p style="margin:0; font-size:15px;">Binding Score (xác suất tương tác): <b>{score:.3f}</b></p>
    </div>
    """

    fig = plot_attention(protein_seq, rng)
    return result_html, fig


def plot_attention(protein_seq: str, rng):
    """
    TODO (Thành viên D — Tuần 44-45): thay bằng Attention Weights THẬT trích
    xuất từ layer cuối cùng của HGT (theo từng residue trên protein / atom
    trên thuốc), thay vì mảng ngẫu nhiên như hiện tại.
    """
    n = min(len(protein_seq.strip()), 60) or 30
    weights = rng.dirichlet(np.ones(n) * 0.6)

    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=110)
    bars = ax.bar(range(n), weights, color="#6C5CE7", width=0.8)

    top_idx = np.argsort(weights)[-3:]
    for i in top_idx:
        bars[i].set_color("#00B894")

    ax.set_xlabel("Vị trí Residue trên chuỗi Protein", fontsize=10)
    ax.set_ylabel("Attention Weight", fontsize=10)
    ax.set_title("Vùng tương tác được mô hình chú ý nhiều nhất (XAI)", fontsize=11, fontweight="bold")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


# ============================================================
# 3. GIAO DIỆN
# ============================================================

EXAMPLE_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"  # Aspirin
EXAMPLE_PROTEIN = "MENDEL" + "ACDEFGHIKLMNPQRSTVWY" * 3  # chuỗi giả để demo UI

with gr.Blocks(title="DTI Predictor | HGT Demo") as demo:
    gr.HTML("""
    <div id="title-block">
        <h1 style="margin-bottom:4px;">🧬 DTI Predictor</h1>
        <p style="color:#636E72; font-size:15px;">
            Dự đoán Tương tác Thuốc – Mục tiêu sinh học<br>
            Heterogeneous Graph Transformer × ChemBERTa × ESM-2
        </p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=5):
            gr.Markdown("### 💊 Thông tin Thuốc")
            smiles_input = gr.Textbox(
                label="SMILES",
                placeholder="Ví dụ: CC(=O)OC1=CC=CC=C1C(=O)O  (Aspirin)",
                lines=2,
            )
            gr.Markdown("### 🧬 Thông tin Protein mục tiêu")
            protein_input = gr.Textbox(
                label="Chuỗi FASTA (bản mở rộng có thể tra theo UniProt ID)",
                placeholder="Ví dụ: MENDELACDEFGHIKLM...",
                lines=5,
            )
            with gr.Row():
                predict_btn = gr.Button("🔬 Dự đoán tương tác", variant="primary", scale=2)
                clear_btn = gr.ClearButton([smiles_input, protein_input], value="Xoá", scale=1)

            gr.Examples(
                examples=[[EXAMPLE_SMILES, EXAMPLE_PROTEIN]],
                inputs=[smiles_input, protein_input],
                label="Ví dụ nhanh",
            )

        with gr.Column(scale=5):
            gr.Markdown("### 📊 Kết quả dự đoán")
            result_output = gr.HTML()
            gr.Markdown("### 🔍 Giải thích mô hình (XAI)")
            xai_plot = gr.Plot(label=None)

    predict_btn.click(
        fn=predict_dti,
        inputs=[smiles_input, protein_input],
        outputs=[result_output, xai_plot],
    )

if __name__ == "__main__":
    # Gradio >= 6.0: theme/css truyền vào launch(), không phải Blocks()
    demo.launch(theme=theme, css=CUSTOM_CSS)