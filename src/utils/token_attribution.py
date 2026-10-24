"""
token_attribution.py  -  Atom-level (SMILES) và residue-level (protein) attribution.
Vị trí đề xuất: src/utils/token_attribution.py

Ý tưởng (Hướng B): giải thích ĐÚNG dự đoán của HGT bằng Integrated Gradients
từ logit cặp (drug, protein) ngược về embedding từng token của encoder
(ChemBERTa / ESM-2), đi xuyên qua pooling -> HGT -> decoder.

    tokens --embedding--> encoder --pool--> vector x[node]  (thay hàng của node
    trong x_dict)  --HGT trên k-hop subgraph--> decoder --> logit

Attribution của token i = (e_i - baseline_i) * mean_alpha( dlogit/de_i ).
Tổng attribution ≈ logit(x) - logit(baseline)  (completeness; báo cáo `delta`).

Cần: pip install transformers rdkit plotly
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from train import TRAIN_CONFIG
from utils.xai import k_hop_subgraph

DTI = ("drug", "binds", "protein")

# Token nguyên tử trong SMILES: [..] hoặc B C N O S P F Cl Br I và dạng thơm.
ATOM_RE = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOSPFIbcnosp]")


@dataclass
class TokenAttribution:
    tokens: List[str]
    token_scores: np.ndarray           # signed, [T]  (dương = ủng hộ "binds")
    special_mask: List[int]            # 1 = token đặc biệt (<cls>, <eos>, ...)
    offsets: Optional[List[tuple]]     # (start, end) trong chuỗi gốc, nếu có
    input_ids: torch.Tensor            # [1, T]
    attention_mask: torch.Tensor       # [1, T]
    logit: float
    prob: float
    baseline_logit: float
    delta: float                       # sum(attr) - (logit - baseline_logit)
    n_steps: int
    extra: Dict[str, object] = field(default_factory=dict)


class TokenExplainer:
    """Một explainer cho MỘT loại node ('drug' -> ChemBERTa, 'protein' -> ESM-2)."""

    def __init__(
        self,
        model,                      # ExplainableHGT (đã load checkpoint, eval)
        mp_data,                    # HeteroData: x + cạnh message passing (build_mp_data)
        entity: str,                # "drug" | "protein"
        hf_name: str,               # tên HuggingFace mà Member A đã dùng
        pooling: str = "mean",      # "mean" | "cls"  (phải khớp pipeline của A)
        max_length: int = 512,
        hidden_layer: Optional[int] = None,   # None = last_hidden_state
        postprocess: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        device: Optional[str] = None,
        num_hops: Optional[int] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        assert entity in ("drug", "protein")
        assert pooling in ("mean", "cls")
        self.entity = entity
        self.pooling = pooling
        self.max_length = max_length
        self.hidden_layer = hidden_layer
        self.postprocess = postprocess
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_hops = num_hops or TRAIN_CONFIG["num_layers"]

        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mp_data = mp_data

        self.tok = AutoTokenizer.from_pretrained(hf_name)
        self.enc = AutoModel.from_pretrained(hf_name).to(self.device).eval()
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.emb_module = self.enc.get_input_embeddings()

    # ------------------------------------------------------------------ utils
    def _tokenize(self, text: str, need_offsets: bool):
        kw = dict(return_tensors="pt", truncation=True, max_length=self.max_length)
        fast = getattr(self.tok, "is_fast", False)
        if need_offsets and fast:
            kw["return_offsets_mapping"] = True
        enc = self.tok(text, **kw)
        offsets = enc.pop("offset_mapping")[0].tolist() if (need_offsets and fast) else None
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        special = self.tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True)
        tokens = self.tok.convert_ids_to_tokens(ids[0].tolist())
        if need_offsets and offsets is None:
            offsets = self._offsets_by_search(text, tokens, special)
        return ids, mask, special, tokens, offsets

    @staticmethod
    def _offsets_by_search(text: str, tokens: Sequence[str], special: Sequence[int]):
        """Fallback cho tokenizer chậm (không có offset mapping)."""
        offsets, cur = [], 0
        for t, sp in zip(tokens, special):
            if sp:
                offsets.append((0, 0))
                continue
            s = t.replace("Ġ", "").replace("▁", "").replace("##", "")
            j = text.find(s, cur) if s else -1
            if j < 0:
                offsets.append((cur, cur))
            else:
                offsets.append((j, j + len(s)))
                cur = j + len(s)
        return offsets

    def _pooled(self, ids, mask) -> torch.Tensor:
        out = self.enc(input_ids=ids, attention_mask=mask,
                       output_hidden_states=self.hidden_layer is not None)
        h = out.last_hidden_state if self.hidden_layer is None else out.hidden_states[self.hidden_layer]
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = mask.unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        v = v.squeeze(0)
        return self.postprocess(v) if self.postprocess else v

    def _context(self, drug_idx: int, protein_idx: int):
        sub, imap = k_hop_subgraph(
            self.mp_data, [("drug", drug_idx), ("protein", protein_idx)], self.num_hops
        )
        x_dict = {nt: sub[nt].x.to(self.device) for nt in sub.node_types}
        ei_dict = {et: sub[et].edge_index.to(self.device) for et in sub.edge_types}
        target_global = drug_idx if self.entity == "drug" else protein_idx
        return dict(
            x=x_dict, ei=ei_dict,
            target_local=imap[(self.entity, target_global)],
            drug_local=imap[("drug", drug_idx)],
            prot_local=imap[("protein", protein_idx)],
        )

    def _logit(self, vec: torch.Tensor, ctx) -> torch.Tensor:
        x = dict(ctx["x"])
        row = x[self.entity].clone()
        row[ctx["target_local"]] = vec
        x[self.entity] = row
        eli = torch.tensor([[ctx["drug_local"]], [ctx["prot_local"]]], device=self.device)
        return self.model(x, ctx["ei"], eli).reshape(())

    # ------------------------------------------------- kiểm tra feature khớp
    @torch.no_grad()
    def check_features(self, text: str, node_idx: int) -> float:
        """Cosine giữa embedding tái tạo và data[entity].x[node_idx].
        PHẢI ≈ 1.0 (>0.999). Nếu thấp: sai model/pooling/max_length/normalize."""
        ids, mask, *_ = self._tokenize(text, need_offsets=False)
        v = self._pooled(ids, mask).float().cpu()
        ref = self.mp_data[self.entity].x[node_idx].float().cpu()
        return float(torch.nn.functional.cosine_similarity(v, ref, dim=0))

    # ------------------------------------------------------ Integrated Gradients
    def attribute(self, drug_idx: int, protein_idx: int, text: str,
                  n_steps: int = 24, need_offsets: bool = False) -> TokenAttribution:
        ids, mask, special, tokens, offsets = self._tokenize(text, need_offsets)
        ctx = self._context(drug_idx, protein_idx)

        with torch.no_grad():
            emb = self.emb_module(ids)
            base_ids = ids.clone()
            keep = torch.tensor(special, dtype=torch.bool, device=self.device)
            pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
            base_ids[0, ~keep] = pad_id           # giữ <cls>/<eos>, thay phần nội dung bằng pad
            base = self.emb_module(base_ids)

        state: Dict[str, torch.Tensor] = {}

        def hook(_m, _i, _o):
            return state["x"]

        handle = self.emb_module.register_forward_hook(hook)
        grads = torch.zeros_like(emb)
        logit_full = None
        try:
            for k in range(1, n_steps + 1):
                a = k / n_steps
                x = (base + a * (emb - base)).detach().requires_grad_(True)
                state["x"] = x
                logit = self._logit(self._pooled(ids, mask), ctx)
                (g,) = torch.autograd.grad(logit, x)
                grads += g
                if k == n_steps:
                    logit_full = float(logit.detach())
            with torch.no_grad():
                state["x"] = base
                baseline_logit = float(self._logit(self._pooled(ids, mask), ctx))
        finally:
            handle.remove()

        attr = ((emb - base) * grads / n_steps).sum(-1)[0].detach().cpu().numpy()
        delta = float(attr.sum() - (logit_full - baseline_logit))
        return TokenAttribution(
            tokens=tokens, token_scores=attr, special_mask=list(special), offsets=offsets,
            input_ids=ids.detach(), attention_mask=mask.detach(),
            logit=logit_full, prob=float(torch.sigmoid(torch.tensor(logit_full))),
            baseline_logit=baseline_logit, delta=delta, n_steps=n_steps,
        )

    # ------------------------------------------------ deletion (faithfulness)
    @torch.no_grad()
    def deletion_test(self, drug_idx: int, protein_idx: int, res: TokenAttribution,
                      fractions=(0.05, 0.10, 0.20), n_random: int = 5, seed: int = 0):
        """Che (mask) top / bottom / random-k token nội dung rồi đo logit đổi bao nhiêu.
        Giải thích tốt: che top làm logit GIẢM nhiều hơn random và bottom.
        Trả về {fraction: {'top': Δ, 'random': Δ, 'bottom': Δ}} với Δ = logit_masked - logit_full."""
        ctx = self._context(drug_idx, protein_idx)
        rng = np.random.default_rng(seed)
        content = [i for i, s in enumerate(res.special_mask) if s == 0]
        order = sorted(content, key=lambda i: -res.token_scores[i])   # ủng hộ nhiều nhất trước
        fill = self.tok.mask_token_id if self.tok.mask_token_id is not None else self.tok.pad_token_id

        def logit_with(positions):
            ids = res.input_ids.clone()
            if positions:
                ids[0, positions] = fill
            return float(self._logit(self._pooled(ids, res.attention_mask), ctx))

        full = logit_with([])
        out = {}
        for f in fractions:
            k = max(1, int(round(f * len(content))))
            rnd = [logit_with(list(rng.choice(content, k, replace=False))) - full for _ in range(n_random)]
            out[f] = {
                "k": k,
                "top": logit_with(order[:k]) - full,
                "bottom": logit_with(order[-k:]) - full,
                "random": float(np.mean(rnd)),
            }
        return out

    # ===================================================== PROTEIN -> RESIDUE
    def residues(self, drug_idx: int, protein_idx: int, sequence: str, n_steps: int = 24) -> Dict[str, object]:
        assert self.entity == "protein"
        sequence = sequence.strip().upper()
        res = self.attribute(drug_idx, protein_idx, sequence, n_steps, need_offsets=False)
        pos = [i for i, s in enumerate(res.special_mask) if s == 0]
        n_kept = len(pos)
        # ESM-2 tokenize 1 ký tự = 1 token; kiểm tra để chắc chắn ánh xạ 1-1
        if "".join(res.tokens[i] for i in pos) != sequence[:n_kept]:
            raise ValueError("Token ↔ residue không 1-1 với tokenizer này; kiểm tra tokenizer/sequence.")
        scores = np.zeros(len(sequence), dtype=np.float32)
        scores[:n_kept] = res.token_scores[pos]
        return {
            "residue_scores": scores,               # signed, độ dài = len(sequence)
            "residues": list(sequence),
            "truncated_from": n_kept if n_kept < len(sequence) else None,
            "logit": res.logit, "prob": res.prob, "delta": res.delta, "raw": res,
        }

    # ======================================================= SMILES -> ATOM
    def atoms(self, drug_idx: int, protein_idx: int, smiles: str, n_steps: int = 24) -> Dict[str, object]:
        assert self.entity == "drug"
        smiles = smiles.strip()          # PHẢI đúng chuỗi SMILES mà Member A đã encode
        res = self.attribute(drug_idx, protein_idx, smiles, n_steps, need_offsets=True)

        spans = [(m.start(), m.end(), m.group()) for m in ATOM_RE.finditer(smiles)]
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError("RDKit không parse được SMILES.")
            if mol.GetNumAtoms() != len(spans):
                raise ValueError(
                    f"Số nguyên tử RDKit ({mol.GetNumAtoms()}) ≠ số atom-token ({len(spans)}). "
                    "Thường do [H] tường minh; chuẩn hóa SMILES hoặc bỏ [H]."
                )
        except ImportError:
            mol = None

        atom_scores = np.zeros(len(spans), dtype=np.float32)
        unassigned = 0.0
        for (t0, t1), s, sc in zip(res.offsets, res.special_mask, res.token_scores):
            if s or t1 <= t0:
                continue
            ov = [max(0, min(a1, t1) - max(a0, t0)) for (a0, a1, _) in spans]
            tot = sum(ov)
            if tot == 0:                  # token chỉ chứa liên kết/ngoặc/số vòng
                unassigned += float(sc)
                continue
            for j, o in enumerate(ov):
                if o:
                    atom_scores[j] += sc * o / tot
        return {
            "atom_scores": atom_scores,             # signed, thứ tự = chỉ số nguyên tử RDKit
            "atom_symbols": [s[2] for s in spans],
            "unassigned_mass": unassigned,          # điểm rơi vào liên kết/ngoặc (bị bỏ)
            "mol": mol, "logit": res.logit, "prob": res.prob, "delta": res.delta, "raw": res,
        }


# ---------------------------------------------------------------------------
# Hàm mà xai.py có thể gọi thay cho 2 hàm NotImplementedError
# ---------------------------------------------------------------------------
def map_attention_to_smiles_atoms(explainer: TokenExplainer, drug_idx: int, protein_idx: int,
                                  smiles: str, n_steps: int = 24):
    return explainer.atoms(drug_idx, protein_idx, smiles, n_steps)


def map_attention_to_protein_residues(explainer: TokenExplainer, drug_idx: int, protein_idx: int,
                                      sequence: str, n_steps: int = 24):
    return explainer.residues(drug_idx, protein_idx, sequence, n_steps)


# ---------------------------------------------------------------------------
# Visualisation cho app (Gradio)
# ---------------------------------------------------------------------------
def draw_atom_attribution(smiles: str, atom_scores: np.ndarray, size=(520, 420)):
    """Ảnh phân tử tô màu nguyên tử: xanh = ủng hộ 'binds', đỏ = phản đối.
    Trả về PIL.Image (gr.Image nhận trực tiếp)."""
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    scale = float(np.abs(atom_scores).max()) or 1.0
    colors, atoms = {}, list(range(mol.GetNumAtoms()))
    for i in atoms:
        t = float(np.clip(atom_scores[i] / scale, -1, 1))
        # t>0: xanh lá đậm dần; t<0: đỏ đậm dần
        colors[i] = (1 - 0.8 * t, 1 - 0.2 * t, 1 - 0.8 * t) if t >= 0 else (1, 1 + 0.8 * t, 1 + 0.8 * t)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=atoms, highlightAtomColors=colors)
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))


def plot_residue_attribution(residues: Sequence[str], scores: np.ndarray, top_k: int = 15):
    """Plotly: thanh attribution theo vị trí + bảng top-k residue (cho gr.Plot)."""
    import plotly.graph_objects as go

    pos = np.arange(1, len(scores) + 1)
    colors = ["#00B894" if s >= 0 else "#D63031" for s in scores]
    fig = go.Figure(go.Bar(
        x=pos, y=scores, marker_color=colors,
        hovertext=[f"{r}{i}: {s:+.4f}" for r, i, s in zip(residues, pos, scores)], hoverinfo="text",
    ))
    top = np.argsort(-np.abs(scores))[:top_k]
    fig.update_layout(
        title=f"Residue attribution (top: {', '.join(f'{residues[i]}{i + 1}' for i in top[:5])} ...)",
        xaxis_title="Residue position", yaxis_title="Attribution (signed)",
        margin=dict(l=40, r=10, t=50, b=40),
    )
    return fig
