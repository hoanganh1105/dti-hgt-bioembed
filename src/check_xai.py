"""Run synthetic XAI regression checks without data or encoder downloads."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_checks():
    """Verify numerical, graph, projection, and molecular-view invariants."""
    import ast
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import torch
    torch.set_num_threads(4)
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HGTConv
    from utils.xai import (DTI, REVERSE_DTI, ExplainableHGT, TokenExplainer, split_labeled_pairs,
                           pair_faithfulness, attribution_stability, extract_layer_attention,
                           map_attention_to_smiles_atoms, faithfulness_check, compare_attention_vs_perturbation)

    torch.manual_seed(7)
    small = HeteroData()
    small["drug"].x, small["protein"].x = torch.randn(5, 4), torch.randn(4, 3)
    small[DTI].edge_index = torch.tensor([[0, 0, 0, 1, 2, 3], [0, 1, 2, 0, 0, 3]])
    small[REVERSE_DTI].edge_index = small[DTI].edge_index.flip(0)
    small_model = ExplainableHGT(small, 8, 2, 2, 0.0, "bilinear").eval()
    # Compare the instrumented model with stock HGTConv using identical weights.
    stock = ExplainableHGT(small, 8, 2, 2, 0.0, "bilinear").eval()
    stock.convs = torch.nn.ModuleList([HGTConv(8, 8, small.metadata(), heads=2) for _ in range(2)])
    stock.load_state_dict(small_model.state_dict())
    query = torch.tensor([[0], [0]])
    with torch.no_grad():
        assert torch.allclose(stock(small.x_dict, small.edge_index_dict, query), small_model(small.x_dict, small.edge_index_dict, query), atol=1e-6)
        for conv in small_model.convs:
            sums = torch.zeros(int(conv.last_alpha_index.max()) + 1, 2).index_add_(0, conv.last_alpha_index, conv.last_alpha)
            assert torch.allclose(sums[sums > 0], torch.ones_like(sums[sums > 0]), atol=1e-6)
    original = {et: value.clone() for et, value in small.edge_index_dict.items()}
    for anchor in ("drug", "protein"):
        report = pair_faithfulness(small_model, small, 0, 0, anchor=anchor, k_values=(1, 9), seeds=(3, 4))
        assert report["attention_relation"] == (REVERSE_DTI if anchor == "drug" else DTI)
        # Independent forward reconstruction verifies every reported paired-edge mask/logit.
        for row in report["rows"]:
            edges = {}
            for et, ei in original.items():
                forward = et == DTI
                center_axis = (0 if forward else 1) if anchor == "drug" else (1 if forward else 0)
                incident = ei[center_axis] == 0
                selected = incident & torch.isin(ei[1-center_axis], torch.tensor(row["selected_neighbors"]))
                keep = (~incident | selected) if row["operation"] == "retain" else ~selected
                edges[et] = ei[:, keep]
            with torch.no_grad():
                expected = small_model(small.x_dict, edges, query).item()
            assert abs(expected - row["logit"]) < 1e-6
        again = pair_faithfulness(small_model, small, 0, 0, anchor=anchor, k_values=(1, 9), seeds=(3, 4))
        assert report == again
    assert all(torch.equal(original[et], small[et].edge_index) for et in original)
    assert pair_faithfulness(small_model, small, 4, 0)["status"] == "no_training_neighbors"
    try:
        extract_layer_attention(small_model, {DTI: original[DTI][:, :1], REVERSE_DTI: original[REVERSE_DTI]}, DTI)
        raise AssertionError("Stale attention was accepted")
    except ValueError:
        pass

    # Compare all split outputs against the actual training functions without importing its facade.
    training_ast = ast.parse((ROOT / "src/train.py").read_text(encoding="utf-8"))
    names = {"deduplicate_labeled_edges", "_check_binary_labels", "stratified_edge_split", "cold_node_split", "build_split"}
    selected_ast = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] +
                              [node for node in training_ast.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    training_namespace = {"torch": torch}
    exec(compile(ast.fix_missing_locations(selected_ast), "training_split_reference", "exec"), training_namespace)
    labeled = HeteroData()
    labeled[DTI].edge_index = torch.cartesian_prod(torch.arange(8), torch.arange(8)).t()
    labeled[DTI].edge_label = (labeled[DTI].edge_index.sum(0) % 2).long()
    for mode in ("random", "cold_drug", "cold_protein"):
        split = split_labeled_pairs(labeled, mode)
        training = training_namespace["build_split"](labeled, mode, 0.7, 0.15, 42)
        for i, name in enumerate(("train", "val", "test")):
            for offset, label in enumerate((1, 0)):
                assert torch.equal(split[name]["edge_index"][:, split[name]["labels"] == label], training[2*i+offset])

    class ToyTokenizer:
        pad_token_id, is_fast, name_or_path = 0, True, "test-tokenizer"
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3, 1]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
                    "special_tokens_mask": torch.tensor([[1, 0, 0, 1]])}
        def convert_ids_to_tokens(self, ids):
            return [str(i) for i in ids]

    class ToyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.tensor([[0.0], [1.0], [2.0], [3.0]]))
            self.config = SimpleNamespace(_name_or_path="test-encoder")
        def get_input_embeddings(self):
            return self.emb
        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids) ** 3)

    class ToyPair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))
            self.inference_lock = threading.RLock()
        def forward(self, features, edges, pair):
            return self.scale * features["drug"][pair[0]].sum(-1)

    toy = HeteroData()
    toy["drug"].x, toy["protein"].x = torch.tensor([[9.25]]), torch.ones(1, 1)
    toy[DTI].edge_index = torch.empty(2, 0, dtype=torch.long)
    toy_pair, encoder = ToyPair(), ToyEncoder()
    explainer = TokenExplainer(toy_pair, toy, "drug", encoder=encoder, tokenizer=ToyTokenizer())
    ig = explainer.attribute(0, 0, "CC", n_steps=2, max_steps=8, atol=1e-5, rtol=1e-5)
    assert ig["completeness_passed"] and abs(ig["delta"]) < 1e-5
    assert abs(ig["logit"] - 18.5) < 1e-5 and abs(ig["baseline_logit"] - 1.0) < 1e-5
    assert np.allclose(ig["token_scores"], [0, 4, 13.5, 0], atol=1e-5)
    assert toy_pair.scale.requires_grad and not encoder.emb._forward_hooks
    # A one-point quadrature fails for this cubic encoder; bounded refinement must recover.
    refined = explainer.attribute(0, 0, "CC", n_steps=1, max_steps=2, atol=1e-5, rtol=1e-5)
    assert [row["completeness_passed"] for row in refined["convergence_history"]] == [False, True]
    limited = explainer.attribute(0, 0, "CC", n_steps=1, atol=1e-5, rtol=1e-5)
    assert limited["convergence_status"] == "step_limit_reached"
    # Error cleanup must remove embedding hooks and restore model gradient flags.
    real_pool, calls = explainer._pool, [0]
    def failing_pool(ids, mask):
        calls[0] += 1
        if calls[0] >= 2:
            raise ValueError("Injected encoder failure")
        return real_pool(ids, mask)
    with patch.object(explainer, "_pool", failing_pool):
        try:
            explainer.attribute(0, 0, "CC", n_steps=2)
            raise AssertionError("Injected failure was ignored")
        except ValueError:
            pass
    assert not encoder.emb._forward_hooks and toy_pair.scale.requires_grad
    assert attribution_stability([0, 0], [0, 0])["top_k_overlap"] is None
    assert attribution_stability([1, -2, np.nan], [1, -2, np.nan], k=1)["top_k_overlap"] == 1

    # Isolate the projection rule: a merged token spans two atoms, with syntax-only mass separate.
    raw_projection = {"offsets": [(0, 0), (0, 2), (2, 4), (4, 5), (5, 6)],
        "special_mask": [True, False, False, False, False], "token_scores": np.array([0., 2., 3., 4., 5.]),
        "logit": 1., "prob": .7, "delta": 0., "method": "integrated_gradients",
        "completeness_passed": True, "convergence_status": "completeness_passed"}
    fake_explainer = SimpleNamespace(entity="drug", attribute=lambda *args, **kwargs: raw_projection)
    projected = map_attention_to_smiles_atoms(fake_explainer, 0, 0, "CC(=O)O")
    # Canonical CC(=O)O has a merged CC token, syntax tokens, and one uncovered oxygen.
    assert projected["multi_atom_token_count"] == 1
    assert np.allclose(projected["atom_scores"], [1, 1, 4, np.nan], equal_nan=True)
    assert projected["unassigned_mass"] == 8 and abs(projected["projection_mass_error"]) < 1e-12
    print("PASS: HGT parity/normalization, perturbation direction and masks, reproducibility, split parity, exact IG, adaptive limits, failure cleanup, stability, atom projection.")

    assert faithfulness_check(small_model, small, 0, k=1, protein_idx=0)["anchor"] == "drug"
    assert compare_attention_vs_perturbation(small_model, small, 0, protein_idx=0, max_neighbors=3)["attention_relation"] == REVERSE_DTI
    print("PASS: legacy pair APIs use incoming attention and fixed-pair logits.")

    for h in (0, 1):
        head_report = pair_faithfulness(small_model, small, 0, 0, anchor="protein", k_values=(1,), seeds=(0,), layer=0, head=h)
        with torch.no_grad():
            small_model.encode(small.x_dict, small.edge_index_dict)
        alpha = extract_layer_attention(small_model, small.edge_index_dict, DTI, layer=0)[:, h]
        ei = small[DTI].edge_index
        expected = {int(ei[0, i]): float(alpha[i]) for i in range(ei.size(1)) if int(ei[1, i]) == 0}
        assert all(abs(row["attention"] - expected[row["neighbor_idx"]]) < 1e-7 for row in head_report["ranking"])
    print("PASS: explicit layer/head selection preserves incoming attention weights.")

    # Drug conformers retain canonical atom indices and never fabricate missing IG scores.
    from utils.xai import render_drug_3d
    from rdkit import Chem
    for smiles in ("CCO", "CC(=O)Oc1ccccc1C(=O)O", "[Na+].CC(=O)[O-]"):
        preview = render_drug_3d(smiles)
        repeated = render_drug_3d(smiles)
        assert preview["molblock"] == repeated["molblock"]
        molecule = Chem.MolFromMolBlock(preview["molblock"])
        assert molecule.GetNumAtoms() == preview["atom_count"]
        assert np.isfinite(molecule.GetConformer().GetPositions()).all()
        scores = np.linspace(-1, 1, preview["atom_count"])
        scores[-1] = np.nan
        colored = render_drug_3d(smiles, scores, drug_id="<script>test</script>")
        assert colored["rows"][-1][2] is None
        assert "<script>test</script>" not in colored["html"]
    try:
        render_drug_3d("CCO", [1, 2])
        raise AssertionError("Mismatched drug score count was accepted")
    except ValueError:
        pass
    print("PASS: drug conformer reproducibility, finite coordinates, canonical atom mapping, unavailable scores, HTML escaping.")

    # Combined views must preserve a matched pose or place unrelated conformers apart.
    from utils.xai import render_protein_drug_3d, prepare_pdb_structure
    ethanol = render_drug_3d("CCO")
    molecule = Chem.MolFromMolBlock(ethanol["molblock"])
    position = molecule.GetConformer().GetAtomPosition(0)
    ligand_lines = [line for line in Chem.MolToPDBBlock(molecule).splitlines() if line.startswith("HETATM")]
    protein_line = f"ATOM    101  CA  ALA A   1    {position.x+3:8.3f}{position.y:8.3f}{position.z:8.3f}  1.00 20.00           C  "
    complex_fixture = prepare_pdb_structure("\n".join([protein_line] + ligand_lines + ["END"]))
    matched = render_protein_drug_3d(complex_fixture, "CCO", "A")
    assert matched["mode"] == "matched_complex"
    separate = render_protein_drug_3d(complex_fixture, "c1ccccc1", "A")
    assert separate["mode"] == "separate_conformers"
    separate_coordinates = Chem.MolFromMolBlock(separate["molblock"]).GetConformer().GetPositions()
    assert separate_coordinates[:, 0].min() >= position.x + 3 + 9.99
    assert "not a bound complex" in separate["note"]
    print("PASS: matching PDB ligand pose, rejection of different drugs, separate-conformer placement.")


if __name__ == "__main__":
    run_checks()
