"""Score a graph pair and export optional XAI visualizations as HTML."""

import json
from pathlib import Path
from urllib.request import urlopen

import torch
from utils.graph_viz import plot_graph_overview_3d, plot_node_subgraph_3d
from utils.xai import (
    DTI, TokenExplainer, compute_hypothetical_attention, extract_layer_attention,
    find_protein_structure, map_attention_to_protein_residues,
    map_attention_to_smiles_atoms, predict_pair, prepare_pdb_structure,
    render_drug_3d, render_pdb_pocket_3d, render_protein_drug_3d,
    render_residue_attribution_3d, render_unscored_protein_3d,
    top_attended_proteins_for_drug,
)
from utils.xai_workflow import ROOT, load_workflow, workflow_parser


def load_structure(args, protein_id):
    """Read a local structure or explicitly query a structure provider."""
    if args.local_pdb:
        return prepare_pdb_structure(args.local_pdb.read_text(encoding="utf-8")), args.chain
    if args.pdb_id:
        import re
        if not re.fullmatch(r"[A-Za-z0-9]{4}", args.pdb_id):
            raise ValueError("PDB ID must contain four alphanumeric characters.")
        with urlopen(f"https://files.rcsb.org/download/{args.pdb_id.upper()}.pdb", timeout=20) as response:
            content = response.read(10 * 1024 * 1024 + 1)
        if len(content) > 10 * 1024 * 1024:
            raise ValueError("PDB response exceeds 10 MB.")
        return prepare_pdb_structure(content.decode("utf-8")), args.chain
    if args.find_structure:
        if not args.sequence:
            raise ValueError("--find-structure requires the selected protein's --sequence.")
        resolved = find_protein_structure(protein_id, args.sequence, cache_dir=ROOT / "data/raw/structures")
        print({key: resolved[key] for key in ("provider", "structure_id", "chain", "coverage", "predicted")})
        return resolved["structure"], resolved["chain"]
    return None, args.chain


def run_demo(args):
    """Score a pair and save requested explanations and viewers."""
    context = load_workflow(args)
    data, model = context.data, context.model
    drug_idx, protein_idx = args.drug_idx, args.protein_idx
    drug_id = context.drug_ids.get(drug_idx, str(drug_idx))
    protein_id = context.protein_ids.get(protein_idx, str(protein_idx))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    # Pair scores use the unchanged training context. Candidate attention alone
    # uses a temporary edge and is neither causal nor atom/residue attribution.
    prediction = predict_pair(model, data, drug_idx, protein_idx)
    with torch.no_grad(), model.inference_lock:
        model.encode(data.x_dict, data.edge_index_dict)
        attention = extract_layer_attention(model, data.edge_index_dict, DTI).mean(-1)
    candidate, _ = compute_hypothetical_attention(model, data, drug_idx, protein_idx)
    neighbors = top_attended_proteins_for_drug(data, attention, drug_idx, k=10)
    report = dict(drug_id=drug_id, protein_id=protein_id, prediction=prediction,
        candidate_attention=float(candidate),
        neighbors=[dict(protein_id=context.protein_ids.get(index, str(index)), attention=float(weight))
                   for index, weight in neighbors])
    (output / "prediction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.graph_views:
        plot_node_subgraph_3d(data, attention, center_drug_idx=drug_idx,
            predicted_protein_idx=protein_idx, predicted_attn=candidate).write_html(output / "pair_graph.html")
        plot_graph_overview_3d(data, attention, max_drugs=15).write_html(output / "graph_overview.html")

    def save_view(name, result):
        """Save a standalone HTML viewer."""
        (output / name).write_text(result if isinstance(result, str) else result["html"], encoding="utf-8")

    def encoder(entity):
        """Prefer local encoder weights when present."""
        path = ROOT / f"data/raw/encoders/{entity}"
        return TokenExplainer(model, data, entity,
            hf_name=str(path) if (path / "model.safetensors").is_file() else None)

    residues = None
    protein_explainer = None
    # Exact source/encoder feature parity is mandatory. Signed IG explains the
    # pair logit relative to PAD embeddings; completeness is numerical only.
    if args.run_ig:
        if not (args.smiles or args.sequence):
            raise ValueError("--run-ig requires --smiles and/or --sequence.")
        if args.smiles:
            atoms = map_attention_to_smiles_atoms(encoder("drug"), drug_idx, protein_idx,
                args.smiles, n_steps=args.ig_steps, max_steps=args.max_ig_steps)
            print("Atom completeness:", atoms["raw"]["convergence_status"], atoms["raw"]["convergence_history"])
            print("Atom projection:", atoms["mapping_note"], "unassigned mass:", atoms["unassigned_mass"])
            save_view("drug_ig.html", render_drug_3d(atoms["canonical_smiles"], atoms["atom_scores"], drug_id=drug_id))
        if args.sequence:
            protein_explainer = encoder("protein")
            residues = map_attention_to_protein_residues(protein_explainer, drug_idx, protein_idx,
                args.sequence, n_steps=args.ig_steps, max_steps=args.max_ig_steps)
            print("Residue completeness:", residues["raw"]["convergence_status"], residues["raw"]["convergence_history"])
            print("Truncated from:", residues["truncated_from"])
    if args.smiles:
        # Generated drug conformers are not experimental or docked poses.
        save_view("drug.html", render_drug_3d(args.smiles, drug_id=drug_id))
    structure, chain = load_structure(args, protein_id)
    if structure is not None:
        save_view("protein.html", render_unscored_protein_3d(structure))
        if structure["ligands"]:
            for identity, ligand in structure["ligands"].items():
                print("Ligand:", identity, "heavy atoms:", len(ligand["serials"]))
            ligand_id = args.ligand_id or next(iter(structure["ligands"]))
            # Pocket colors encode geometric distance, not XAI or bond types.
            pocket = render_pdb_pocket_3d(structure, ligand_id, cutoff=4.5, show_labels=True)
            save_view("pocket.html", pocket)
            print("Pocket residues:", pocket["rows"])
        if args.smiles:
            save_view("protein_drug.html", render_protein_drug_3d(structure, args.smiles, chain,
                drug_id=drug_id, protein_id=protein_id, ligand_id=args.ligand_id))
        if residues is not None:
            save_view("protein_ig.html", render_residue_attribution_3d(structure,
                residues["sequence"], residues["residue_scores"], chain, protein_id, drug_id))
        if args.esm_attention:
            if not args.sequence:
                raise ValueError("--esm-attention requires --sequence.")
            protein_explainer = protein_explainer or encoder("protein")
            native = protein_explainer.residue_attention(args.sequence, protein_idx)
            # ESM attention is protein-only and is not pair-conditioned IG.
            save_view("protein_esm_attention.html", render_residue_attribution_3d(structure,
                native["sequence"], native["residue_scores"], chain, protein_id, drug_id,
                score_type="esm_attention"))
    elif args.esm_attention:
        raise ValueError("--esm-attention requires a local, downloaded, or resolved structure.")
    print(f"Outputs: {output}")


def main():
    """Run the source-only XAI demonstration."""
    parser = workflow_parser(__doc__)
    parser.add_argument("--drug-idx", type=int, default=0)
    parser.add_argument("--protein-idx", type=int, default=0)
    parser.add_argument("--smiles", default="")
    parser.add_argument("--sequence", default="")
    parser.add_argument("--graph-views", action="store_true")
    parser.add_argument("--run-ig", action="store_true")
    parser.add_argument("--ig-steps", type=int, default=128)
    parser.add_argument("--max-ig-steps", type=int, default=512)
    parser.add_argument("--esm-attention", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local-pdb", type=Path)
    source.add_argument("--pdb-id")
    source.add_argument("--find-structure", action="store_true")
    parser.add_argument("--chain", default="A")
    parser.add_argument("--ligand-id")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/xai_demo")
    run_demo(parser.parse_args())


if __name__ == "__main__":
    main()
