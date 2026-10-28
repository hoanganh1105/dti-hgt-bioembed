"""Export held-out XAI faithfulness and optional IG quality reports."""

import json
import os
from pathlib import Path
import torch
from utils.xai import DTI, TokenExplainer, map_attention_to_protein_residues
from utils.xai_workflow import ROOT, load_workflow, workflow_parser

# Attention is a destination-normalized heuristic, not biological causality.
# Test edges never enter the training context; perturbations remove both DTI directions.
# TP/TN/FP/FN cases form a small descriptive study at an uncalibrated 0.5 threshold.
# Missing groups and cold-start nodes without neighbors are reported explicitly.
# Signed drops measure support/inhibition; absolute changes measure sensitivity.
# LOO correlations cover the reported top neighborhood, not all graph edges.
# Invalid protein IDs cannot support protein-specific biological interpretations.
# IG checks exact source/encoder parity and uses a fixed PAD-embedding baseline.
# Completeness, ranking stability, and biological validity are separate questions.
# Undefined rankings, truncation, token projection loss, and errors stay explicit.


def run_evaluation(args):
    """Evaluate held-out cases using the unchanged training context."""
    context = load_workflow(args)
    raw_data, data, model = context.raw_data, context.data, context.model
    drug_ids, protein_ids = context.drug_ids, context.protein_ids
    DATA_PATH, MAPPINGS_PATH, CHECKPOINT_PATH = args.data, args.mappings, args.checkpoint
    SPLIT_MODE, GRAPH_VERSION, SEED = args.split, args.graph_version, args.seed
    TRAIN_RATIO, VAL_RATIO = args.train_ratio, args.val_ratio
    MODEL_CONFIG = context.model_config
    import hashlib
    import platform
    from importlib.metadata import version
    import numpy as np
    import pandas as pd
    from utils.xai import split_labeled_pairs, pair_faithfulness, attribution_stability

    REPORT_DIR = args.output_dir
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CASES_PER_GROUP = args.cases_per_group
    K_VALUES = (1, 3, 5)
    RANDOM_SEEDS = (0, 1, 2, 3, 4)
    ATTENTION_LAYER, ATTENTION_HEAD = -1, None  # None averages heads.

    def sha256_file(path):
        """Hash a local input without loading the entire file into memory."""
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    splits = split_labeled_pairs(raw_data, SPLIT_MODE, SEED, TRAIN_RATIO, VAL_RATIO)
    test_edges, test_labels = splits["test"]["edge_index"], splits["test"]["labels"]
    training_pairs = set(map(tuple, data[DTI].edge_index.t().tolist()))
    assert not training_pairs.intersection(map(tuple, test_edges.t().tolist())), "Test pairs leaked into training context."
    with torch.no_grad(), model.inference_lock:
        model.eval()
        logits = model(data.x_dict, data.edge_index_dict, test_edges).cpu()
    probabilities = logits.sigmoid().numpy()
    y = test_labels.cpu().numpy()
    predicted = probabilities >= 0.5
    cases = pd.DataFrame({"drug_idx": test_edges[0].cpu().numpy(),
                          "protein_idx": test_edges[1].cpu().numpy(), "label": y,
                          "logit": logits.numpy(), "probability": probabilities,
                          "group": np.where(y == 1, np.where(predicted, "TP", "FN"), np.where(predicted, "FP", "TN"))})
    cases["drug_id"] = cases.drug_idx.map(drug_ids)
    cases["protein_id"] = cases.protein_idx.map(protein_ids)
    cases.to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    selected_parts = [group.sample(n=min(CASES_PER_GROUP, len(group)), random_state=SEED)
                      for _, group in cases.groupby("group", sort=True)]
    selected_cases = pd.concat(selected_parts, ignore_index=True) if selected_parts else cases.copy()
    print("Available test groups:", cases.groupby("group").size().to_dict())
    print("Missing groups:", sorted(set(("TP", "TN", "FP", "FN")) - set(cases.group)))
    selected_cases["valid_protein_accession"] = selected_cases.protein_id.astype(str).str.fullmatch(r"[A-Z0-9]{6,10}(?:-[0-9]+)?")
    print("Invalid protein accessions in selected graph cases:", int((~selected_cases.valid_protein_accession).sum()))
    selected_cases.to_csv(REPORT_DIR / "selected_cases.csv", index=False)
    manifest = {"checkpoint": str(CHECKPOINT_PATH), "checkpoint_sha256": sha256_file(CHECKPOINT_PATH),
                "xai_module_sha256": sha256_file(ROOT / "src/utils/xai.py"),
                "evaluation_script_sha256": sha256_file(Path(__file__)),
                "workflow_module_sha256": sha256_file(ROOT / "src/utils/xai_workflow.py"),
                "graph_sha256": sha256_file(DATA_PATH), "mappings_sha256": sha256_file(MAPPINGS_PATH),
                "split": SPLIT_MODE, "seed": SEED, "train_ratio": TRAIN_RATIO, "val_ratio": VAL_RATIO,
                "graph_version": GRAPH_VERSION, "model_config": MODEL_CONFIG,
                "attention_layer": ATTENTION_LAYER, "attention_head": ATTENTION_HEAD,
                "k_values": K_VALUES, "random_seeds": RANDOM_SEEDS, "cases_per_group": CASES_PER_GROUP,
                "threshold": 0.5, "python": platform.python_version(),
                "packages": {name: version(name) for name in ("torch", "torch-geometric", "transformers", "numpy", "scipy")}}
    (REPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    faithfulness_results, faithfulness_rows, loo_rows = [], [], []
    for case in selected_cases.to_dict("records"):
        for anchor in ("drug", "protein"):
            result = pair_faithfulness(
                model, data, int(case["drug_idx"]), int(case["protein_idx"]), anchor=anchor,
                k_values=K_VALUES, seeds=RANDOM_SEEDS, layer=ATTENTION_LAYER, head=ATTENTION_HEAD,
            )
            result["group"] = case["group"]
            faithfulness_results.append(result)
            identity = {"drug_idx": result["drug_idx"], "protein_idx": result["protein_idx"],
                        "group": case["group"], "anchor": anchor, "n_neighbors": result["n_neighbors"]}
            faithfulness_rows.extend(dict(identity, **row) for row in result["rows"])
            loo_rows.extend(dict(identity, **row) for row in result["loo"])
            print(case["group"], case["drug_id"], case["protein_id"], anchor, result["status"], result["n_neighbors"])
    (REPORT_DIR / "faithfulness.json").write_text(json.dumps(faithfulness_results, indent=2, allow_nan=False), encoding="utf-8")
    faithfulness_df = pd.DataFrame(faithfulness_rows)
    faithfulness_df.to_csv(REPORT_DIR / "faithfulness.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(REPORT_DIR / "attention_loo.csv", index=False)
    # Repeated random trials are summarized within each case first.
    if not faithfulness_df.empty:
        case_summary = faithfulness_df.groupby(
            ["drug_idx", "protein_idx", "group", "anchor", "n_neighbors", "strategy", "operation", "requested_k", "effective_k"], as_index=False
        ).agg(mean_absolute_change=("absolute_logit_change", "mean"),
              mean_signed_drop=("signed_logit_drop", "mean"),
              seed_std=("absolute_logit_change", "std"), trials=("absolute_logit_change", "size"))
        case_summary.to_csv(REPORT_DIR / "faithfulness_case_summary.csv", index=False)
        print(case_summary.to_string(index=False))
        # Descriptive only: cases are not independent population samples.
        print(case_summary.groupby(["anchor", "strategy", "operation", "requested_k"])["mean_absolute_change"].agg(["mean", "count"]))
    else:
        print("No selected endpoint has DTI training neighbors; graph-attention faithfulness is unavailable.")
    RUN_IG_BENCHMARK = args.run_ig
    IG_CASE_LIMIT = args.ig_case_limit
    IG_STEP_COUNTS = tuple(args.ig_steps)

    if RUN_IG_BENCHMARK:
        from rdkit import Chem
        raw_path = Path(os.environ.get("DTI_RAW_DATA_PATH", ROOT / "data/raw/dti_raw.csv"))
        source_data = pd.read_csv(raw_path)
        print("Raw columns:", source_data.columns.tolist())
        # Project raw schema: Drug, Target are source texts; Target_ID is UniProt.
        required = {"Drug", "Target", "Target_ID"}
        if not required <= set(source_data.columns):
            raise ValueError(f"Expected raw columns {required}; inspect the printed schema.")
        source_sequences = {}
        for row in source_data[["Drug", "Target", "Target_ID"]].itertuples(index=False, name=None):
            smiles, sequence, identity = row
            if not all(isinstance(value, str) for value in row):
                continue
            sequence = "".join(sequence.split()).upper().rstrip("*")
            if 10 <= len(sequence) <= 1024 and set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY") and Chem.MolFromSmiles(smiles) is not None:
                source_sequences.setdefault(identity.strip(), sequence)
        local_encoder = ROOT / "data/raw/encoders/protein"
        protein_explainer = TokenExplainer(model, data, "protein", hf_name=str(local_encoder) if (local_encoder / "model.safetensors").is_file() else None)
        manifest["ig"] = {"step_counts": IG_STEP_COUNTS, "case_limit": IG_CASE_LIMIT, "source_file_sha256": sha256_file(raw_path),
                          "local_encoder_sha256": sha256_file(local_encoder / "model.safetensors") if (local_encoder / "model.safetensors").is_file() else None}
        (REPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        ig_records = []
        for case in selected_cases.head(IG_CASE_LIMIT).to_dict("records"):
            entry = {"drug_idx": int(case["drug_idx"]), "protein_idx": int(case["protein_idx"]),
                     "group": case["group"], "protein_id": case["protein_id"], "runs": []}
            previous = None
            try:
                sequence = source_sequences[case["protein_id"]]
                for count in IG_STEP_COUNTS:
                    result = map_attention_to_protein_residues(protein_explainer, entry["drug_idx"], entry["protein_idx"], sequence, n_steps=count)
                    raw = result["raw"]
                    stability = attribution_stability(previous, result["residue_scores"]) if previous is not None else None
                    scores = [float(value) if np.isfinite(value) else None for value in result["residue_scores"]]
                    entry["runs"].append({"n_steps": count, "logit": raw["logit"],
                        "baseline_logit": raw["baseline_logit"], "delta": raw["delta"],
                        "relative_delta": raw["relative_delta"], "completeness_passed": raw["completeness_passed"],
                        "atol": raw["completeness_atol"], "rtol": raw["completeness_rtol"],
                        "status": raw["convergence_status"], "stability": stability,
                        "coverage": result["coverage_fraction"], "residue_scores": scores,
                        "encoder_name": raw["encoder_name"], "encoder_revision": raw["encoder_revision"],
                        "source_sha256": raw["source_sha256"], "baseline": raw["baseline"],
                        "max_length": raw["max_length"], "quadrature": raw["quadrature"]})
                    previous = result["residue_scores"]
                entry["status"] = "completed"
            except (ValueError, KeyError, OSError) as error:
                entry.update(status="failed", error=str(error))
            ig_records.append(entry)
            print(entry["protein_id"], entry["status"])
        (REPORT_DIR / "ig_quality.json").write_text(json.dumps(ig_records, indent=2, allow_nan=False), encoding="utf-8")
        print(pd.DataFrame([{**{k: v for k, v in entry.items() if k != "runs"}, **run}
                              for entry in ig_records for run in entry["runs"]]).drop(columns=["residue_scores"], errors="ignore"))
    else:
        print("Use --run-ig to run bounded encoder attribution checks.")

def main():
    """Run the quantitative XAI command."""
    parser = workflow_parser(__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/xai_evaluation")
    parser.add_argument("--cases-per-group", type=int, default=2)
    parser.add_argument("--run-ig", action="store_true", help="Enable costly encoder gradient passes.")
    parser.add_argument("--ig-case-limit", type=int, default=1)
    parser.add_argument("--ig-steps", type=int, nargs="+", default=[64, 128, 256])
    args = parser.parse_args()
    if args.cases_per_group < 1 or args.ig_case_limit < 1 or min(args.ig_steps) < 1:
        parser.error("Case limits and IG steps must be positive.")
    run_evaluation(args)


if __name__ == "__main__":
    main()
