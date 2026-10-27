# 🧬 Heterogeneous Knowledge Graph Transformer with Bio-Language Embeddings for Drug-Target Interaction Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.3%2B-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Official Repository for the Biomedical AI Project:**
> *Dự đoán tương tác Thuốc - Mục tiêu Sinh học trên Đồ thị Dị thể Tri thức bằng Heterogeneous Graph Transformer kết hợp Bio-Embeddings.*

---

## 📌 Overview

Predicting **Drug-Target Interactions (DTI)** is a critical task in modern drug discovery and virtual screening. Traditional graph-based approaches often model biomedical networks as homogeneous graphs, potentially losing important semantic information associated with different entity and relation types.

This project proposes a **Heterogeneous Knowledge Graph (HKG)** framework that combines pretrained biomedical language models with a **Heterogeneous Graph Transformer (HGT)** to predict drug-target interactions.

The framework integrates:

1. **Multi-modal Bio-Embeddings**
   Offline feature representations extracted from pretrained foundation models:

   * **ChemBERTa** for molecular/SMILES representations.
   * **ESM-2** for protein sequence representations.
   * **Morgan Fingerprints** for complementary molecular structural features.

2. **Heterogeneous Graph Transformer (HGT)**
   Type-aware attention mechanisms are used to model complex interactions among different biomedical entities and relation types.

3. **Cold-Start Evaluation**
   The framework evaluates model robustness when encountering previously unseen drugs or target proteins.

4. **Explainable AI (XAI)**
   Attention-based analysis is explored to provide interpretable insights into predicted drug-target interactions.

---

## 🏗️ Framework Architecture

```text
                         ┌─────────────────────┐
                         │    Raw Input Data   │
                         └──────────┬──────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
                    ▼                               ▼
             Drug SMILES                    Protein Sequences
                    │                               │
                    ▼                               ▼
             ┌────────────┐                   ┌────────────┐
             │ ChemBERTa  │                   │   ESM-2    │
             └─────┬──────┘                   └─────┬──────┘
                    │                               │
                    ▼                               ▼
             Molecular Features              Protein Features
                    │                               │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Multi-modal Node    │
                         │    Embeddings       │
                         └──────────┬──────────┘
                                    │
                                    ▼
              ┌─────────────────────────────────────────┐
              │   Heterogeneous Knowledge Graph (PyG)  │
              │                                         │
              │ Nodes:                                   │
              │   • Drug                                 │
              │   • Target                               │
              │   • Disease                              │
              │   • Side-Effect                          │
              │                                         │
              │ Edges:                                   │
              │   • Interacts                            │
              │   • Synergy                              │
              │   • Treats                               │
              │   • Associated                            │
              └────────────────────┬────────────────────┘
                                   │
                                   ▼
                       ┌──────────────────────┐
                       │ Heterogeneous Graph  │
                       │    Transformer       │
                       │       (HGT)          │
                       └──────────┬───────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │ Bilinear Link Prediction│
                    │          + XAI          │
                    └─────────────────────────┘
```

---

## 📂 Repository Structure

```text
dti-hgt-bioembed/
│
├── data/
│   ├── raw/                    # Raw biomedical datasets
│   │   ├── biosnap/
│   │   ├── bindingdb/
│   │   └── drugbank/
│   │
│   ├── processed/              # Preprocessed data and embeddings
│   │   └── *.pt
│   │
│   └── dummy/                  # Synthetic data for development/testing
│
├── src/
│   ├── data/
│   │   ├── loaders/            # Dataset loaders and preprocessing
│   │   └── extractors.py       # ChemBERTa / ESM-2 feature extraction
│   │
│   ├── models/
│   │   ├── hgt.py              # HGT model
│   │   ├── rgcn.py             # RGCN baseline
│   │   └── han.py              # HAN baseline
│   │
│   └── utils/
│       ├── metrics.py          # Evaluation metrics
│       └── xai.py              # Explainability utilities
│
├── app/
│   └── app.py                  # Interactive demo application
│
├── configs/
│   └── config.yaml             # Experiment configuration
│
├── notebooks/
│   └── ...                     # Colab / Kaggle notebooks
│
├── checkpoints/
│   └── ...                     # Saved model checkpoints
│
├── train.py                    # Main training pipeline
├── evaluate.py                 # Evaluation and cold-start testing
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md                   # Project documentation
```

---

# 🚀 Quick Start

## 1. Prerequisites

Recommended environment:

* Python **3.10+**
* PyTorch **2.0+**
* PyTorch Geometric **2.3+**
* CUDA-enabled GPU recommended
* Google Colab / Kaggle T4 GPU supported

---

## 2. Clone the Repository

```bash
git clone https://github.com/your-username/dti-hgt-bioembed.git
cd dti-hgt-bioembed
```

---

## 3. Create a Virtual Environment

### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** For GPU training, make sure your PyTorch installation is compatible with your CUDA version.

---

# 🧬 Feature Extraction

The project uses pretrained biomedical foundation models to generate node-level representations.

### Drug Representation

Drug molecules are represented using:

* **ChemBERTa** embeddings from SMILES strings.
* **Morgan Fingerprints** as complementary molecular structural descriptors.

### Protein Representation

Protein targets are represented using:

* **ESM-2** embeddings extracted from protein sequences.

The extracted representations are stored locally so that feature extraction does not need to be repeated during every training run.

Run:

```bash
python src/data/extractors.py \
    --dataset biosnap \
    --output_dir data/processed/
```

After extraction, the resulting tensors are stored under:

```text
data/processed/
```

---

# 🧠 Model Training

Train the proposed **Heterogeneous Graph Transformer (HGT)** model:

```bash
python train.py \
    --config configs/config.yaml \
    --device cuda
```

For CPU-only training:

```bash
python train.py \
    --config configs/config.yaml \
    --device cpu
```

The training pipeline includes:

* Heterogeneous graph construction.
* Node feature loading.
* HGT-based message passing.
* Drug-target link prediction.
* Validation monitoring.
* Model checkpointing.

The best model checkpoint is saved under:

```text
checkpoints/
```

---

# 📊 Evaluation

The framework evaluates DTI prediction under multiple data-splitting scenarios.

## Evaluation Scenarios

### S1 - Warm-Start

A standard random link split is used.

Both drugs and targets may have appeared during training, while the model is evaluated on unseen interaction edges.

```text
Training:
Drug A ── Target 1
Drug B ── Target 2
Drug C ── Target 3

Testing:
Drug A ── Target 2
Drug B ── Target 3
```

---

### S2 - Drug Cold-Start

The model is evaluated on **drugs that are completely unseen during training**.

```text
Training:
Drug A ── Target 1
Drug B ── Target 2
Drug C ── Target 3

Testing:
Drug X ── Target 1
Drug X ── Target 2
```

This scenario evaluates whether molecular representations can generalize to newly introduced compounds.

---

### S3 - Target Cold-Start

The model is evaluated on **protein targets that are completely unseen during training**.

```text
Training:
Drug A ── Target 1
Drug B ── Target 2
Drug C ── Target 3

Testing:
Drug A ── Target X
Drug B ── Target X
```

This scenario evaluates whether protein sequence representations can support generalization to previously unseen targets.

---

## Run Evaluation

Example:

```bash
python evaluate.py \
    --checkpoint checkpoints/best_hgt_model.pt \
    --scenario S2
```

Available scenarios:

```text
S1  Warm-start
S2  Drug Cold-start
S3  Target Cold-start
```

---

# 📈 Evaluation Metrics

The model is evaluated using:

| Metric       | Description                                            |
| ------------ | ------------------------------------------------------ |
| **ROC-AUC**  | Area under the Receiver Operating Characteristic curve |
| **PR-AUC**   | Area under the Precision-Recall curve                  |
| **F1-Score** | Harmonic mean of precision and recall                  |

Results will be reported separately for each evaluation scenario.

| Scenario               | Model | Feature Embeddings | ROC-AUC |  PR-AUC | F1-Score |
| ---------------------- | ----- | ------------------ | ------: | ------: | -------: |
| S1 - Warm-start        | HGT   | ChemBERTa + ESM-2  | Pending | Pending |  Pending |
| S2 - Drug Cold-start   | HGT   | ChemBERTa + ESM-2  | Pending | Pending |  Pending |
| S3 - Target Cold-start | HGT   | ChemBERTa + ESM-2  | Pending | Pending |  Pending |

> **Note:** Numerical results will be updated after the final experiments are completed.

---

# 🔬 Baselines

To assess the effectiveness of the proposed HGT architecture, the repository also supports baseline graph neural network architectures, including:

* **RGCN - Relational Graph Convolutional Network**
* **HAN - Heterogeneous Graph Attention Network**
* **HGT - Heterogeneous Graph Transformer (Proposed)**

The baselines can be evaluated using the same datasets, features, splits, and metrics for a fair comparison.

---

# 🔍 Explainable AI

The project includes an XAI component for analyzing model predictions and attention patterns.

The objective is to inspect model behavior for predicted drug-target interactions. Attention and Integrated Gradients are model diagnostics; they do not establish causality or a validated binding site. The XAI notebook records checkpoint, graph, mapping, and source hashes and supports a reproducible held-out case study.

Potential analyses include:

* Drug-target attention scores.
* Important neighboring entities.
* Relation-specific contributions.
* Molecular feature importance.
* Protein representation analysis.

SMILES token scores are projected onto atoms by character overlap, so an atom score is an approximate visualization of token attribution rather than an independently computed atom attribution. Attribution stability and completeness must be reviewed for each case.

The XAI utilities are located at:

```text
src/utils/xai.py
```

---

# 🌐 Web Demo

An interactive demonstration application is provided using **Gradio/Streamlit**.

Run:

```bash
python app/app.py
```

To serve the masked-edge S2 HGT checkpoint and display metrics tied to that exact checkpoint (PowerShell):

```powershell
$env:DTI_CHECKPOINT_PATH = "experiments/baselines/checkpoints_masked_s1s2_3seeds/seed42/S2_hgt.pt"
$env:DTI_GRAPH_VERSION = "v2"
$env:DTI_METRICS_PATH = "experiments/baselines/metrics_masked_s1s2_3seeds.json"
$env:DTI_DECODER = "concat_mlp"
python app/app.py
```

The app reads architecture settings and the validation-selected decision threshold from the checkpoint when present; use `DTI_DECISION_THRESHOLD` only to override it.

The demo is designed to provide:

* Drug-target interaction prediction.
* Prediction scores.
* Drug and target information.
* Attention-weight visualization.
* Basic model interpretability.

---

# ⚙️ Configuration

Experiment hyperparameters are managed through YAML configuration files.

Example:

```text
configs/config.yaml
```

Typical configuration parameters include:

```yaml
model:
  hidden_dim: 256
  num_layers: 3
  num_heads: 4
  dropout: 0.2

training:
  epochs: 100
  batch_size: 256
  learning_rate: 0.001

evaluation:
  metrics:
    - roc_auc
    - pr_auc
    - f1
```

> The exact configuration may be adjusted depending on the dataset and available GPU memory.

---

# 🧪 Reproducibility

To improve reproducibility, experiments should record:

* Dataset version.
* Train/validation/test split.
* Random seed.
* Model configuration.
* Feature extraction model/version.
* PyTorch and PyG versions.
* GPU/CUDA environment.

Recommended practice:

```text
Experiment
├── Dataset
├── Split
├── Feature configuration
├── Model configuration
├── Random seed
└── Evaluation results
```

---

# 📚 Datasets

The current workspace includes the phase-1 raw inputs and a prebuilt graph. The source archives contain:

* `data/raw/dti_raw.csv`, `ddi_raw.csv`, `gda_raw.csv`, and `ppi_raw.csv`.
* `data/raw/bindingdb_kd.tab`.
* `data/processed/real_hetero_data.pt`, with its source copy, entity mappings, summary, plots, and data report under `data/processed/data_v3/`.

The supplied graph contains 9,932 drugs, 946 proteins, and 1,707 diseases, with 36,642 labeled DTI pairs. Raw and processed datasets are excluded from Git by `.gitignore`; use the supplied archives to restore them in another checkout. Confirm each source dataset's license before redistribution.

After downloading and preprocessing, place the data under:

```text
data/raw/
```

---

# 👥 Contributors & Task Allocation

This project is developed by students from the **Talent Program - Computer Science**,
**Ho Chi Minh City University of Technology (HCMUT)**.

| Contributor               | Role                                 | Main Responsibilities                                                 |
| ------------------------- | ------------------------------------ | --------------------------------------------------------------------- |
| **Huỳnh Hoàng Anh**       | Lead Data & Feature Engineer         | `src/data/`, data preprocessing, ChemBERTa / ESM-2 feature extraction |
| **Huỳnh Tấn Tiến**        | Core Model Architect & Training Lead | `src/models/`, HGT architecture, `train.py`                           |
| **Phạm Lưu Bang**         | Experiment & Evaluation Lead         | `evaluate.py`, `src/utils/metrics.py`, experimental analysis          |
| **Lương Hoàng Vĩnh Tiến** | XAI, Demo & Technical Report Lead    | `app/`, `src/utils/xai.py`, visualization and technical report        |

---

# 🗺️ Project Roadmap

* [x] Project architecture design
* [x] Heterogeneous graph formulation
* [x] Biomedical feature extraction pipeline
* [x] ChemBERTa integration
* [x] ESM-2 integration
* [x] HGT model implementation
* [x] Baseline model implementation
* [ ] Complete large-scale experiments
* [ ] Warm-start evaluation
* [ ] Drug cold-start evaluation
* [ ] Target cold-start evaluation
* [ ] Ablation studies
* [x] Leakage-safe baseline/ablation protocol and validation-selected threshold implementation
* [ ] Run protocol-v3 experiments and publish multi-seed results
* [ ] Expand XAI case study and review IG convergence
* [ ] Web demo refinement
* [ ] Final technical report

---

# 📖 Citation

If you use this project, its ideas, or implementation in your research, please cite:

```bibtex
@misc{dti_hgt_bioembed_2026,
  author       = {
    Huynh, Hoang Anh and
    Huynh, Tan Tien and
    Pham, Luu Bang and
    Luong, Hoang Vinh Tien
  },
  title        = {
    Heterogeneous Knowledge Graph Transformer with
    Bio-Language Embeddings for Drug-Target Interaction Prediction
  },
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub Repository},
  howpublished = {
    \url{https://github.com/your-username/dti-hgt-bioembed}
  }
}
```

---

# 📄 License

This project is released under the **MIT License**.

See [`LICENSE`](LICENSE) for more information.

---

# ⭐ Acknowledgements

This project builds upon several open-source technologies and pretrained biomedical models, including:

* PyTorch
* PyTorch Geometric
* Hugging Face Transformers
* ChemBERTa
* ESM-2
* BioSNAP
* BindingDB
* DrugBank

We thank the authors and communities behind these resources for making them available to the research community.

---

<p align="center">
  🧬 <b>Heterogeneous Knowledge Graph + Bio-Language Embeddings</b><br>
  <i>Towards robust and interpretable Drug-Target Interaction Prediction</i>
</p>
