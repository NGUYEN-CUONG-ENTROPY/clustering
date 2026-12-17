# SpectACl: Critical Analysis, From-Scratch Reproduction & Extensions (AAAI-19)

**Course:** Data Mining and Applications (*Khai thác Dữ liệu và Ứng dụng*) — Clustering & Applications Project  
**Selected Paper:** S. Hess, W. Duivesteijn, P. Honysz, and K. Morik, *"The SpectACl of Nonconvex Clustering: A Spectral Approach to Density-Based Clustering,"* AAAI-19, pp. 3788–3795. ([paper/paper.pdf](paper/paper.pdf))  
**Report:** [Report.pdf](Report.pdf) (IEEE Conference format, formal academic Vietnamese, LaTeX source in [report/](report/))

---

## 1. Team Members & Equal Task Division (50% / 50%)

| Member | Student ID (MSSV) | Share | Owned Deliverables |
|---|---:|:---:|---|
| **Nguyễn Tiến Cường** | `24127337` | 50% | From-scratch core `src/model.py` (`SpectACl`, `SpectACl(N)`, `RSC`) & `src/metrics.py`; Notebook `01_main_experiments.py` (synthetic Figs. 1–5, real-world Tables 1–2 & Fig. 6, discrepancy analysis); IEEE LaTeX template setup & TikZ architecture diagram; Report Abstract, Sections I–III, and Section V-A; W&B main-experiment tracking & cross-review. |
| **Phạm Trần Anh Quân** | `24127226` | 50% | Data loaders `src/data.py`, extension models `src/model_extensions.py` (`Split-SpectACl`, fractional normalization $W_\alpha$, SNN/self-tuning graphs, diffusion power weighting $|\lambda_k|^p$, adaptive $d$), and `src/utils.py`; Notebooks `02_ablation_study.py` & `03_new_dataset.py` (Fashion-MNIST 10k & Cora); Report Section IV (Critical Analysis & Theorem 1 proof), Sections V-B, V-C, VI, and Appendix; W&B ablation/new-dataset tracking & cross-review. |

---

## 2. Experiment Index: Notebooks, Molab & Weights & Biases

**Public W&B Project:** `https://wandb.ai/<your-entity>/spectacl-clustering-repro` *(update `<your-entity>` after running `wandb sync`)*

| Notebook | Description | Owner | Molab Public Link | W&B Experiment Group |
|---|---|---|---|---|
| [notebooks/01_main_experiments.py](notebooks/01_main_experiments.py) | Core-Scope reproduction of Figs. 1–6 & Tables 1–2 (synthetic + Pulsar, Sloan, MNIST 10k, SNAP) + relative deviation & discrepancy diagnostics | Nguyễn Tiến Cường | *(Publish on [molab.marimo.io](https://molab.marimo.io) and paste link)* | `01_main_experiments` |
| [notebooks/02_ablation_study.py](notebooks/02_ablation_study.py) | 4 custom ablations: Split vs. Abs vs. Signed (`LA`/`LM`), Graph $\times$ $\alpha$ deconvolution + SNN, Power weighting $p$ & adaptive $d$, unified comparison | Phạm Trần Anh Quân | *(Publish on [molab.marimo.io](https://molab.marimo.io) and paste link)* | `02_ablation_study` |
| [notebooks/03_new_dataset.py](notebooks/03_new_dataset.py) | Unseen dataset generalization on Fashion-MNIST (10k) and Cora Citation Network (graph-only, feature-only, hybrid) | Phạm Trần Anh Quân | *(Publish on [molab.marimo.io](https://molab.marimo.io) and paste link)* | `03_new_dataset` |

---

## 3. Repository Structure

```text
clustering/
├── README.md                      # Project index, task split, setup guide, Molab/W&B links
├── Report.pdf                     # Compiled IEEEtran conference report (10–15 main pages)
├── requirements.txt               # Pinned Python dependencies (Python >= 3.9)
├── Makefile                       # Reproducible targets for tests, notebooks, and Report.pdf
├── paper/
│   └── paper.pdf                  # Original AAAI-19 SpectACl paper
├── src/
│   ├── __init__.py
│   ├── model.py                   # From-scratch SpectACl, SpectACl(N), and RSC
│   ├── model_extensions.py        # Split-SpectACl, SNN/self-tuning graphs, W_alpha, power-p & adaptive d
│   ├── metrics.py                 # ACC (Hungarian), Macro F1 (Hungarian), NMI, ARI, Silhouette, DBI, CHI
│   ├── data.py                    # Synthetic generators & auto-downloading real/unseen datasets
│   └── utils.py                   # Seeding, SHA-256 verification, W&B logger, IEEE plot styles
├── notebooks/
│   ├── 01_main_experiments.py     # marimo reactive notebook: main reproduction
│   ├── 02_ablation_study.py       # marimo reactive notebook: custom ablation studies
│   └── 03_new_dataset.py          # marimo reactive notebook: unseen datasets
├── tests/
│   └── test_core.py               # Unit & theoretical property tests (Observation 1, Split Theorem)
├── results/                       # Saved JSON benchmark outputs from clean notebook runs
└── report/                        # LaTeX source (IEEEtran conference class + TikZ + BibTeX)
```

---

## 4. Datasets & Provenance

All datasets download and cache automatically in `data/raw/` via [src/data.py](src/data.py) when running any notebook—no private API keys required.

| Dataset | Scope | Shape ($m \times n$, $r$) | Public Source & Version | SHA-256 (Raw Archive / File) |
|---|---|---|---|---|
| **Synthetic (Moons, Circles, Blobs)** | Main | $1{,}500 \times 2$, $r \in \{2,3\}$ | `scikit-learn` generators scaled to $[0,3]^2$ | Deterministic (`seeds=0..4, 42`) |
| **Pulsar (HTRU2)** | Main | $17{,}898 \times 8$, $r=2$ | [UCI ML Repository #372](https://archive.ics.uci.edu/static/public/372/htru2.zip) (fallback: OpenML `43377`) | `ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379` |
| **Sloan (SDSS DR14)** | Main | $10{,}000 \times 16$, $r=3$ | Public SDSS DR14 CSV mirror (`Skyserver_SQL2_27_2018`) | `3194c88b7be7d61983c36c50433428676f1e745b1c0f16904bfb554f2b013f66` |
| **MNIST (Core Scope 10k)** | Main | $10{,}000 \times 784$, $r=10$ | OpenML `mnist_784` (v1), stratified 10k from 60k train (`seed=42`) | Managed by `fetch_openml` |
| **SNAP Email-EU-core** | Main | $1{,}005$ nodes, $16{,}064$ edges, $r=42$ | [Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.txt.gz) | Edges: `4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f` <br> Labels: `e5abe5b4581a480032a63adcf2576c161785f45692642c6ebb0b1276f0f33669` |
| **Fashion-MNIST (10k)** | Unseen | $10{,}000 \times 784$, $r=10$ | OpenML `Fashion-MNIST` (v1, Xiao et al. 2017), stratified 10k (`seed=42`) | Managed by `fetch_openml` |
| **Cora Citation Network** | Unseen | $2{,}708$ nodes, $5{,}278$ edges, $1{,}433$ feats, $r=7$ | LINQS Cora (`cora.content` & `cora.cites` via `tkipf/pygcn`) | Content: `b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee` <br> Cites: `ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e` |

---

## 5. Installation & Reproducibility Guide

### Setup Environment (Python ≥ 3.9)
```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
*(Or with standard pip: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`)*

### Run Unit & Theoretical Verification Tests
```bash
.venv/bin/python -m pytest tests/test_core.py -v
```

### Run Marimo Notebooks Interactively or Headless
```bash
# Interactive marimo editor
.venv/bin/marimo edit notebooks/01_main_experiments.py

# Clean headless execution from scratch (regenerates results/*.json & report/figures/*.pdf)
.venv/bin/python notebooks/01_main_experiments.py
.venv/bin/python notebooks/02_ablation_study.py
.venv/bin/python notebooks/03_new_dataset.py
```

### Sync Runs to Public Weights & Biases Project
```bash
.venv/bin/wandb login
# Either sync already-recorded offline runs:
.venv/bin/wandb sync wandb/offline-run-*
# Or run live online tracking directly:
WANDB_MODE=online WANDB_PROJECT=spectacl-clustering-repro .venv/bin/python notebooks/01_main_experiments.py
```

### Build the IEEE Conference LaTeX Report (`Report.pdf`)
```bash
tectonic -X compile report/main.tex --outdir report
cp report/main.pdf Report.pdf
```
