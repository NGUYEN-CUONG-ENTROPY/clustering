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

**Public W&B Project:** [forge.coreweave.com/wandb/ptaquan2425-university-of-science-hcmus/spectacl-clustering-repro](https://forge.coreweave.com/wandb/ptaquan2425-university-of-science-hcmus/spectacl-clustering-repro/table) (all runs; W&B is now hosted on CoreWeave Forge)
> Each result row is one W&B run. To see one notebook's runs, open the project table and use **Group → Group** (or filter `Group = <name>`) with the group name from the last column.
>
> Molab links open a public read-only view of each notebook straight from this repository; **Fork this notebook and run** on that page runs it in the cloud.

| Notebook | Description | Owner | Molab Public Link | W&B Experiment Group |
|---|---|---|---|---|
| [notebooks/01_main_experiments.py](notebooks/01_main_experiments.py) | Reproduction of Figs. 1–6 & Tables 1–2 (synthetic + Pulsar, Sloan, full 60k MNIST, SNAP), relative deviation, and deviation diagnostics (µ fingerprint, density-matched ε, SNAP graph variants, LM vs. LA) | Nguyễn Tiến Cường | [Molab: 01_main_experiments](https://molab.marimo.io/github/NGUYEN-CUONG-ENTROPY/clustering/blob/main/notebooks/01_main_experiments.py) | [`01_main_experiments`](https://forge.coreweave.com/wandb/ptaquan2425-university-of-science-hcmus/spectacl-clustering-repro/table) (group `01_main_experiments`) |
| [notebooks/02_ablation_study.py](notebooks/02_ablation_study.py) | 5 custom ablations: Split vs. Abs vs. Signed (`LA`/`LM`), Graph $\times$ $\alpha$ + SNN, power weighting $p$ & adaptive $d$, unified comparison, memory/runtime scaling with `psutil` | Phạm Trần Anh Quân | [Molab: 02_ablation_study](https://molab.marimo.io/github/NGUYEN-CUONG-ENTROPY/clustering/blob/main/notebooks/02_ablation_study.py) | [`02_ablation_study`](https://forge.coreweave.com/wandb/ptaquan2425-university-of-science-hcmus/spectacl-clustering-repro/table) (group `02_ablation_study`) |
| [notebooks/03_new_dataset.py](notebooks/03_new_dataset.py) | Unseen dataset generalization on Fashion-MNIST (10k) and Cora Citation Network (graph-only, feature-only, hybrid) | Phạm Trần Anh Quân | [Molab: 03_new_dataset](https://molab.marimo.io/github/NGUYEN-CUONG-ENTROPY/clustering/blob/main/notebooks/03_new_dataset.py) | [`03_new_dataset`](https://forge.coreweave.com/wandb/ptaquan2425-university-of-science-hcmus/spectacl-clustering-repro/table) (group `03_new_dataset`) |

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
│   ├── metrics.py                 # ACC (Hungarian), Macro F1 (Hungarian), NMI, AMI, ARI, Silhouette, DBI, CHI
│   ├── data.py                    # Synthetic generators & auto-downloading real/unseen datasets
│   └── utils.py                   # Seeding, SHA-256, W&B logger, plot style, psutil memory monitor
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
| **Pulsar (HTRU2)** | Main | $17{,}898 \times 8$, $r=2$ (the paper lists $n=9$: 8 features + the class column) | [UCI ML Repository #372](https://archive.ics.uci.edu/static/public/372/htru2.zip) (fallback: OpenML `43377`) | `ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379` |
| **Sloan (SDSS DR14)** | Main | $10{,}000 \times 16$, $r=3$ | Public SDSS DR14 CSV mirror (`Skyserver_SQL2_27_2018`) | `3194c88b7be7d61983c36c50433428676f1e745b1c0f16904bfb554f2b013f66` |
| **MNIST** | Main | $60{,}000 \times 784$, $r=10$ (all training images, as in the paper; ablations use a stratified 10k subset) | OpenML `mnist_784` (v1), 60k training images; 10k ablation subset stratified with `seed=42` | OpenML file 52667 `mnist_784.arff.gz`: `fcf696ea15980a4052559fce79fc6aa6dbd2ccd2e9863f3fa16d56618ec7d344` |
| **SNAP Email-EU-core** | Main | $1{,}005$ nodes, $16{,}064$ edges, $r=42$ | [Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.txt.gz) | Edges: `4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f` <br> Labels: `e5abe5b4581a480032a63adcf2576c161785f45692642c6ebb0b1276f0f33669` |
| **Fashion-MNIST (10k)** | Unseen | $10{,}000 \times 784$, $r=10$ | OpenML `Fashion-MNIST` (v1, Xiao et al. 2017), stratified 10k (`seed=42`) | OpenML file 18238735 `Fashion-MNIST.arff.gz`: `1fc4653bb2c1b0db8165dd64ed1af89fedcfc38ed14634d3eaa4c026ec385259` |
| **Cora Citation Network** | Unseen | $2{,}708$ nodes, $5{,}278$ edges, $1{,}433$ feats, $r=7$ | LINQS Cora (`cora.content` & `cora.cites` via `tkipf/pygcn`) | Content: `b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee` <br> Cites: `ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e` |

---

## 5. Libraries and Where They Are Used

The paper's algorithm (graph construction, truncated eigendecomposition, projected embedding) and the RSC baseline are implemented in [src/model.py](src/model.py) with numpy/scipy only. scikit-learn supplies nearest-neighbour search, k-means (step 4 of SpectACl), the SC/DBSCAN baselines and the standard metrics. No code was copied from the authors of SpectACl or RSC.

| Library | Used for | Where |
|---|---|---|
| numpy, scipy | matrices, sparse graphs, ARPACK `eigsh`, Hungarian matching | `src/` |
| scikit-learn | `NearestNeighbors`, `KMeans`, `DBSCAN`, `SpectralClustering` (baselines), scalers, OpenML download, metrics | `src/`, notebooks |
| Python standard library | downloads (`urllib`), CSV/zip/gzip parsing | `src/data.py` |
| pandas | displaying and aggregating result tables only (no preprocessing) | notebooks |
| matplotlib | figures | notebooks, `src/utils.py` |
| marimo | notebooks | `notebooks/` |
| wandb | experiment tracking | `src/utils.py` (`WandBTracker`) |
| psutil | available-RAM check and peak-memory measurement in Ablation 5 only (approved by the instructor) | `src/utils.py` (`available_ram_gb`, `MemoryMonitor`), notebooks 01–02 |
| umap-learn | **not used** | – |
| pytest | unit tests | `tests/` |

Baselines: DBSCAN and SC come from scikit-learn as in the paper. RSC has no scikit-learn version, so it is re-implemented in `RobustSpectralClustering` from the algorithm description of Bojchevski et al. (KDD 2017), with that paper's default parameters (`nn=15, theta=20, m=0.5`, random-walk Laplacian, up to 50 rounds).

---

## 6. Known Deviations from the Paper

| Item | Paper | This repo | Why |
|---|---|---|---|
| Pulsar/Sloan scaling | not stated | `StandardScaler` (raw and MinMax tested in notebook 01) | Table 1's density µ is not reached with any scaling under the stated ε heuristic; see the µ-fingerprint table. |
| SNAP adjacency | not stated | binary undirected graph | Only `W = A + Aᵀ` with self-loops reproduces µ = 0.05 of Table 1; all variants are reported. |
| SC eigensolver on MNIST 60k | not stated | `eigen_solver="lobpcg"` (ARPACK elsewhere) | ARPACK's shift-invert mode factorises the 60k×60k Laplacian: > 3 GB RAM and > 20 min here. Both solvers give the same NMI on Sloan (0.2249). |
| Eigenvalue selection | Sec. 2: largest \|λ\| ; Sec. 3.1: "largest eigenvalues" | `LM` (largest \|λ\|), `LA` as diagnostic | Follows the formal definition in Sec. 2. |

---

## 7. Installation & Reproducibility Guide

### Setup (Python ≥ 3.9)

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Tests
```bash
python -m pytest tests -v        # run with the .venv interpreter
```

### Run the marimo notebooks
```bash
marimo edit notebooks/01_main_experiments.py        # interactive
python notebooks/01_main_experiments.py             # headless, regenerates results/*.json and report/figures/*
python notebooks/02_ablation_study.py
python notebooks/03_new_dataset.py
```
Every notebook fixes `SEED = 42` (synthetic grids use seeds 0–4) and downloads its data on first use into `data/raw/`.
Measured headless run times on an Intel i5-6200U (2 cores), 10 GB RAM, no GPU: see the table in Section 8.

### Weights & Biases
`WandBTracker` logs one W&B run per result row (config + metrics). It runs online when you are logged in (`wandb login` or `WANDB_API_KEY`), offline otherwise, and is skipped with `WANDB_DISABLED=true`.
```powershell
.\.venv\Scripts\wandb.exe login
$env:WANDB_MODE = "online"; $env:WANDB_PROJECT = "spectacl-clustering-repro"
.\.venv\Scripts\python.exe notebooks/01_main_experiments.py
# offline runs recorded earlier can be uploaded with:  wandb sync wandb/offline-run-*
```

### Molab
Any notebook in this public repository opens on Molab at `https://molab.marimo.io/github/NGUYEN-CUONG-ENTROPY/clustering/blob/main/notebooks/<notebook>.py` (links in Section 2). When a notebook runs on its own like this ("Fork this notebook and run"), its first cell downloads this public repository once (standard-library `urllib`) so that `src/` can be imported; the `# /// script` header at the top of each notebook lists the packages Molab installs.

### Build `Report.pdf`
The report uses XeTeX (`fontspec`) with the TeX Gyre fonts, which ship with every TeX distribution, so it builds the same way on Windows, Linux, macOS and Overleaf (choose the XeLaTeX compiler there). With [Tectonic](https://tectonic-typesetting.github.io) (0.17.0 used here):
```bash
tectonic -X compile report/main.tex --outdir report
cp report/main.pdf Report.pdf
```
The main body is 15 pages; references and the appendix follow, as the assignment allows.

---

## 8. Measured Run Times

Headless runs from a clean state on an Intel i5-6200U (2 cores / 4 threads), 10 GB RAM, no GPU, Python 3.13.5. Notebook 01 (with full 60k MNIST, W&B online) peaks at about 1.3 GB of extra RAM (DBSCAN on MNIST); the SpectACl ε-graph on MNIST 60k uses about 0.7 GB. The first run also downloads MNIST and Fashion-MNIST from OpenML.

| Notebook | Time |
|---|---|
| `01_main_experiments.py` | 25 min (about 15 min of it is MNIST 60k) |
| `02_ablation_study.py` | 12.5 min |
| `03_new_dataset.py` | 3.2 min |

