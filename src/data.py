"""Synthetic, real-world benchmark, and unseen dataset loaders for SpectACl.

Handles reproducible generation of synthetic benchmarks (Section 4.1 of Hess et al.,
AAAI 2019) as well as automatic downloading, local caching, SHA-256 verification,
and standardized preprocessing for:
- Real-world paper datasets: Pulsar (HTRU2), Sloan (SDSS DR14), MNIST (full 60k
  training split or a stratified subset), and SNAP Email-EU-core.
- Unseen datasets: Fashion-MNIST (10k) and Cora Citation Network.

Only the Python standard library (urllib, csv, gzip, zipfile), numpy, scipy and
scikit-learn are used here; no third-party preprocessing library is involved.

Owner: Phạm Trần Anh Quân (MSSV: 24127226)
"""

from __future__ import annotations

import csv
import gzip
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.datasets import fetch_openml, make_blobs, make_circles, make_moons
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from .utils import sha256_file


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

DATASET_URLS = {
    "pulsar_uci": "https://archive.ics.uci.edu/static/public/372/htru2.zip",
    "sloan_csv": (
        "https://raw.githubusercontent.com/igomezv/"
        "MACS_2021_ML_basics_neural_networks/main/data/"
        "Skyserver_SQL2_27_2018%206_51_39%20PM.csv"
    ),
    "snap_edges": "https://snap.stanford.edu/data/email-Eu-core.txt.gz",
    "snap_labels": "https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz",
    "cora_content": "https://raw.githubusercontent.com/tkipf/pygcn/master/data/cora/cora.content",
    "cora_cites": "https://raw.githubusercontent.com/tkipf/pygcn/master/data/cora/cora.cites",
}


@dataclass
class ClusteringDataset:
    """Container for a clustering dataset (feature-based and/or graph-based).

    Attributes
    ----------
    name : str
        Canonical dataset identifier.
    X : np.ndarray or None
        Feature matrix of shape (m, n), or None for pure graph datasets (SNAP).
    W : scipy.sparse.csr_matrix or None
        Precomputed symmetric unweighted adjacency matrix of shape (m, m) for
        network datasets (SNAP, Cora), or None for pure feature datasets.
    y : np.ndarray
        Integer ground-truth labels in {0, ..., n_clusters - 1}.
    n_clusters : int
        Number of ground-truth classes r.
    class_names : list of str or None
        Human-readable class names if available.
    metadata : dict
        Provenance information (source URL, version, preprocessing, SHA-256).
    """

    name: str
    X: Optional[np.ndarray]
    W: Optional[sparse.csr_matrix]
    y: np.ndarray
    n_clusters: int
    class_names: Optional[list[str]] = None
    metadata: Dict[str, str] = None  # type: ignore[assignment]


def _download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    """Download ``url`` to ``dest`` (standard library only) unless already cached.

    The file is first written to ``dest.part`` and renamed when complete, so an
    interrupted download never leaves a truncated file in the cache.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": "spectacl-repro/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=timeout) as resp, open(tmp, "wb") as out:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            out.write(block)
    tmp.replace(dest)
    return dest


def generate_synthetic_dataset(
    shape: Literal["moons", "circles", "blobs"],
    n_samples: int = 1500,
    noise: float = 0.1,
    random_state: int = 42,
    scale_range: Tuple[float, float] = (0.0, 3.0),
) -> ClusteringDataset:
    """Generate one of the three synthetic datasets from Section 4.1.

    Follows Hess et al. (AAAI 2019): m = 1500 points, Gaussian noise parameter,
    and coordinates scaled to [0, 3] (Section 4.1 Parameter Sensitivity, p. 6).

    Parameters
    ----------
    shape : {"moons", "circles", "blobs"}
        Synthetic cluster geometry.
    n_samples : int, default=1500
        Total number of points m.
    noise : float, default=0.1
        Noise level in [0.0, 0.25]. For blobs, maps linearly to cluster_std.
    random_state : int, default=42
        Random seed for deterministic generation.
    scale_range : tuple of (float, float), default=(0.0, 3.0)
        Target bounding box for MinMax scaling.

    Returns
    -------
    ClusteringDataset
        Synthetic dataset with feature matrix X in [0, 3]^2 and integer labels y.
    """
    if shape == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
        n_clusters = 2
    elif shape == "circles":
        X, y = make_circles(
            n_samples=n_samples, factor=0.5, noise=noise, random_state=random_state
        )
        n_clusters = 2
    elif shape == "blobs":
        # Replicate overlapping/noisy 3-blob regime matching scikit-learn noise scale
        cluster_std = max(0.02, noise * 2.2)
        X, y = make_blobs(
            n_samples=n_samples,
            centers=3,
            center_box=(-1.5, 1.5),
            cluster_std=cluster_std,
            random_state=random_state,
        )
        n_clusters = 3
    else:
        raise ValueError(f"Unknown synthetic shape: {shape}")

    X_scaled = MinMaxScaler(feature_range=scale_range).fit_transform(X).astype(np.float64)
    return ClusteringDataset(
        name=f"synthetic_{shape}_noise{noise:.3f}",
        X=X_scaled,
        W=None,
        y=y.astype(np.int64),
        n_clusters=n_clusters,
        class_names=[f"Cluster {i}" for i in range(n_clusters)],
        metadata={
            "source": "scikit-learn synthetic generator",
            "shape": shape,
            "noise": str(noise),
            "random_state": str(random_state),
            "scale_range": str(scale_range),
        },
    )


def load_pulsar(
    data_dir: Path = DEFAULT_DATA_DIR,
    scale: Literal["standard", "minmax", "none"] = "standard",
) -> ClusteringDataset:
    """Load the HTRU2 Pulsar dataset (m=17,898, n=8 features, r=2).

    Downloads from the official UCI ML Repository (with OpenML ID 43377 fallback).
    Table 1 of the paper lists n=9, which equals the 8 features plus the class
    column of the CSV; the label is never used as a feature here.

    Parameters
    ----------
    data_dir : Path
        Cache directory for raw downloaded files.
    scale : {"standard", "minmax", "none"}, default="standard"
        Feature scaling strategy.

    Returns
    -------
    ClusteringDataset
        Loaded Pulsar dataset with provenance metadata and SHA-256 hash.
    """
    zip_path = data_dir / "htru2.zip"
    checksum = ""
    source_used = DATASET_URLS["pulsar_uci"]
    try:
        _download_file(DATASET_URLS["pulsar_uci"], zip_path)
        checksum = sha256_file(zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as f:
                table = np.loadtxt(io.TextIOWrapper(f, encoding="utf-8"), delimiter=",")
        X = table[:, :-1].astype(np.float64)
        y = table[:, -1].astype(np.int64)
    except Exception:
        source_used = "OpenML data_id=43377 (Pulsar-Dataset-HTRU2)"
        bunch = fetch_openml(data_id=43377, as_frame=False, data_home=str(data_dir))
        X = np.asarray(bunch.data, dtype=np.float64)
        y = LabelEncoder().fit_transform(np.asarray(bunch.target).astype(str)).astype(np.int64)

    if scale == "standard":
        X = StandardScaler().fit_transform(X)
    elif scale == "minmax":
        X = MinMaxScaler().fit_transform(X)

    return ClusteringDataset(
        name="Pulsar",
        X=X.astype(np.float64),
        W=None,
        y=y,
        n_clusters=2,
        class_names=["Non-Pulsar", "Pulsar"],
        metadata={
            "source": source_used,
            "version": "HTRU2 (Lyon et al., 2016)",
            "scale": scale,
            "sha256": checksum,
        },
    )


def load_sloan(
    data_dir: Path = DEFAULT_DATA_DIR,
    scale: Literal["standard", "minmax", "none"] = "standard",
) -> ClusteringDataset:
    """Load the Sloan Digital Sky Survey DR14 dataset (m=10,000, n=16, r=3).

    Drops identifier column ``objid`` and target column ``class`` (STAR, GALAXY, QSO),
    retaining the 16 numerical astronomical measurement columns matching Table 1.

    Parameters
    ----------
    data_dir : Path
        Cache directory for raw downloaded CSV.
    scale : {"standard", "minmax", "none"}, default="standard"
        Feature scaling strategy.

    Returns
    -------
    ClusteringDataset
        Loaded Sloan dataset with provenance metadata and SHA-256 hash.
    """
    csv_path = data_dir / "sloan_dr14.csv"
    _download_file(DATASET_URLS["sloan_csv"], csv_path)
    checksum = sha256_file(csv_path)

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]
    class_idx = header.index("class")
    keep = [i for i, h in enumerate(header) if h not in ("objid", "class")]
    X = np.array([[float(r[i]) for i in keep] for r in rows], dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform([r[class_idx].strip() for r in rows]).astype(np.int64)

    if scale == "standard":
        X = StandardScaler().fit_transform(X)
    elif scale == "minmax":
        X = MinMaxScaler().fit_transform(X)

    return ClusteringDataset(
        name="Sloan",
        X=X.astype(np.float64),
        W=None,
        y=y,
        n_clusters=len(le.classes_),
        class_names=list(le.classes_),
        metadata={
            "source": DATASET_URLS["sloan_csv"],
            "version": "SDSS DR14 (10,000 samples)",
            "scale": scale,
            "features_count": str(X.shape[1]),
            "features": ",".join(header[i] for i in keep),
            "sha256": checksum,
        },
    )


def load_mnist(
    data_dir: Path = DEFAULT_DATA_DIR,
    n_samples: int = 60000,
    random_state: int = 42,
) -> ClusteringDataset:
    """Load MNIST (paper setting: the m=60,000 training images, n=784, r=10).

    Fetches ``mnist_784`` (v1) from OpenML via scikit-learn and scales pixel
    values to [0, 1]. With ``n_samples < 60000`` a deterministic stratified
    subset of the training images is returned (used for quick runs/ablations).

    Parameters
    ----------
    data_dir : Path
        Cache directory for OpenML download.
    n_samples : int, default=60000
        Number of images; 60000 (default) is the full training split of Table 1.
    random_state : int, default=42
        Random seed for deterministic stratified subsampling.

    Returns
    -------
    ClusteringDataset
        Loaded MNIST dataset with pixel features in [0, 1].
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(
        "mnist_784", version=1, as_frame=False, data_home=str(data_dir), parser="auto"
    )
    X_all = np.asarray(bunch.data[:60000], dtype=np.float32) / 255.0
    y_all = np.asarray(bunch.target[:60000]).astype(np.int64)

    if n_samples < len(X_all):
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=n_samples, random_state=random_state
        )
        idx, _ = next(splitter.split(X_all, y_all))
        X = X_all[idx]
        y = y_all[idx]
    else:
        X, y = X_all, y_all

    return ClusteringDataset(
        name="MNIST" if len(X) == 60000 else f"MNIST ({len(X)//1000}k)",
        X=X,
        W=None,
        y=y,
        n_clusters=10,
        class_names=[str(i) for i in range(10)],
        metadata={
            "source": "OpenML mnist_784 (version 1)",
            "subset": (
                "full 60k training split"
                if len(X) == 60000
                else f"stratified {len(X)} from 60k train (seed={random_state})"
            ),
            "scale": "pixels / 255.0 in [0, 1] (float32)",
        },
    )


def load_snap_email_eu(
    data_dir: Path = DEFAULT_DATA_DIR,
    weighting: Literal["binary", "count"] = "binary",
    self_loops: bool = False,
) -> ClusteringDataset:
    """Load the SNAP Email-EU-core network dataset (m=1,005, r=42, graph-only).

    Downloads the official SNAP edge list (25,571 directed edges, 642 of them
    self-loops) and the department labels, and builds a symmetric adjacency W.

    Parameters
    ----------
    data_dir : Path
        Cache directory for raw gzip files.
    weighting : {"binary", "count"}, default="binary"
        "binary": W = max(A, A^T), unweighted undirected graph (16,064 edges).
        "count": W = A + A^T, reciprocal e-mails weigh 2. Its mean weighted degree
        divided by m is 0.0506 +- 0.0598, the only variant that matches
        mu = 0.05 +- 0.06 in Table 1 of the paper (used in the deviation analysis).
    self_loops : bool, default=False
        Keep the self-loops of the raw edge list on the diagonal of W.

    Returns
    -------
    ClusteringDataset
        Pure graph dataset (X=None, W=sparse CSR adjacency matrix).
    """
    edges_path = data_dir / "email-Eu-core.txt.gz"
    labels_path = data_dir / "email-Eu-core-department-labels.txt.gz"
    _download_file(DATASET_URLS["snap_edges"], edges_path)
    _download_file(DATASET_URLS["snap_labels"], labels_path)

    with gzip.open(labels_path, "rt", encoding="utf-8") as f:
        label_pairs = [tuple(map(int, line.strip().split())) for line in f if line.strip()]
    label_pairs.sort(key=lambda t: t[0])
    node_ids = [n for n, _ in label_pairs]
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    raw_labels = np.array([lbl for _, lbl in label_pairs], dtype=np.int64)
    y = LabelEncoder().fit_transform(raw_labels).astype(np.int64)
    m = len(node_ids)

    rows, cols = [], []
    with gzip.open(edges_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            u_str, v_str = line.strip().split()[:2]
            u_id, v_id = int(u_str), int(v_str)
            if u_id in id_to_idx and v_id in id_to_idx:
                rows.append(id_to_idx[u_id])
                cols.append(id_to_idx[v_id])

    A = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(m, m), dtype=np.float64
    )
    A.data[:] = 1.0  # duplicate directed edges count once
    if weighting == "binary":
        W = A.maximum(A.T).tocsr()
    elif weighting == "count":
        W = (A + A.T).tocsr()
    else:
        raise ValueError(f"Unsupported weighting: {weighting}")
    if not self_loops:
        W.setdiag(0.0)
    W.eliminate_zeros()

    return ClusteringDataset(
        name="SNAP",
        X=None,
        W=W,
        y=y,
        n_clusters=len(np.unique(y)),
        class_names=[f"Dept {i}" for i in range(len(np.unique(y)))],
        metadata={
            "source": "Stanford SNAP email-Eu-core",
            "edges_url": DATASET_URLS["snap_edges"],
            "labels_url": DATASET_URLS["snap_labels"],
            "weighting": weighting,
            "self_loops": str(self_loops),
            "sha256_edges": sha256_file(edges_path),
            "sha256_labels": sha256_file(labels_path),
        },
    )


def load_fashion_mnist(
    data_dir: Path = DEFAULT_DATA_DIR,
    n_samples: int = 10000,
    random_state: int = 42,
) -> ClusteringDataset:
    """Load unseen dataset #1: stratified Fashion-MNIST (m=10,000, n=784, r=10).

    Parameters
    ----------
    data_dir : Path
        Cache directory for OpenML download.
    n_samples : int, default=10000
        Number of stratified samples drawn from the 60,000 training split.
    random_state : int, default=42
        Random seed for deterministic subsampling.

    Returns
    -------
    ClusteringDataset
        Fashion-MNIST dataset with pixel values in [0, 1] and 10 clothing labels.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(
        "Fashion-MNIST", version=1, as_frame=False, data_home=str(data_dir), parser="auto"
    )
    X_all = np.asarray(bunch.data[:60000], dtype=np.float32) / 255.0
    y_all = np.asarray(bunch.target[:60000]).astype(np.int64)

    if n_samples < len(X_all):
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=n_samples, random_state=random_state
        )
        idx, _ = next(splitter.split(X_all, y_all))
        X = X_all[idx]
        y = y_all[idx]
    else:
        X, y = X_all, y_all

    class_names = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]
    return ClusteringDataset(
        name=f"Fashion-MNIST ({len(X)//1000}k)",
        X=X.astype(np.float64),
        W=None,
        y=y,
        n_clusters=10,
        class_names=class_names,
        metadata={
            "source": "OpenML Fashion-MNIST (version 1, Xiao et al. 2017)",
            "subset": f"stratified {len(X)} from 60k train (seed={random_state})",
            "scale": "pixels / 255.0 in [0, 1]",
        },
    )


def load_cora(data_dir: Path = DEFAULT_DATA_DIR) -> ClusteringDataset:
    """Load unseen dataset #2: Cora Citation Network (m=2,708, n=1,433, r=7).

    Downloads the standard LINQS ``cora.content`` and ``cora.cites`` files
    (via the public ``tkipf/pygcn`` GitHub mirror), returning both the
    undirected citation adjacency matrix W and the binary bag-of-words feature
    matrix X (enabling both native graph and feature-graph comparisons).

    Parameters
    ----------
    data_dir : Path
        Cache directory for raw downloaded files.

    Returns
    -------
    ClusteringDataset
        Cora dataset with both feature matrix X and citation adjacency matrix W.
    """
    content_path = data_dir / "cora.content"
    cites_path = data_dir / "cora.cites"
    _download_file(DATASET_URLS["cora_content"], content_path)
    _download_file(DATASET_URLS["cora_cites"], cites_path)

    content_lines = content_path.read_text(encoding="utf-8").strip().splitlines()
    paper_ids: list[str] = []
    features: list[list[float]] = []
    raw_labels: list[str] = []
    for line in content_lines:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            parts = line.strip().split()
        paper_ids.append(parts[0])
        features.append([float(v) for v in parts[1:-1]])
        raw_labels.append(parts[-1])

    id_to_idx = {pid: i for i, pid in enumerate(paper_ids)}
    X = np.array(features, dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform(raw_labels).astype(np.int64)
    m = len(paper_ids)

    rows, cols = [], []
    for line in cites_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            parts = line.strip().split()
        if len(parts) >= 2 and parts[0] in id_to_idx and parts[1] in id_to_idx:
            u, v = id_to_idx[parts[0]], id_to_idx[parts[1]]
            if u != v:
                rows.extend([u, v])
                cols.extend([v, u])

    W = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(m, m),
        dtype=np.float64,
    )
    W.data[:] = 1.0
    W.setdiag(0.0)
    W.eliminate_zeros()

    return ClusteringDataset(
        name="Cora",
        X=X,
        W=W,
        y=y,
        n_clusters=len(le.classes_),
        class_names=list(le.classes_),
        metadata={
            "source_content": DATASET_URLS["cora_content"],
            "source_cites": DATASET_URLS["cora_cites"],
            "version": "LINQS Cora (Sen et al., 2008)",
            "nodes": str(m),
            "undirected_edges": str(W.nnz // 2),
            "sha256_content": sha256_file(content_path),
            "sha256_cites": sha256_file(cites_path),
        },
    )
