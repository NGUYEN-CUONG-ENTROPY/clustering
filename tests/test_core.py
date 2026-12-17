"""Unit and theoretical property tests for SpectACl core, extensions, and metrics."""

import numpy as np
from scipy import sparse

from src.data import generate_synthetic_dataset
from src.metrics import (
    clustering_accuracy,
    clustering_f_measure,
    compute_relative_deviation,
    evaluate_clustering,
)
from src.model import (
    RobustSpectralClustering,
    SpectACl,
    build_epsilon_graph,
    build_knn_graph,
    normalize_adjacency,
    rayleigh_quotient,
)
from src.model_extensions import AdaptiveSpectACl, build_snn_graph


def test_observation_1_and_split_density_bounds() -> None:
    """Verify Observation 1 (delta(|v|) >= |lambda|) and Split-SpectACl theorem
    (delta(v^+) >= lambda and delta(v^-) >= lambda for lambda > 0, W >= 0)."""
    ds = generate_synthetic_dataset("circles", n_samples=400, noise=0.08, random_state=42)
    assert ds.X is not None
    model = SpectACl(n_clusters=2, d=15, normalize=False, eig_which="LA", random_state=42)
    model.fit(ds.X)

    assert model.adjacency_ is not None
    assert model.eigenvalues_ is not None
    assert model.eigenvectors_ is not None
    W = model.adjacency_

    for k in range(len(model.eigenvalues_)):
        lam = model.eigenvalues_[k]
        v = model.eigenvectors_[:, k]
        u = np.abs(v)
        assert rayleigh_quotient(u, W) >= abs(lam) - 1e-6

        if lam > 1e-6:
            v_pos = np.maximum(v, 0.0)
            v_neg = np.maximum(-v, 0.0)
            if np.linalg.norm(v_pos) > 1e-8:
                assert rayleigh_quotient(v_pos, W) >= lam - 1e-6
            if np.linalg.norm(v_neg) > 1e-8:
                assert rayleigh_quotient(v_neg, W) >= lam - 1e-6


def test_split_spectacl_improves_noiseless_two_moons() -> None:
    """Verify Split-SpectACl beats vanilla SpectACl on noiseless Two Moons and
    SNN + fractional normalization + Split solves it completely."""
    ds = generate_synthetic_dataset("moons", n_samples=1500, noise=0.0, random_state=42)
    assert ds.X is not None
    abs_model = SpectACl(n_clusters=2, d=50, normalize=False, random_state=42)
    f1_abs = clustering_f_measure(ds.y, abs_model.fit_predict(ds.X))

    split_model = AdaptiveSpectACl(
        n_clusters=2,
        d=50,
        affinity="epsilon",
        alpha=0.0,
        projection="split",
        random_state=42,
    )
    f1_split = clustering_f_measure(ds.y, split_model.fit_predict(ds.X))
    assert f1_split > f1_abs + 0.10, f"Expected Split ({f1_split}) > Abs ({f1_abs}) + 0.10"

    snn_split = AdaptiveSpectACl(
        n_clusters=2,
        d=50,
        affinity="snn",
        n_neighbors=20,
        alpha=0.25,
        projection="split",
        power_p=1.0,
        random_state=42,
    )
    f1_snn_split = clustering_f_measure(ds.y, snn_split.fit_predict(ds.X))
    assert f1_snn_split > 0.99, f"Expected SNN+Split F1 > 0.99, got {f1_snn_split}"


def test_spectacl_solves_noisy_two_circles() -> None:
    """Verify vanilla SpectACl succeeds on noisy Two Circles (Figure 1)."""
    ds = generate_synthetic_dataset("circles", n_samples=1000, noise=0.10, random_state=42)
    assert ds.X is not None
    model = SpectACl(n_clusters=2, d=50, normalize=False, random_state=42)
    y_pred = model.fit_predict(ds.X)
    f1 = clustering_f_measure(ds.y, y_pred)
    assert f1 > 0.90, f"Expected SpectACl F1 > 0.90 on Two Circles, got {f1}"


def test_metrics_permutation_invariance_and_deviation() -> None:
    """Verify ACC, Macro F1, NMI, ARI are invariant under label permutations."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_perm = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1])
    assert abs(clustering_accuracy(y_true, y_perm) - 1.0) < 1e-12
    assert abs(clustering_f_measure(y_true, y_perm) - 1.0) < 1e-12
    metrics = evaluate_clustering(y_true, y_perm)
    assert abs(metrics["NMI"] - 1.0) < 1e-12
    assert abs(metrics["ARI"] - 1.0) < 1e-12
    assert abs(compute_relative_deviation(0.75, 0.50) - 50.0) < 1e-12


def test_isolated_nodes_normalization_and_precomputed_graph() -> None:
    """Verify normalize_adjacency handles isolated nodes cleanly without NaN/Inf."""
    W = sparse.csr_matrix(
        [[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float64
    )
    W_norm = normalize_adjacency(W, alpha=0.5)
    assert np.all(np.isfinite(W_norm.data))

    # Precomputed graph SpectACl
    ds = generate_synthetic_dataset("blobs", n_samples=300, noise=0.05, random_state=42)
    assert ds.X is not None
    W_knn = build_knn_graph(ds.X, n_neighbors=10)
    y_pred = SpectACl(n_clusters=3, d=20, normalize=True, affinity="precomputed", random_state=42).fit_predict(W_knn)
    assert clustering_f_measure(ds.y, y_pred) > 0.90


def test_snn_graph_and_rsc_baseline() -> None:
    """Verify SNN graph construction and RobustSpectralClustering run cleanly."""
    ds = generate_synthetic_dataset("blobs", n_samples=300, noise=0.08, random_state=42)
    assert ds.X is not None
    W_snn = build_snn_graph(ds.X, n_neighbors=15)
    assert W_snn.shape == (300, 300)
    assert (W_snn - W_snn.T).nnz == 0

    rsc = RobustSpectralClustering(n_clusters=3, n_neighbors=10, random_state=42)
    y_rsc = rsc.fit_predict(ds.X)
    assert clustering_f_measure(ds.y, y_rsc) > 0.85
