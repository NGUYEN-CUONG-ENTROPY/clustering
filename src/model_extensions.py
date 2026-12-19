"""Extensions and ablation variants for SpectACl.

Implements:
1. Split-SpectACl: Sign-preserving nonnegative embedding [V+ Lambda_+^p, V- Lambda_+^p]
   resolving opposite-sign cluster collapse (e.g., noiseless Two Moons) while
   satisfying delta(v^+, W) >= lambda and delta(v^-, W) >= lambda for lambda > 0, W >= 0.
2. Adaptive graph constructions: Shared Nearest Neighbor (SNN) Jaccard graph and
   Zelnik-Manor & Perona self-tuning local-scale k-NN graph.
3. Fractional symmetric normalization W_alpha = D^{-alpha} W D^{-alpha}, alpha in [0, 0.5].
4. Power-sharpened spectral weighting (|lambda_k|^p, linking p = t/2 to t-step
   diffusion W^t) and automatic spectral dimensionality selection (energy / eigengap).

Owner: Phạm Trần Anh Quân (MSSV: 24127226)
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from .model import (
    ArrayLike,
    _truncated_eigendecomposition,
    build_epsilon_graph,
    build_knn_graph,
    compute_average_density,
    normalize_adjacency,
)


def build_snn_graph(
    X: np.ndarray,
    n_neighbors: int = 20,
    min_shared: int = 1,
    jaccard: bool = True,
    metric: str = "euclidean",
) -> sparse.csr_matrix:
    """Construct a Shared Nearest Neighbor (SNN) weighted symmetric graph.

    Two points are connected with edge weight proportional to the number of
    shared k-nearest neighbors, naturally suppressing sparse noise bridges
    while adapting to high-dimensional manifolds.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    n_neighbors : int, default=20
        Neighborhood size k for initial directed k-NN sets.
    min_shared : int, default=1
        Minimum number of shared neighbors required to retain an edge.
    jaccard : bool, default=True
        If True, normalizes shared counts S_jl into Jaccard similarity
        S_jl / (2*k - S_jl) in (0, 1]; otherwise uses S_jl / k.
    metric : str, default="euclidean"
        Distance metric for k-NN search.

    Returns
    -------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric nonnegative SNN adjacency matrix with zero diagonal.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    m = X_arr.shape[0]
    k_eff = min(n_neighbors, m - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric, n_jobs=-1)
    nn.fit(X_arr)
    _, indices = nn.kneighbors(X_arr)

    row_idx = np.repeat(np.arange(m, dtype=np.int32), k_eff)
    col_list = [indices[i][indices[i] != i][:k_eff].astype(np.int32) for i in range(m)]
    col_idx = np.concatenate(col_list)

    A = sparse.csr_matrix(
        (np.ones(len(row_idx), dtype=np.float64), (row_idx, col_idx)),
        shape=(m, m),
        dtype=np.float64,
    )
    # Shared neighbor count matrix S = A @ A^T
    S = (A @ A.T).tocsr()
    S.setdiag(0.0)
    S.eliminate_zeros()

    if min_shared > 1:
        S.data[S.data < min_shared] = 0.0
        S.eliminate_zeros()

    if jaccard:
        S.data = S.data / (2.0 * k_eff - S.data)
    else:
        S.data = S.data / float(k_eff)

    S = 0.5 * (S + S.T)
    return S.tocsr()


def build_self_tuning_knn_graph(
    X: np.ndarray,
    n_neighbors: int = 10,
    local_scale_k: int = 7,
    metric: str = "euclidean",
) -> sparse.csr_matrix:
    """Construct a Zelnik-Manor & Perona self-tuning Gaussian k-NN graph.

    Sets W_jl = exp(-||x_j - x_l||^2 / (sigma_j * sigma_l)) on the symmetric
    k-NN neighborhood, where sigma_j is the distance to the ``local_scale_k``-th
    nearest neighbor of point j.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    n_neighbors : int, default=10
        Number of nearest neighbors k defining graph sparsity.
    local_scale_k : int, default=7
        Neighbor rank used to estimate per-point local scale sigma_j.
    metric : str, default="euclidean"
        Distance metric for k-NN search.

    Returns
    -------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric nonnegative self-tuning affinity matrix with zero diagonal.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    m = X_arr.shape[0]
    k_eff = min(max(n_neighbors, local_scale_k), m - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric, n_jobs=-1)
    nn.fit(X_arr)
    dists, indices = nn.kneighbors(X_arr)

    sigma = np.maximum(dists[:, min(local_scale_k, k_eff)].astype(np.float64), 1e-8)

    rows = []
    cols = []
    vals = []
    for i in range(m):
        mask = indices[i] != i
        nbrs = indices[i][mask][:n_neighbors]
        d_nbrs = dists[i][mask][:n_neighbors].astype(np.float64)
        w_vals = np.exp(-(d_nbrs ** 2) / (sigma[i] * sigma[nbrs] + 1e-12))
        rows.append(np.full(len(nbrs), i, dtype=np.int32))
        cols.append(nbrs.astype(np.int32))
        vals.append(w_vals)

    W = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(m, m),
        dtype=np.float64,
    )
    W = 0.5 * (W + W.T)
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W.tocsr()


def select_spectral_dimension(
    eigenvalues: np.ndarray,
    min_d: int,
    strategy: Literal["fixed", "energy", "eigengap"] = "fixed",
    energy_threshold: float = 0.90,
) -> int:
    """Select effective spectral embedding dimension d from candidate eigenvalues.

    Parameters
    ----------
    eigenvalues : np.ndarray of shape (d_max,)
        Sorted eigenvalues (descending).
    min_d : int
        Minimum allowed dimension (typically at least n_clusters r).
    strategy : {"fixed", "energy", "eigengap"}, default="fixed"
        - "fixed": keep all provided eigenvalues.
        - "energy": smallest k >= min_d capturing ``energy_threshold`` of
          positive candidate spectral energy sum(lambda_pos^2).
        - "eigengap": position k >= min_d maximizing the spectral gap
          lambda_k - lambda_{k+1}.
    energy_threshold : float, default=0.90
        Cumulative squared-eigenvalue energy threshold for strategy="energy".

    Returns
    -------
    int
        Selected spectral dimension d_eff in [min_d, len(eigenvalues)].
    """
    d_max = len(eigenvalues)
    d_low = min(max(1, min_d), d_max)
    if strategy == "fixed" or d_low >= d_max:
        return d_max

    pos_vals = np.maximum(eigenvalues, 0.0)
    if strategy == "energy":
        sq = pos_vals ** 2
        total = float(np.sum(sq))
        if total <= 0.0:
            return d_low
        cum = np.cumsum(sq) / total
        idx = int(np.searchsorted(cum, energy_threshold)) + 1
        return int(np.clip(idx, d_low, d_max))

    if strategy == "eigengap":
        if d_low >= d_max:
            return d_max
        gaps = pos_vals[d_low - 1 : d_max - 1] - pos_vals[d_low:d_max]
        if len(gaps) == 0:
            return d_low
        best_offset = int(np.argmax(gaps))
        return int(d_low + best_offset)

    raise ValueError(f"Unknown d_selection strategy: {strategy}")


class AdaptiveSpectACl:
    """Unified extensible SpectACl supporting Split projection, fractional normalization,
    SNN/self-tuning graphs, power-sharpened weighting, and adaptive dimension selection.

    Parameters
    ----------
    n_clusters : int
        Number of clusters r.
    d : int, default=50
        Maximum candidate spectral embedding dimensionality.
    affinity : {"epsilon", "knn", "snn", "self_tuning", "precomputed"}, default="epsilon"
        Graph construction strategy.
    alpha : float or "auto", default=0.0
        Fractional symmetric degree normalization exponent in [0, 0.5] for
        W_alpha = D^{-alpha} W D^{-alpha}. If "auto", chooses alpha from
        ``auto_alpha_grid`` maximizing internal Silhouette score on the embedding.
    projection : {"abs", "split", "signed"}, default="abs"
        Eigenvector projection mode:
        - "abs": vanilla SpectACl U = |V| |Lambda|^p.
        - "split": Split-SpectACl S = [V+ Lambda_+^p, V- Lambda_+^p] (filters lambda > 0).
        - "signed": raw signed spectral embedding V |Lambda|^p (ablation baseline).
    power_p : float, default=0.5
        Eigenvalue weighting exponent |lambda_k|^p. Setting p = t/2 corresponds
        to t-step diffused adjacency W^t.
    d_selection : {"fixed", "energy", "eigengap"}, default="fixed"
        Strategy for selecting effective dimension d_eff from candidate top-d spectrum.
    energy_threshold : float, default=0.90
        Cumulative spectral energy threshold when ``d_selection="energy"``.
    eps : float or None, default=None
        Neighborhood radius for ``affinity="epsilon"``.
    n_neighbors : int, default=10
        Neighborhood size k for k-NN / SNN / self-tuning / epsilon heuristic.
    snn_min_shared : int, default=1
        Minimum shared neighbors for ``affinity="snn"``.
    eig_which : {"LA", "LM"}, default="LA"
        Eigenvalue selection criterion passed to eigsh.
    auto_alpha_grid : sequence of float, default=(0.0, 0.25, 0.5)
        Candidate alpha values when ``alpha="auto"``.
    n_init : int, default=10
        Number of k-means restarts.
    random_state : int, default=42
        Random seed for deterministic execution.
    """

    def __init__(
        self,
        n_clusters: int,
        d: int = 50,
        affinity: Literal["epsilon", "knn", "snn", "self_tuning", "precomputed"] = "epsilon",
        alpha: float | Literal["auto"] = 0.0,
        projection: Literal["abs", "split", "signed"] = "abs",
        power_p: float = 0.5,
        d_selection: Literal["fixed", "energy", "eigengap"] = "fixed",
        energy_threshold: float = 0.90,
        eps: Optional[float] = None,
        n_neighbors: int = 10,
        snn_min_shared: int = 1,
        eig_which: Literal["LA", "LM"] = "LA",
        auto_alpha_grid: Sequence[float] = (0.0, 0.25, 0.5),
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.d = d
        self.affinity = affinity
        self.alpha = alpha
        self.projection = projection
        self.power_p = power_p
        self.d_selection = d_selection
        self.energy_threshold = energy_threshold
        self.eps = eps
        self.n_neighbors = n_neighbors
        self.snn_min_shared = snn_min_shared
        self.eig_which = eig_which
        self.auto_alpha_grid = tuple(auto_alpha_grid)
        self.n_init = n_init
        self.random_state = random_state

        # Fitted attributes
        self.labels_: Optional[np.ndarray] = None
        self.embedding_: Optional[np.ndarray] = None
        self.eigenvalues_: Optional[np.ndarray] = None
        self.eigenvectors_: Optional[np.ndarray] = None
        self.adjacency_: Optional[sparse.csr_matrix] = None
        self.alpha_used_: Optional[float] = None
        self.d_eff_: Optional[int] = None
        self.eps_: Optional[float] = None
        self.average_density_: Optional[float] = None

    def _build_raw_adjacency(self, X: ArrayLike) -> sparse.csr_matrix:
        """Build raw unnormalized symmetric nonnegative adjacency matrix W."""
        if self.affinity == "precomputed":
            W = sparse.csr_matrix(X, dtype=np.float64)
            W = 0.5 * (W + W.T)
            W.setdiag(0.0)
            W.eliminate_zeros()
            self.eps_ = None
            return W
        X_arr = np.asarray(X)
        if self.affinity == "epsilon":
            W, eps_used = build_epsilon_graph(X_arr, eps=self.eps, min_neighbors=self.n_neighbors)
            self.eps_ = eps_used
            return W
        if self.affinity == "knn":
            self.eps_ = None
            return build_knn_graph(X_arr, n_neighbors=self.n_neighbors, symmetrize="average")
        if self.affinity == "snn":
            self.eps_ = None
            return build_snn_graph(
                X_arr, n_neighbors=self.n_neighbors, min_shared=self.snn_min_shared, jaccard=True
            )
        if self.affinity == "self_tuning":
            self.eps_ = None
            return build_self_tuning_knn_graph(
                X_arr, n_neighbors=self.n_neighbors, local_scale_k=min(7, self.n_neighbors)
            )
        raise ValueError(f"Unsupported affinity: {self.affinity}")

    def _project_embedding(
        self, eigenvalues: np.ndarray, eigenvectors: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Apply dimension selection, eigenvalue weighting, and sign projection."""
        d_eff = select_spectral_dimension(
            eigenvalues,
            min_d=self.n_clusters,
            strategy=self.d_selection,
            energy_threshold=self.energy_threshold,
        )
        vals = eigenvalues[:d_eff]
        vecs = eigenvectors[:, :d_eff]

        if self.projection == "split":
            # Keep strictly positive eigenvalues where delta(v^+, W) >= lambda holds
            pos_mask = vals > 1e-12
            if not np.any(pos_mask):
                pos_mask = np.ones_like(vals, dtype=bool)
            vals = vals[pos_mask]
            vecs = vecs[:, pos_mask]
            d_eff = len(vals)
            weights = np.power(np.maximum(vals, 0.0), self.power_p)
            v_pos = np.maximum(vecs, 0.0) * weights[np.newaxis, :]
            v_neg = np.maximum(-vecs, 0.0) * weights[np.newaxis, :]
            U = np.hstack([v_pos, v_neg])
        elif self.projection == "abs":
            weights = np.power(np.abs(vals), self.power_p)
            U = np.abs(vecs) * weights[np.newaxis, :]
        elif self.projection == "signed":
            weights = np.power(np.abs(vals), self.power_p)
            U = vecs * weights[np.newaxis, :]
        else:
            raise ValueError(f"Unsupported projection mode: {self.projection}")

        return U, vals, vecs, d_eff

    def _fit_single_alpha(
        self, W_raw: sparse.csr_matrix, alpha_val: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, sparse.csr_matrix, int]:
        """Run spectral embedding and k-means for a fixed normalization exponent alpha."""
        W = normalize_adjacency(W_raw, alpha=alpha_val)
        which_eff = "LA" if self.projection == "split" else self.eig_which
        vals, vecs = _truncated_eigendecomposition(
            W, d=self.d, which=which_eff, random_state=self.random_state
        )
        U, vals_used, vecs_used, d_eff = self._project_embedding(vals, vecs)
        km = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        labels = km.fit_predict(U)
        return labels, U, vals_used, vecs_used, W, d_eff

    def fit(self, X: ArrayLike, y: Optional[np.ndarray] = None) -> "AdaptiveSpectACl":
        """Fit AdaptiveSpectACl on data matrix X or precomputed adjacency W.

        Parameters
        ----------
        X : array-like of shape (m, n) or sparse matrix of shape (m, m)
            Feature matrix, or a precomputed adjacency matrix when
            ``affinity="precomputed"``.
        y : ignored
            Present for scikit-learn API compatibility.

        Returns
        -------
        self : AdaptiveSpectACl
            The fitted estimator, with ``labels_``, ``embedding_``,
            ``eigenvalues_``, ``eigenvectors_``, ``adjacency_``, ``d_eff_``,
            ``alpha_used_`` and ``average_density_`` set.
        """
        W_raw = self._build_raw_adjacency(X)

        if self.alpha == "auto":
            best_score = -np.inf
            best_pack = None
            best_alpha = self.auto_alpha_grid[0]
            for cand_alpha in self.auto_alpha_grid:
                pack = self._fit_single_alpha(W_raw, float(cand_alpha))
                labels_c, U_c = pack[0], pack[1]
                if len(np.unique(labels_c)) >= 2:
                    sample_n = min(2000, U_c.shape[0])
                    score = float(
                        silhouette_score(
                            U_c, labels_c, sample_size=sample_n, random_state=self.random_state
                        )
                    )
                else:
                    score = -1.0
                if score > best_score:
                    best_score = score
                    best_pack = pack
                    best_alpha = float(cand_alpha)
            assert best_pack is not None
            labels, U, vals, vecs, W_used, d_eff = best_pack
            self.alpha_used_ = best_alpha
        else:
            alpha_val = float(self.alpha)
            labels, U, vals, vecs, W_used, d_eff = self._fit_single_alpha(W_raw, alpha_val)
            self.alpha_used_ = alpha_val

        self.labels_ = labels
        self.embedding_ = U
        self.eigenvalues_ = vals
        self.eigenvectors_ = vecs
        self.adjacency_ = W_used
        self.d_eff_ = d_eff
        self.average_density_ = compute_average_density(labels, W_used)
        return self

    def fit_predict(self, X: ArrayLike, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit AdaptiveSpectACl and return cluster labels.

        Parameters
        ----------
        X : array-like of shape (m, n) or sparse matrix of shape (m, m)
            Feature matrix, or a precomputed adjacency matrix.
        y : ignored
            Present for scikit-learn API compatibility.

        Returns
        -------
        labels : np.ndarray of shape (m,)
            Cluster index of every point.
        """
        self.fit(X, y)
        assert self.labels_ is not None
        return self.labels_
