"""Core from-scratch implementation of SpectACl and spectral baselines.

Implements SpectACl (Spectral Averagely-dense Clustering) and its normalized
variant SpectACl(N) from scratch based on Hess et al. (AAAI 2019), along with
graph construction utilities and a clean Robust Spectral Clustering baseline.

Owner: Nguyễn Tiến Cường (MSSV: 24127337)
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


ArrayLike = Union[np.ndarray, sparse.spmatrix]


def estimate_epsilon(
    X: np.ndarray,
    min_neighbors: int = 10,
    quantile: float = 0.90,
    metric: str = "euclidean",
) -> float:
    """Estimate neighborhood radius epsilon using the paper's heuristic.

    Selects the smallest radius epsilon such that at least ``quantile``
    (default 90%) of points have at least ``min_neighbors`` (default 10)
    neighbors (Section 4.1 of Hess et al., AAAI 2019).

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    min_neighbors : int, default=10
        Minimum number of neighbors required for the quantile fraction of points.
    quantile : float, default=0.90
        Fraction of data points that must have at least ``min_neighbors`` neighbors.
    metric : str, default="euclidean"
        Distance metric passed to NearestNeighbors.

    Returns
    -------
    float
        Estimated neighborhood radius epsilon.
    """
    m = X.shape[0]
    k_query = min(min_neighbors + 1, m)
    nn = NearestNeighbors(n_neighbors=k_query, metric=metric, n_jobs=-1)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    kth_distances = distances[:, k_query - 1]
    eps = float(np.quantile(kth_distances, quantile))
    # Tiny margin ensures strict `< eps` matches `<= kth_distance` numerically
    return eps + 1e-12


def build_epsilon_graph(
    X: np.ndarray,
    eps: Optional[float] = None,
    min_neighbors: int = 10,
    quantile: float = 0.90,
    metric: str = "euclidean",
    chunk_size: int = 2000,
) -> Tuple[sparse.csr_matrix, float]:
    """Construct an unweighted symmetric epsilon-neighborhood adjacency matrix.

    For every pair of distinct points (j, l), sets W_jl = 1 if ||x_j - x_l|| < eps
    and W_jj = 0 (Section 2.3 of Hess et al., AAAI 2019). Uses chunked queries
    to keep peak memory low on medium/high-dimensional datasets.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    eps : float or None, default=None
        Neighborhood radius. If None, estimated via ``estimate_epsilon``.
    min_neighbors : int, default=10
        Neighbor count used when ``eps`` is None.
    quantile : float, default=0.90
        Quantile used when ``eps`` is None.
    metric : str, default="euclidean"
        Distance metric for neighborhood search.
    chunk_size : int, default=2000
        Batch size for chunked radius queries.

    Returns
    -------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric binary adjacency matrix with zero diagonal.
    eps_used : float
        Actual neighborhood radius used.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    m = X_arr.shape[0]
    eps_used = (
        estimate_epsilon(X_arr, min_neighbors=min_neighbors, quantile=quantile, metric=metric)
        if eps is None
        else float(eps)
    )

    nn = NearestNeighbors(radius=eps_used, metric=metric, n_jobs=-1)
    nn.fit(X_arr)

    rows = []
    cols = []
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        neigh_ind = nn.radius_neighbors(X_arr[start:end], radius=eps_used, return_distance=False)
        for local_i, nbrs in enumerate(neigh_ind):
            global_i = start + local_i
            if len(nbrs) > 0:
                mask = nbrs != global_i
                valid_nbrs = nbrs[mask]
                if len(valid_nbrs) > 0:
                    rows.append(np.full(len(valid_nbrs), global_i, dtype=np.int32))
                    cols.append(valid_nbrs.astype(np.int32))

    if rows:
        row_idx = np.concatenate(rows)
        col_idx = np.concatenate(cols)
        data = np.ones(len(row_idx), dtype=np.float64)
        W = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(m, m), dtype=np.float64)
        W = W.maximum(W.T).tocsr()
        W.setdiag(0.0)
        W.eliminate_zeros()
    else:
        W = sparse.csr_matrix((m, m), dtype=np.float64)

    return W, eps_used


def build_knn_graph(
    X: np.ndarray,
    n_neighbors: int = 10,
    metric: str = "euclidean",
    symmetrize: Literal["average", "union", "mutual"] = "average",
) -> sparse.csr_matrix:
    """Construct a symmetrized k-nearest neighbor adjacency matrix.

    By default follows Section 2.3 of Hess et al. (AAAI 2019):
    ``W = 0.5 * (A + A.T)`` where ``A`` is the directed k-NN adjacency matrix.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    n_neighbors : int, default=10
        Number of nearest neighbors per point (excluding self).
    metric : str, default="euclidean"
        Distance metric for k-NN search.
    symmetrize : {"average", "union", "mutual"}, default="average"
        Symmetrization mode for the directed k-NN matrix A:
        - "average": 0.5 * (A + A^T) (paper formula, Section 2.3)
        - "union": max(A, A^T) (binary undirected k-NN)
        - "mutual": min(A, A^T) (mutual k-NN)

    Returns
    -------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric nonnegative adjacency matrix with zero diagonal.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    m = X_arr.shape[0]
    k_eff = min(n_neighbors, m - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric, n_jobs=-1)
    nn.fit(X_arr)
    _, indices = nn.kneighbors(X_arr)

    # Exclude self (column 0 may be self, filter explicitly for safety)
    row_idx = np.repeat(np.arange(m, dtype=np.int32), k_eff)
    col_list = []
    for i in range(m):
        nbrs = indices[i]
        nbrs = nbrs[nbrs != i][:k_eff]
        col_list.append(nbrs.astype(np.int32))
    col_idx = np.concatenate(col_list)

    data = np.ones(len(row_idx), dtype=np.float64)
    A = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(m, m), dtype=np.float64)

    if symmetrize == "average":
        W = 0.5 * (A + A.T)
    elif symmetrize == "union":
        W = A.maximum(A.T)
    elif symmetrize == "mutual":
        W = A.minimum(A.T)
    else:
        raise ValueError(f"Unsupported symmetrize mode: {symmetrize}")

    W = W.tocsr()
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W


def normalize_adjacency(W: sparse.spmatrix, alpha: float = 0.5) -> sparse.csr_matrix:
    """Apply symmetric fractional degree normalization D^{-alpha} W D^{-alpha}.

    When ``alpha = 0.5``, yields the standard symmetric normalization
    ``W_tilde = diag(W 1)^{-1/2} W diag(W 1)^{-1/2}`` used in SpectACl(N).
    Isolated nodes (degree 0) are safely mapped to 0 without NaN/Inf.

    Parameters
    ----------
    W : scipy.sparse.spmatrix of shape (m, m)
        Symmetric nonnegative adjacency matrix.
    alpha : float, default=0.5
        Degree normalization exponent in [0, 0.5]. ``alpha = 0`` returns W unchanged.

    Returns
    -------
    W_norm : scipy.sparse.csr_matrix of shape (m, m)
        Degree-normalized symmetric adjacency matrix.
    """
    W_csr = sparse.csr_matrix(W, dtype=np.float64)
    if alpha == 0.0:
        return W_csr.copy()

    degrees = np.asarray(W_csr.sum(axis=1)).ravel()
    inv_deg = np.zeros_like(degrees, dtype=np.float64)
    nonzero = degrees > 0.0
    inv_deg[nonzero] = np.power(degrees[nonzero], -alpha)

    D_inv = sparse.diags(inv_deg, format="csr")
    W_norm = (D_inv @ W_csr @ D_inv).tocsr()
    # Enforce exact numerical symmetry
    W_norm = 0.5 * (W_norm + W_norm.T)
    return W_norm.tocsr()


def rayleigh_quotient(u: np.ndarray, W: ArrayLike) -> float:
    """Compute the Rayleigh quotient (average density) delta(u, W) = (u^T W u) / ||u||^2.

    Parameters
    ----------
    u : np.ndarray of shape (m,)
        Indicator or fuzzy cluster membership vector.
    W : np.ndarray or scipy.sparse.spmatrix of shape (m, m)
        Symmetric adjacency matrix.

    Returns
    -------
    float
        Rayleigh quotient value delta(u, W). Returns 0.0 if ||u|| == 0.
    """
    u_vec = np.asarray(u, dtype=np.float64).ravel()
    norm_sq = float(np.dot(u_vec, u_vec))
    if norm_sq <= 0.0:
        return 0.0
    Wu = W @ u_vec
    return float(np.dot(u_vec, Wu) / norm_sq)


def compute_average_density(labels: np.ndarray, W: ArrayLike) -> float:
    """Evaluate the SpectACl average cluster density objective (Eq. 6).

    Computes sum_{s=1}^r delta(Y_{.,s}, W) = sum_s (Y_{.,s}^T W Y_{.,s}) / |Y_{.,s}|
    ignoring noise labels (< 0) if present.

    Parameters
    ----------
    labels : np.ndarray of shape (m,)
        Discrete cluster assignments.
    W : np.ndarray or scipy.sparse.spmatrix of shape (m, m)
        Symmetric adjacency matrix.

    Returns
    -------
    float
        Sum of within-cluster average degrees across all valid clusters.
    """
    labels_arr = np.asarray(labels)
    total_density = 0.0
    for c in np.unique(labels_arr):
        if c < 0:
            continue
        indicator = (labels_arr == c).astype(np.float64)
        total_density += rayleigh_quotient(indicator, W)
    return float(total_density)


def _truncated_eigendecomposition(
    W: sparse.csr_matrix,
    d: int,
    which: Literal["LA", "LM"] = "LA",
    random_state: int = 42,
    tol: float = 1e-6,
    maxiter: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute deterministic rank-d truncated eigendecomposition of symmetric W.

    Uses ARPACK (``scipy.sparse.linalg.eigsh``) with a seeded initial vector
    ``v0`` for reproducibility, falling back to dense ``scipy.linalg.eigh``
    when ``m <= d + 2`` or if ARPACK fails to converge.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric adjacency matrix.
    d : int
        Number of eigenpairs to compute.
    which : {"LA", "LM"}, default="LA"
        "LA" selects the d largest algebraic eigenvalues (Section 3.1);
        "LM" selects the d largest magnitude eigenvalues (Section 2).
    random_state : int, default=42
        Random seed for deterministic ARPACK starting vector.
    tol : float, default=1e-6
        Convergence tolerance for eigsh.
    maxiter : int or None, default=None
        Maximum ARPACK iterations.

    Returns
    -------
    eigenvalues : np.ndarray of shape (k_eff,)
        Selected eigenvalues sorted descending by value ("LA") or |value| ("LM").
    eigenvectors : np.ndarray of shape (m, k_eff)
        Corresponding unit-norm eigenvectors as columns.
    """
    m = W.shape[0]
    k_eff = min(d, m)
    rng = np.random.default_rng(random_state)

    if m <= k_eff + 2 or m <= 100:
        W_dense = W.toarray() if sparse.issparse(W) else np.asarray(W, dtype=np.float64)
        W_dense = 0.5 * (W_dense + W_dense.T)
        vals, vecs = eigh(W_dense)
    else:
        v0 = rng.standard_normal(m)
        try:
            vals, vecs = eigsh(
                W,
                k=k_eff,
                which=which,
                v0=v0,
                tol=tol,
                maxiter=maxiter or max(10 * m, 2000),
            )
        except Exception:
            # Fallback to dense eigendecomposition for small/moderate matrices
            if m <= 4000:
                W_dense = W.toarray()
                W_dense = 0.5 * (W_dense + W_dense.T)
                vals, vecs = eigh(W_dense)
            else:
                vals, vecs = eigsh(
                    W,
                    k=k_eff,
                    which=which,
                    v0=v0,
                    tol=1e-3,
                    maxiter=max(20 * m, 5000),
                )

    if which == "LM":
        order = np.argsort(np.abs(vals))[::-1][:k_eff]
    else:
        order = np.argsort(vals)[::-1][:k_eff]

    return vals[order].astype(np.float64), vecs[:, order].astype(np.float64)


def _component_eigendecomposition(
    W: sparse.csr_matrix,
    d: int,
    which: Literal["LA", "LM"] = "LA",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact rank-d eigendecomposition respecting connected components.

    Decomposes W per connected component so degenerate extremal eigenvalues
    across disconnected components (e.g., eigenvalue 1.0 of normalized adjacency)
    are never missed by single-vector Lanczos (ARPACK).
    """
    m = W.shape[0]
    n_cc, cc_labels = connected_components(W, directed=False)
    if n_cc <= 1:
        return _truncated_eigendecomposition(W, d=d, which=which, random_state=random_state)

    cand_vals = []
    cand_vecs = []
    for c in range(n_cc):
        idx = np.flatnonzero(cc_labels == c)
        size = len(idx)
        if size == 0:
            continue
        if size == 1:
            # Isolated node has eigenvalue 0
            v_full = np.zeros(m, dtype=np.float64)
            v_full[idx[0]] = 1.0
            cand_vals.append(0.0)
            cand_vecs.append(v_full)
            continue
        sub_W = W[idx][:, idx].tocsr()
        k_sub = min(d, size)
        vals_c, vecs_c = _truncated_eigendecomposition(
            sub_W, d=k_sub, which=which, random_state=random_state + c
        )
        for j in range(len(vals_c)):
            v_full = np.zeros(m, dtype=np.float64)
            v_full[idx] = vecs_c[:, j]
            cand_vals.append(float(vals_c[j]))
            cand_vecs.append(v_full)

    all_vals = np.array(cand_vals, dtype=np.float64)
    all_vecs = np.column_stack(cand_vecs)
    k_eff = min(d, len(all_vals))
    if which == "LM":
        order = np.argsort(np.abs(all_vals))[::-1][:k_eff]
    else:
        order = np.argsort(all_vals)[::-1][:k_eff]
    return all_vals[order], all_vecs[:, order]


class SpectACl:
    """Spectral Averagely-dense Clustering (Hess et al., AAAI 2019).

    Implements both unnormalized SpectACl (epsilon-neighborhood graph) and
    normalized SpectACl(N) (symmetrically normalized k-NN graph), as well as
    precomputed adjacency matrix clustering for network datasets.

    Parameters
    ----------
    n_clusters : int
        Number of clusters r to find.
    d : int, default=50
        Embedding dimensionality (number of projected eigenvectors).
    normalize : bool, default=False
        If False, runs unnormalized SpectACl; if True, applies symmetric
        degree normalization W_tilde = D^{-1/2} W D^{-1/2} (SpectACl(N)).
    affinity : {"auto", "epsilon", "knn", "precomputed"}, default="auto"
        Graph construction strategy. When "auto", uses "epsilon" for
        ``normalize=False`` and "knn" for ``normalize=True``, matching Section 4.1.
    eps : float or None, default=None
        Neighborhood radius for epsilon-graph. Estimated via 90%/10-neighbor
        heuristic when None.
    n_neighbors : int, default=10
        Number of nearest neighbors k for k-NN graph (or min_neighbors for eps).
    knn_symmetrize : {"average", "union", "mutual"}, default="average"
        Symmetrization strategy for k-NN adjacency matrix.
    eig_which : {"LA", "LM"}, default="LA"
        Eigenvalue selection criterion: "LA" (largest algebraic) or
        "LM" (largest absolute magnitude).
    n_init : int, default=10
        Number of k-means restarts.
    random_state : int, default=42
        Random seed for deterministic eigendecomposition and k-means.
    """

    def __init__(
        self,
        n_clusters: int,
        d: int = 50,
        normalize: bool = False,
        affinity: Literal["auto", "epsilon", "knn", "precomputed"] = "auto",
        eps: Optional[float] = None,
        n_neighbors: int = 10,
        knn_symmetrize: Literal["average", "union", "mutual"] = "average",
        eig_which: Literal["LA", "LM"] = "LA",
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.d = d
        self.normalize = normalize
        self.affinity = affinity
        self.eps = eps
        self.n_neighbors = n_neighbors
        self.knn_symmetrize = knn_symmetrize
        self.eig_which = eig_which
        self.n_init = n_init
        self.random_state = random_state

        # Fitted attributes
        self.labels_: Optional[np.ndarray] = None
        self.embedding_: Optional[np.ndarray] = None
        self.eigenvalues_: Optional[np.ndarray] = None
        self.eigenvectors_: Optional[np.ndarray] = None
        self.adjacency_: Optional[sparse.csr_matrix] = None
        self.eps_: Optional[float] = None
        self.average_density_: Optional[float] = None

    def _prepare_adjacency(self, X: ArrayLike) -> sparse.csr_matrix:
        """Build or validate the symmetric adjacency matrix W."""
        mode = self.affinity
        if mode == "auto":
            mode = "knn" if self.normalize else "epsilon"

        if mode == "precomputed":
            W = sparse.csr_matrix(X, dtype=np.float64)
            W = 0.5 * (W + W.T)
            W.setdiag(0.0)
            W.eliminate_zeros()
            self.eps_ = None
        elif mode == "epsilon":
            W, eps_used = build_epsilon_graph(
                np.asarray(X), eps=self.eps, min_neighbors=self.n_neighbors
            )
            self.eps_ = eps_used
        elif mode == "knn":
            W = build_knn_graph(
                np.asarray(X),
                n_neighbors=self.n_neighbors,
                symmetrize=self.knn_symmetrize,
            )
            self.eps_ = None
        else:
            raise ValueError(f"Unsupported affinity mode: {mode}")

        if self.normalize:
            W = normalize_adjacency(W, alpha=0.5)
        return W

    def _compute_embedding(self, eigenvalues: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
        """Compute projected nonnegative embedding U_jk = |V_jk| * |lambda_k|^{1/2}."""
        weights = np.sqrt(np.abs(eigenvalues))
        return np.abs(eigenvectors) * weights[np.newaxis, :]

    def fit(self, X: ArrayLike, y: Optional[np.ndarray] = None) -> "SpectACl":
        """Fit SpectACl clustering to feature matrix X or precomputed adjacency W.

        Parameters
        ----------
        X : np.ndarray or scipy.sparse.spmatrix
            Data matrix of shape (m, n) or precomputed adjacency matrix of shape (m, m).
        y : Ignored
            Not used, present for API consistency.

        Returns
        -------
        self : SpectACl
            Fitted estimator.
        """
        W = self._prepare_adjacency(X)
        self.adjacency_ = W

        vals, vecs = _truncated_eigendecomposition(
            W,
            d=self.d,
            which=self.eig_which,
            random_state=self.random_state,
        )
        self.eigenvalues_ = vals
        self.eigenvectors_ = vecs

        U = self._compute_embedding(vals, vecs)
        self.embedding_ = U

        km = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        self.labels_ = km.fit_predict(U)
        self.average_density_ = compute_average_density(self.labels_, W)
        return self

    def fit_predict(self, X: ArrayLike, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit SpectACl and return predicted cluster labels.

        Parameters
        ----------
        X : np.ndarray or scipy.sparse.spmatrix
            Data matrix or precomputed adjacency matrix.
        y : Ignored
            Not used.

        Returns
        -------
        labels : np.ndarray of shape (m,)
            Predicted cluster labels in {0, ..., n_clusters - 1}.
        """
        self.fit(X, y)
        assert self.labels_ is not None
        return self.labels_


class RobustSpectralClustering:
    """Clean Python implementation of Robust Spectral Clustering (Bojchevski et al., KDD 2017).

    Models the k-NN affinity matrix A = G + S as a clean community graph G plus a
    sparse corruption matrix S (at most ``theta`` corrupted edges per node),
    alternating between spectral embedding of G and updating corrupted edges S
    (edges whose endpoints have the largest embedding distance).

    Parameters
    ----------
    n_clusters : int
        Number of clusters r.
    n_neighbors : int, default=10
        Number of nearest neighbors k for the initial k-NN graph.
    theta : int, default=20
        Maximum number of corrupted edges removed per node (or fraction scaled
        to degree when smaller).
    m_corrupt : float, default=0.10
        Global fraction of edges allowed to be marked as corruptions S.
    n_iter : int, default=5
        Number of alternating graph-refinement / spectral-embedding iterations.
    n_init : int, default=10
        Number of k-means restarts.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_clusters: int,
        n_neighbors: int = 10,
        theta: int = 20,
        m_corrupt: float = 0.10,
        n_iter: int = 5,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.theta = theta
        self.m_corrupt = m_corrupt
        self.n_iter = n_iter
        self.n_init = n_init
        self.random_state = random_state
        self.labels_: Optional[np.ndarray] = None
        self.embedding_: Optional[np.ndarray] = None

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit Robust Spectral Clustering to feature matrix X and return labels.

        Parameters
        ----------
        X : np.ndarray of shape (m, n)
            Input feature matrix.

        Returns
        -------
        labels : np.ndarray of shape (m,)
            Predicted cluster assignments.
        """
        A = build_knn_graph(X, n_neighbors=self.n_neighbors, symmetrize="union")
        A_coo = sparse.triu(A, k=1).tocoo()
        u_idx = A_coo.row
        v_idx = A_coo.col
        n_edges = len(u_idx)
        m = A.shape[0]
        r = self.n_clusters

        G = A.copy()
        H = np.zeros((m, r), dtype=np.float64)

        for _ in range(self.n_iter):
            # Normalized adjacency of current clean graph G
            G_norm = normalize_adjacency(G, alpha=0.5)
            _, vecs = _component_eigendecomposition(
                G_norm, d=r, which="LA", random_state=self.random_state
            )
            # Row-normalize spectral embedding (Ng-Jordan-Weiss)
            row_norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            row_norms = np.where(row_norms > 1e-12, row_norms, 1.0)
            H = vecs / row_norms

            if n_edges == 0:
                break

            # Identify corrupted edges: largest squared embedding distance ||H_u - H_v||^2
            edge_dist = np.sum((H[u_idx] - H[v_idx]) ** 2, axis=1)
            n_remove = int(min(self.m_corrupt * n_edges, self.theta * m / 2))
            if n_remove <= 0:
                break

            order = np.argsort(edge_dist)[::-1]
            keep = np.ones(n_edges, dtype=bool)
            deg_removed = np.zeros(m, dtype=np.int32)
            deg_total = np.asarray(A.sum(axis=1)).ravel()
            removed = 0
            for e in order:
                if removed >= n_remove or edge_dist[e] <= 1e-4:
                    break
                i, j = u_idx[e], v_idx[e]
                # Preserve connectivity: keep at least 2 edges per node
                if (
                    deg_removed[i] < self.theta
                    and deg_removed[j] < self.theta
                    and deg_total[i] - deg_removed[i] > 2
                    and deg_total[j] - deg_removed[j] > 2
                ):
                    keep[e] = False
                    deg_removed[i] += 1
                    deg_removed[j] += 1
                    removed += 1

            kept_u = u_idx[keep]
            kept_v = v_idx[keep]
            data = np.ones(len(kept_u), dtype=np.float64)
            G_upper = sparse.csr_matrix((data, (kept_u, kept_v)), shape=(m, m), dtype=np.float64)
            G = (G_upper + G_upper.T).tocsr()

        self.embedding_ = H
        km = KMeans(n_clusters=r, n_init=self.n_init, random_state=self.random_state)
        self.labels_ = km.fit_predict(H)
        return self.labels_
