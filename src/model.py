"""Core from-scratch implementation of SpectACl and the RSC baseline.

Implements SpectACl (Spectral Averagely-dense Clustering) and its normalized
variant SpectACl(N) from scratch, following Hess et al. (AAAI 2019), together
with the graph-construction utilities they need and a re-implementation of the
Robust Spectral Clustering (RSC) baseline of Bojchevski et al. (KDD 2017).

Only numpy, scipy and scikit-learn are used. scikit-learn provides the exact
nearest-neighbour search and the final k-means step (Lloyd), exactly as in the
paper's pipeline; the graph construction, the truncated eigendecomposition,
the projected embedding and the RSC alternating optimisation are written here.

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

# Above this many stored entries (~240 MB in CSR) the epsilon graph is not
# symmetrised with W.maximum(W.T), which would need two extra copies of the
# matrix. A radius graph is symmetric by definition; only float32 round-off for
# pairs at distance exactly eps can make W_jl differ from W_lj.
_SYMMETRIZE_MAX_NNZ = 20_000_000


def estimate_epsilon(
    X: np.ndarray,
    min_neighbors: int = 10,
    quantile: float = 0.90,
    metric: str = "euclidean",
) -> float:
    """Estimate the neighbourhood radius epsilon with the paper's heuristic.

    Section 4.1 of Hess et al. (AAAI 2019): epsilon is "the smallest radius such
    that 90% of the points have at least ten neighbours". For every point we take
    the distance to its ``min_neighbors``-th nearest neighbour (the point itself
    excluded); epsilon is the ``quantile`` of these distances.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    min_neighbors : int, default=10
        Number of neighbours that ``quantile`` of the points must reach.
    quantile : float, default=0.90
        Fraction of points that must have at least ``min_neighbors`` neighbours.
    metric : str, default="euclidean"
        Distance metric passed to NearestNeighbors.

    Returns
    -------
    float
        Estimated radius epsilon. A margin of 1e-12 is added so that the strict
        inequality ``||x_j - x_l|| < eps`` of the paper still contains the
        ``min_neighbors``-th neighbour.
    """
    X_arr = np.asarray(X)
    m = X_arr.shape[0]
    k_query = min(min_neighbors + 1, m)
    nn = NearestNeighbors(n_neighbors=k_query, metric=metric, n_jobs=-1)
    nn.fit(X_arr)
    distances, _ = nn.kneighbors(X_arr)
    kth_distances = distances[:, k_query - 1]
    eps = float(np.quantile(kth_distances, quantile))
    return eps + 1e-12


def epsilon_for_target_density(
    X: np.ndarray,
    target_mu: float,
    n_probe: int = 2000,
    n_steps: int = 30,
    random_state: int = 42,
) -> float:
    """Find the radius whose epsilon graph has a given relative average degree.

    Diagnostic helper (not part of the paper): Table 1 of the paper reports
    mu = mean_j |N_eps(j)| / m. Bisection on a random probe of ``n_probe`` points
    returns the radius whose graph reproduces a reported ``target_mu``, so we can
    test whether the authors' graphs were denser than their stated heuristic.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    target_mu : float
        Target relative average number of neighbours, in (0, 1).
    n_probe : int, default=2000
        Number of probe points used to estimate mu at each bisection step.
    n_steps : int, default=30
        Number of bisection steps.
    random_state : int, default=42
        Seed for choosing the probe points.

    Returns
    -------
    float
        Radius epsilon whose estimated mu is closest to ``target_mu``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    m = X_arr.shape[0]
    rng = np.random.default_rng(random_state)
    probe = X_arr[rng.choice(m, size=min(n_probe, m), replace=False)]
    nn = NearestNeighbors(n_jobs=-1).fit(X_arr)
    lo = 0.0
    hi = float(np.linalg.norm(X_arr.max(axis=0) - X_arr.min(axis=0))) + 1e-9
    for _ in range(n_steps):
        mid = 0.5 * (lo + hi)
        neigh = nn.radius_neighbors(probe, radius=mid, return_distance=False)
        mu = (np.fromiter((len(a) for a in neigh), dtype=np.float64) - 1.0).mean() / m
        if mu < target_mu:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_epsilon_graph(
    X: np.ndarray,
    eps: Optional[float] = None,
    min_neighbors: int = 10,
    quantile: float = 0.90,
    metric: str = "euclidean",
    chunk_size: int = 2000,
) -> Tuple[sparse.csr_matrix, float]:
    """Construct the unweighted epsilon-neighbourhood adjacency matrix.

    Sets W_jl = 1 if ||x_j - x_l|| < eps and W_jj = 0 (Section 2.3 of Hess et al.,
    AAAI 2019). The CSR arrays are assembled directly from chunked radius queries
    (no COO intermediate), so the full 60,000-image MNIST graph of Table 1 fits
    in memory on a laptop.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    eps : float or None, default=None
        Neighbourhood radius. If None, estimated with ``estimate_epsilon``.
    min_neighbors : int, default=10
        Neighbour count used when ``eps`` is None.
    quantile : float, default=0.90
        Quantile used when ``eps`` is None.
    metric : str, default="euclidean"
        Distance metric for the neighbourhood search.
    chunk_size : int, default=2000
        Number of query points per radius query.

    Returns
    -------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric binary adjacency matrix with zero diagonal.
    eps_used : float
        Radius actually used.
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float32)
    m = X_arr.shape[0]
    eps_used = (
        estimate_epsilon(X_arr, min_neighbors=min_neighbors, quantile=quantile, metric=metric)
        if eps is None
        else float(eps)
    )

    nn = NearestNeighbors(radius=eps_used, metric=metric, n_jobs=-1)
    nn.fit(X_arr)

    counts = np.zeros(m, dtype=np.int64)
    col_chunks = []
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        neigh = nn.radius_neighbors(
            X_arr[start:end], radius=eps_used, return_distance=False, sort_results=False
        )
        lengths = np.fromiter((len(a) for a in neigh), dtype=np.int64, count=end - start)
        if lengths.sum() == 0:
            continue
        cols = np.concatenate(neigh).astype(np.int32, copy=False)
        rows = np.repeat(np.arange(start, end, dtype=np.int32), lengths)
        keep = cols != rows  # drop self loops (W_jj = 0)
        cols = cols[keep]
        counts[start:end] = np.bincount(rows[keep] - start, minlength=end - start)
        col_chunks.append(cols)
        del neigh, rows, keep

    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices = np.concatenate(col_chunks) if col_chunks else np.zeros(0, dtype=np.int32)
    del col_chunks
    data = np.ones(indices.shape[0], dtype=np.float64)
    W = sparse.csr_matrix((data, indices, indptr), shape=(m, m))
    W.sort_indices()

    if W.nnz <= _SYMMETRIZE_MAX_NNZ:
        W = W.maximum(W.T).tocsr()
    return W, eps_used


def build_knn_graph(
    X: np.ndarray,
    n_neighbors: int = 10,
    metric: str = "euclidean",
    symmetrize: Literal["average", "union", "mutual"] = "average",
) -> sparse.csr_matrix:
    """Construct a symmetrised k-nearest-neighbour adjacency matrix.

    By default follows Section 2.3 of Hess et al. (AAAI 2019):
    ``W = 0.5 * (A + A^T)`` where ``A`` is the directed k-NN adjacency matrix.

    Parameters
    ----------
    X : np.ndarray of shape (m, n)
        Input feature matrix.
    n_neighbors : int, default=10
        Number of nearest neighbours per point (the point itself excluded).
    metric : str, default="euclidean"
        Distance metric for the k-NN search.
    symmetrize : {"average", "union", "mutual"}, default="average"
        - "average": 0.5 * (A + A^T) (paper formula, Section 2.3)
        - "union": max(A, A^T) (binary, used by RSC)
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

    # Remove the point itself; with duplicated points the query point is not
    # always in column 0, so drop it wherever it appears and keep k neighbours.
    is_self = indices == np.arange(m)[:, None]
    no_self = ~is_self.any(axis=1)
    is_self[no_self, -1] = True  # self not returned: drop the farthest instead
    col_idx = indices[~is_self].reshape(m, k_eff).ravel().astype(np.int32)
    row_idx = np.repeat(np.arange(m, dtype=np.int32), k_eff)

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
    """Apply symmetric fractional degree normalisation D^{-alpha} W D^{-alpha}.

    ``alpha = 0.5`` gives the symmetric normalisation
    ``diag(W 1)^{-1/2} W diag(W 1)^{-1/2}`` used by SpectACl(N). Isolated nodes
    (degree 0) are mapped to 0 instead of producing NaN/Inf.

    Parameters
    ----------
    W : scipy.sparse.spmatrix of shape (m, m)
        Symmetric nonnegative adjacency matrix.
    alpha : float, default=0.5
        Degree exponent in [0, 0.5]. ``alpha = 0`` returns W unchanged.

    Returns
    -------
    W_norm : scipy.sparse.csr_matrix of shape (m, m)
        Degree-normalised symmetric adjacency matrix.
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
    W_norm = 0.5 * (W_norm + W_norm.T)  # remove round-off asymmetry
    return W_norm.tocsr()


def rayleigh_quotient(u: np.ndarray, W: ArrayLike) -> float:
    """Compute the Rayleigh quotient (average density) delta(u, W) = u^T W u / ||u||^2.

    Parameters
    ----------
    u : np.ndarray of shape (m,)
        Indicator or fuzzy cluster-membership vector.
    W : np.ndarray or scipy.sparse.spmatrix of shape (m, m)
        Symmetric adjacency matrix.

    Returns
    -------
    float
        delta(u, W); 0.0 when ||u|| = 0.
    """
    u_vec = np.asarray(u, dtype=np.float64).ravel()
    norm_sq = float(np.dot(u_vec, u_vec))
    if norm_sq <= 0.0:
        return 0.0
    Wu = W @ u_vec
    return float(np.dot(u_vec, Wu) / norm_sq)


def compute_average_density(labels: np.ndarray, W: ArrayLike) -> float:
    """Evaluate the SpectACl objective (Eq. 6): the sum of average cluster densities.

    Computes sum_s Y_{.s}^T W Y_{.s} / |Y_{.s}|, ignoring noise labels (< 0).

    Parameters
    ----------
    labels : np.ndarray of shape (m,)
        Discrete cluster assignments.
    W : np.ndarray or scipy.sparse.spmatrix of shape (m, m)
        Symmetric adjacency matrix.

    Returns
    -------
    float
        Sum over clusters of the average within-cluster degree.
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
    which: Literal["LA", "LM"] = "LM",
    random_state: int = 42,
    tol: float = 1e-6,
    maxiter: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a reproducible rank-d truncated eigendecomposition of symmetric W.

    Uses ARPACK (``scipy.sparse.linalg.eigsh``) with a seeded start vector, and a
    dense ``scipy.linalg.eigh`` for tiny matrices or if ARPACK fails.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix of shape (m, m)
        Symmetric matrix.
    d : int
        Number of eigenpairs.
    which : {"LM", "LA"}, default="LM"
        "LM": the d eigenvalues of largest absolute value, the paper's definition
        of the truncated eigendecomposition (Section 2, |lambda_1| >= ... >= |lambda_d|).
        "LA": the d largest algebraic eigenvalues (used in the ablations).
    random_state : int, default=42
        Seed of the ARPACK start vector.
    tol : float, default=1e-6
        ARPACK convergence tolerance.
    maxiter : int or None, default=None
        Maximum number of ARPACK iterations.

    Returns
    -------
    eigenvalues : np.ndarray of shape (k,)
        Eigenvalues sorted by decreasing |value| ("LM") or value ("LA").
    eigenvectors : np.ndarray of shape (m, k)
        Corresponding unit-norm eigenvectors (columns).
    """
    m = W.shape[0]
    k_eff = min(d, m)
    rng = np.random.default_rng(random_state)

    def _dense() -> Tuple[np.ndarray, np.ndarray]:
        W_dense = W.toarray() if sparse.issparse(W) else np.asarray(W, dtype=np.float64)
        return eigh(0.5 * (W_dense + W_dense.T))

    if m <= k_eff + 2 or m <= 100:
        vals, vecs = _dense()
    else:
        v0 = rng.standard_normal(m)
        try:
            vals, vecs = eigsh(
                W, k=k_eff, which=which, v0=v0, tol=tol, maxiter=maxiter or max(10 * m, 2000)
            )
        except Exception:
            if m <= 4000:
                vals, vecs = _dense()
            else:
                vals, vecs = eigsh(
                    W, k=k_eff, which=which, v0=v0, tol=1e-3, maxiter=max(20 * m, 5000)
                )

    if which == "LM":
        order = np.argsort(-np.abs(vals), kind="stable")[:k_eff]
    else:
        order = np.argsort(-vals, kind="stable")[:k_eff]
    return vals[order].astype(np.float64), vecs[:, order].astype(np.float64)


def _component_eigendecomposition(
    W: sparse.csr_matrix,
    d: int,
    which: Literal["LA", "LM"] = "LA",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rank-d eigendecomposition computed separately on each connected component.

    A disconnected graph has repeated extremal eigenvalues (one per component),
    which single-vector Lanczos (ARPACK) can miss. Decomposing each component
    and merging the candidates returns all of them.
    """
    m = W.shape[0]
    n_cc, cc_labels = connected_components(W, directed=False)
    if n_cc <= 1:
        return _truncated_eigendecomposition(W, d=d, which=which, random_state=random_state)

    W_csr = sparse.csr_matrix(W)
    cand_vals = []
    cand_vecs = []
    for c in range(n_cc):
        idx = np.flatnonzero(cc_labels == c)
        if len(idx) == 1:
            v_full = np.zeros(m, dtype=np.float64)
            v_full[idx[0]] = 1.0
            cand_vals.append(float(W_csr[idx[0], idx[0]]))  # 1x1 block: its diagonal
            cand_vecs.append(v_full)
            continue
        sub_W = W_csr[idx][:, idx].tocsr()
        vals_c, vecs_c = _truncated_eigendecomposition(
            sub_W, d=min(d, len(idx)), which=which, random_state=random_state + c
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
        order = np.argsort(-np.abs(all_vals), kind="stable")[:k_eff]
    else:
        order = np.argsort(-all_vals, kind="stable")[:k_eff]
    return all_vals[order], all_vecs[:, order]


class SpectACl:
    """Spectral Averagely-dense Clustering (Hess et al., AAAI 2019).

    Four steps (Section 3.1 of the paper): (1) adjacency matrix W; (2) truncated
    eigendecomposition W ~ V Lambda V^T of rank d; (3) projected embedding
    U_jk = |V_jk| |lambda_k|^{1/2}; (4) k-means with r clusters on the rows of U.

    Parameters
    ----------
    n_clusters : int
        Number of clusters r.
    d : int, default=50
        Embedding dimension (number of projected eigenvectors).
    normalize : bool, default=False
        False: SpectACl on the epsilon graph. True: SpectACl(N) on the
        symmetrically normalised k-NN graph D^{-1/2} W D^{-1/2}.
    affinity : {"auto", "epsilon", "knn", "precomputed"}, default="auto"
        "auto" uses "epsilon" for ``normalize=False`` and "knn" for
        ``normalize=True`` (Section 4.1).
    eps : float or None, default=None
        Radius of the epsilon graph; None applies the 90% / 10-neighbour heuristic.
    n_neighbors : int, default=10
        k of the k-NN graph, and the neighbour count of the epsilon heuristic.
    knn_symmetrize : {"average", "union", "mutual"}, default="average"
        Symmetrisation of the k-NN graph.
    eig_which : {"LM", "LA"}, default="LM"
        Which eigenvalues are kept. "LM" (largest |lambda|) is the paper's
        definition of the truncated eigendecomposition; "LA" is an ablation.
    n_init : int, default=10
        Number of k-means restarts.
    random_state : int, default=42
        Seed of the ARPACK start vector and of k-means.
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
        eig_which: Literal["LM", "LA"] = "LM",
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
        """Build (or validate) the symmetric adjacency matrix W."""
        mode = self.affinity
        if mode == "auto":
            mode = "knn" if self.normalize else "epsilon"

        if mode == "precomputed":
            # A precomputed graph is used as given (only symmetrised); its
            # diagonal is kept so that graph variants with self-loops can be tested.
            W = sparse.csr_matrix(X, dtype=np.float64)
            W = (0.5 * (W + W.T)).tocsr()
            W.eliminate_zeros()
            self.eps_ = None
        elif mode == "epsilon":
            W, eps_used = build_epsilon_graph(
                np.asarray(X), eps=self.eps, min_neighbors=self.n_neighbors
            )
            self.eps_ = eps_used
        elif mode == "knn":
            W = build_knn_graph(
                np.asarray(X), n_neighbors=self.n_neighbors, symmetrize=self.knn_symmetrize
            )
            self.eps_ = None
        else:
            raise ValueError(f"Unsupported affinity mode: {mode}")

        if self.normalize:
            W = normalize_adjacency(W, alpha=0.5)
        return W

    @staticmethod
    def projected_embedding(eigenvalues: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
        """Return the projected embedding U_jk = |V_jk| * |lambda_k|^{1/2} (step 3).

        Parameters
        ----------
        eigenvalues : np.ndarray of shape (d,)
            Eigenvalues lambda_1..lambda_d.
        eigenvectors : np.ndarray of shape (m, d)
            Corresponding eigenvectors.

        Returns
        -------
        np.ndarray of shape (m, d)
            Nonnegative embedding U.
        """
        return np.abs(eigenvectors) * np.sqrt(np.abs(eigenvalues))[np.newaxis, :]

    def fit(self, X: ArrayLike, y: Optional[np.ndarray] = None) -> "SpectACl":
        """Fit SpectACl to a feature matrix or a precomputed adjacency matrix.

        Parameters
        ----------
        X : np.ndarray or scipy.sparse.spmatrix
            Data of shape (m, n), or adjacency of shape (m, m) if affinity="precomputed".
        y : Ignored
            Present for API consistency.

        Returns
        -------
        self : SpectACl
            Fitted estimator.
        """
        W = self._prepare_adjacency(X)
        self.adjacency_ = W

        vals, vecs = _truncated_eigendecomposition(
            W, d=self.d, which=self.eig_which, random_state=self.random_state
        )
        self.eigenvalues_ = vals
        self.eigenvectors_ = vecs

        U = self.projected_embedding(vals, vecs)
        self.embedding_ = U

        km = KMeans(n_clusters=self.n_clusters, n_init=self.n_init, random_state=self.random_state)
        self.labels_ = km.fit_predict(U)
        self.average_density_ = compute_average_density(self.labels_, W)
        return self

    def fit_predict(self, X: ArrayLike, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit SpectACl and return the cluster labels.

        Parameters
        ----------
        X : np.ndarray or scipy.sparse.spmatrix
            Data matrix or precomputed adjacency matrix.
        y : Ignored
            Not used.

        Returns
        -------
        labels : np.ndarray of shape (m,)
            Cluster labels in {0, ..., n_clusters - 1}.
        """
        self.fit(X, y)
        assert self.labels_ is not None
        return self.labels_


class RobustSpectralClustering:
    """Robust Spectral Clustering (Bojchevski, Matkovic & Günnemann, KDD 2017).

    Re-implemented from the algorithm description. The paper under study ran
    RSC "with default values", so the defaults below are those of the authors'
    public implementation: nn=15, theta=20, m=0.5, laplacian=1, n_iter=50.

    Model: the binary symmetric k-NN graph A = A_g + A_c is a clean graph A_g
    plus a sparse corruption A_c. Alternating optimisation:

    1. Spectral step: H = eigenvectors of the k smallest eigenvalues h of
       L u = h u (laplacian=0, L = D - A_g) or L u = h D u (laplacian=1,
       random-walk Laplacian), all computed on the current A_g.
    2. Stop when the trace sum(h) no longer decreases (by more than 1e-10).
    3. Corruption step: every edge (i, j) of the ORIGINAL A gets the score
       p_ij = ||H_i - H_j||^2 (laplacian=0), or
       p_ij = ||H_i - H_j||^2 - sum_l h_l H_il^2 - sum_l h_l H_jl^2 (laplacian=1).
       Edges are removed greedily by decreasing p_ij > 0, at most ``theta`` in
       total (a global budget) and at most floor(m * deg_i) at each endpoint
       (deg from the original A). A_g = A - A_c is rebuilt from A each round.
    4. Final labels: k-means on H (rows L2-normalised if ``normalize``).

    The generalised problem L u = h D u is solved through the equivalent
    standard problem on D^{-1/2} A_g D^{-1/2} (h = 1 - mu, u = D^{-1/2} v), and
    the smallest eigenvalues of L through the largest of (c I - L); both avoid
    ARPACK's slow "smallest magnitude" mode and give the same eigenpairs.

    Parameters
    ----------
    n_clusters : int
        Number of clusters k (also the number of eigenvectors).
    n_neighbors : int, default=15
        k of the k-NN graph (point itself excluded).
    theta : int, default=20
        Global number of corrupted edges removed per round.
    m : float, default=0.5
        Maximum fraction of its edges a node may lose.
    laplacian : {0, 1}, default=1
        0: unnormalised Laplacian; 1: random-walk Laplacian.
    n_iter : int, default=50
        Maximum number of alternating rounds.
    normalize : bool, default=False
        L2-normalise the rows of H before k-means.
    n_init : int, default=10
        Number of k-means restarts.
    random_state : int, default=42
        Seed of the eigensolver start vector and of k-means.
    """

    def __init__(
        self,
        n_clusters: int,
        n_neighbors: int = 15,
        theta: int = 20,
        m: float = 0.5,
        laplacian: int = 1,
        n_iter: int = 50,
        normalize: bool = False,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        if laplacian not in (0, 1):
            raise ValueError("laplacian must be 0 (L) or 1 (L_rw)")
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.theta = theta
        self.m = m
        self.laplacian = laplacian
        self.n_iter = n_iter
        self.normalize = normalize
        self.n_init = n_init
        self.random_state = random_state
        self.labels_: Optional[np.ndarray] = None
        self.embedding_: Optional[np.ndarray] = None
        self.n_iter_: int = 0
        self.removed_edges_: int = 0

    def _spectral_step(self, Ag: sparse.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
        """Return the k smallest eigenvalues h and eigenvectors H of the chosen Laplacian."""
        k = self.n_clusters
        deg = np.asarray(Ag.sum(axis=1)).ravel()
        if self.laplacian == 1:
            inv_sqrt = np.zeros_like(deg)
            inv_sqrt[deg > 0] = 1.0 / np.sqrt(deg[deg > 0])
            A_sym = normalize_adjacency(Ag, alpha=0.5)
            mu, V = _component_eigendecomposition(A_sym, d=k, which="LA", random_state=self.random_state)
            h = 1.0 - mu
            H = V * inv_sqrt[:, None]  # u = D^{-1/2} v, so that u^T D u = 1
        else:
            c = 2.0 * float(deg.max()) + 1.0  # spectrum of L lies in [0, 2 max deg]
            L = sparse.diags(deg) - Ag
            M = (sparse.identity(Ag.shape[0], format="csr") * c - L).tocsr()
            mu, H = _component_eigendecomposition(M, d=k, which="LA", random_state=self.random_state)
            h = c - mu
        h = np.where(np.abs(h) < 1e-10, 0.0, h)
        order = np.argsort(h, kind="stable")
        return h[order], H[:, order]

    def fit_predict(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit RSC on the feature matrix X and return the cluster labels.

        Parameters
        ----------
        X : np.ndarray of shape (m, n)
            Input feature matrix.
        y : Ignored
            Not used.

        Returns
        -------
        labels : np.ndarray of shape (m,)
            Cluster labels.
        """
        A = build_knn_graph(X, n_neighbors=self.n_neighbors, symmetrize="union")
        n = A.shape[0]
        deg0 = np.asarray(A.sum(axis=1)).ravel()
        lower = sparse.tril(A, k=-1).tocoo()
        e_i, e_j = lower.row, lower.col

        Ag = A.copy()
        prev_trace = np.inf
        H = np.zeros((n, self.n_clusters))
        for it in range(self.n_iter):
            h, H = self._spectral_step(Ag)
            self.n_iter_ = it + 1
            trace = float(h.sum())
            if self.theta == 0 or prev_trace - trace < 1e-10:
                break
            prev_trace = trace

            if self.laplacian == 1:
                scaled = (H ** 2) @ h  # sum_l h_l H_il^2 for every node i
                score = np.sum((H[e_i] - H[e_j]) ** 2, axis=1) - scaled[e_i] - scaled[e_j]
            else:
                score = np.sum((H[e_i] - H[e_j]) ** 2, axis=1)

            allowed = np.floor(self.m * deg0).astype(np.int64)
            removed_i, removed_j = [], []
            for e in np.argsort(-score, kind="stable"):
                if len(removed_i) >= self.theta or score[e] <= 0:
                    break
                i, j = e_i[e], e_j[e]
                if allowed[i] > 0 and allowed[j] > 0:
                    allowed[i] -= 1
                    allowed[j] -= 1
                    removed_i.append(i)
                    removed_j.append(j)

            self.removed_edges_ = len(removed_i)
            Ac = sparse.csr_matrix(
                (np.ones(len(removed_i)), (removed_i, removed_j)), shape=(n, n)
            )
            Ac = Ac.maximum(Ac.T)
            Ag = (A - Ac).tocsr()
            Ag.eliminate_zeros()

        emb = H
        if self.normalize:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = emb / np.where(norms > 1e-12, norms, 1.0)
        self.embedding_ = emb
        km = KMeans(n_clusters=self.n_clusters, n_init=self.n_init, random_state=self.random_state)
        self.labels_ = km.fit_predict(emb)
        return self.labels_
