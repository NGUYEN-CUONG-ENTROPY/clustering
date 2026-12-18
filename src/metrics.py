"""Clustering evaluation metrics (supervised, unsupervised, and deviation).

Implements Hungarian-matched Accuracy (ACC), Hungarian-matched Macro F-measure
(following Section 4.1 of Hess et al., AAAI 2019), Normalized Mutual Information
(NMI), Adjusted Rand Index (ARI), Silhouette Score, Davies-Bouldin Index, and
Calinski-Harabasz Index.

Owner: Nguyễn Tiến Cường (MSSV: 24127337)
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from .model import compute_average_density


def _build_contingency(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build contingency matrix C[i, j] = count(y_pred == pred_classes[i] & y_true == true_classes[j])."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    true_classes, t_inv = np.unique(y_t, return_inverse=True)
    pred_classes, p_inv = np.unique(y_p, return_inverse=True)

    C = np.zeros((len(pred_classes), len(true_classes)), dtype=np.int64)
    np.add.at(C, (p_inv, t_inv), 1)
    return C, pred_classes, true_classes


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute clustering accuracy (ACC) via optimal Hungarian label matching.

    Parameters
    ----------
    y_true : np.ndarray of shape (m,)
        Ground-truth class labels.
    y_pred : np.ndarray of shape (m,)
        Predicted cluster labels (may include noise label -1 from DBSCAN).

    Returns
    -------
    float
        Optimal one-to-one matched accuracy in [0, 1].
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) == 0:
        return 0.0
    C, _, _ = _build_contingency(y_t, y_p)
    row_ind, col_ind = linear_sum_assignment(-C)
    return float(C[row_ind, col_ind].sum() / len(y_t))


def clustering_f_measure(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Hungarian-matched Macro F-measure as defined in Section 4.1.

    Finds the bijection sigma maximizing sum_s F(s, sigma(s)) via the Hungarian
    algorithm and returns the macro average (1 / r) * sum_s F(s, sigma(s)) in [0, 1],
    where F(s, t) = 2 * pre(s, t) * rec(s, t) / (pre(s, t) + rec(s, t)).

    Note: In the original AAAI-19 paper (p. 6), the normalization factor 1/r was
    omitted in the printed sum formula despite stating F in [0, 1].

    Parameters
    ----------
    y_true : np.ndarray of shape (m,)
        Ground-truth class labels.
    y_pred : np.ndarray of shape (m,)
        Predicted cluster labels.

    Returns
    -------
    float
        Macro-averaged Hungarian-matched F-measure in [0, 1].
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) == 0:
        return 0.0

    C, _, true_classes = _build_contingency(y_t, y_p)
    r = len(true_classes)
    pred_sizes = C.sum(axis=1, keepdims=True).astype(np.float64)
    true_sizes = C.sum(axis=0, keepdims=True).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_sizes > 0, C / pred_sizes, 0.0)
        recall = np.where(true_sizes > 0, C / true_sizes, 0.0)
        denom = precision + recall
        F_mat = np.where(denom > 0, 2.0 * precision * recall / denom, 0.0)

    row_ind, col_ind = linear_sum_assignment(-F_mat)
    return float(F_mat[row_ind, col_ind].sum() / r)


def compute_relative_deviation(ours: float, paper: float) -> float:
    """Compute relative percentage deviation ((ours - paper) / paper) * 100.

    Parameters
    ----------
    ours : float
        Metric value obtained by our reproduction.
    paper : float
        Reference metric value reported in the original paper.

    Returns
    -------
    float
        Percentage deviation, or ``np.nan`` if ``paper == 0``.
    """
    if paper == 0.0 or np.isnan(paper):
        return float("nan")
    return float(((ours - paper) / abs(paper)) * 100.0)


def evaluate_clustering(
    y_true: Optional[np.ndarray],
    y_pred: np.ndarray,
    X: Optional[np.ndarray] = None,
    W: Optional[Union[np.ndarray, sparse.spmatrix]] = None,
    nmi_average_method: str = "arithmetic",
    silhouette_sample_size: Optional[int] = 5000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute comprehensive supervised and unsupervised clustering metrics.

    Parameters
    ----------
    y_true : np.ndarray or None
        Ground-truth labels (if available).
    y_pred : np.ndarray
        Predicted cluster assignments.
    X : np.ndarray or None, default=None
        Feature matrix for computing internal metrics (Silhouette, DBI, CHI).
    W : np.ndarray or scipy.sparse.spmatrix or None, default=None
        Adjacency matrix for computing SpectACl average cluster density (Eq. 6).
    nmi_average_method : str, default="arithmetic"
        Averaging method passed to scikit-learn's normalized_mutual_info_score.
    silhouette_sample_size : int or None, default=5000
        Optional subsample size for Silhouette Score on large datasets.
    random_state : int, default=42
        Random seed used when subsampling Silhouette Score.

    Returns
    -------
    dict of str -> float
        Dictionary containing ACC, F1, NMI, NMI_geom, ARI, AMI (when y_true is given),
        Silhouette, DBI, CHI (when X is given and >=2 clusters exist),
        n_clusters_found, and AvgDensity (when W is given).
    """
    y_p = np.asarray(y_pred)
    unique_valid = [c for c in np.unique(y_p) if c >= 0]
    results: Dict[str, float] = {
        "n_clusters_found": float(len(unique_valid)),
        "noise_ratio": float(np.mean(y_p < 0)),
    }

    if y_true is not None:
        y_t = np.asarray(y_true)
        results["ACC"] = clustering_accuracy(y_t, y_p)
        results["F1"] = clustering_f_measure(y_t, y_p)
        results["NMI"] = float(
            normalized_mutual_info_score(y_t, y_p, average_method=nmi_average_method)
        )
        results["NMI_geom"] = float(
            normalized_mutual_info_score(y_t, y_p, average_method="geometric")
        )
        results["ARI"] = float(adjusted_rand_score(y_t, y_p))
        # Chance-adjusted NMI: with many clusters (SNAP has r = 42) even a random
        # partition reaches NMI ~ 0.20, so AMI is reported alongside NMI.
        results["AMI"] = float(adjusted_mutual_info_score(y_t, y_p))

    if X is not None:
        X_arr = np.asarray(X, dtype=np.float64)
        n_unique_all = len(np.unique(y_p))
        if 2 <= n_unique_all < len(y_p):
            sample_n = (
                min(silhouette_sample_size, len(y_p))
                if silhouette_sample_size is not None
                else None
            )
            results["Silhouette"] = float(
                silhouette_score(X_arr, y_p, sample_size=sample_n, random_state=random_state)
            )
            results["DBI"] = float(davies_bouldin_score(X_arr, y_p))
            results["CHI"] = float(calinski_harabasz_score(X_arr, y_p))
        else:
            results["Silhouette"] = float("nan")
            results["DBI"] = float("nan")
            results["CHI"] = float("nan")

    if W is not None:
        results["AvgDensity"] = compute_average_density(y_p, W)

    return results
