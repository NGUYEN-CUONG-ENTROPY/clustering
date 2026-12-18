"""SpectACl: From-scratch implementation, extensions, metrics, and data utilities."""

from .model import (
    SpectACl,
    RobustSpectralClustering,
    build_epsilon_graph,
    build_knn_graph,
    epsilon_for_target_density,
    estimate_epsilon,
    normalize_adjacency,
    compute_average_density,
    rayleigh_quotient,
)
from .metrics import (
    clustering_accuracy,
    clustering_f_measure,
    evaluate_clustering,
    compute_relative_deviation,
)

__all__ = [
    "SpectACl",
    "RobustSpectralClustering",
    "build_epsilon_graph",
    "build_knn_graph",
    "epsilon_for_target_density",
    "estimate_epsilon",
    "normalize_adjacency",
    "compute_average_density",
    "rayleigh_quotient",
    "clustering_accuracy",
    "clustering_f_measure",
    "evaluate_clustering",
    "compute_relative_deviation",
]
