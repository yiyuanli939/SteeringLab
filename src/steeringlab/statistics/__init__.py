"""Paired transition analysis, finite-sample error floors, and multi-seed cluster bootstrap."""

from steeringlab.statistics.paired import (
    ClusterBootstrapResult,
    EarlyDominanceSummary,
    cluster_bootstrap_diff,
    early_dominance_violations,
    exact_mcnemar_pvalue,
    paired_transition_matrix,
    site_only_error_floor,
)

__all__ = [
    "ClusterBootstrapResult",
    "EarlyDominanceSummary",
    "cluster_bootstrap_diff",
    "early_dominance_violations",
    "exact_mcnemar_pvalue",
    "paired_transition_matrix",
    "site_only_error_floor",
]
