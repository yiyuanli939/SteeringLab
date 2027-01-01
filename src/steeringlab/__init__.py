"""SteeringLab: mechanistic representation steering, calibration geometry, and auditing."""

from steeringlab.core import (
    AtomicOutcome,
    CostRecord,
    ModelCapabilities,
    ObservationSite,
    PreregSpec,
    RunManifest,
    RunStore,
    SeedSpec,
)
from steeringlab.geometry import (
    DegenerateProjectionError,
    SubspaceValidationReport,
    apply_weight_ortho,
    build_direction,
    compile_bias_free_affine,
    origin_position,
    refusal_axis_position,
    validate_subspace_direction,
)
from steeringlab.interventions import DirectionalHookManager, verify_realized_coordinates
from steeringlab.models import ModelAdapter
from steeringlab.representations import StreamingMoments
from steeringlab.statistics import (
    cluster_bootstrap_diff,
    early_dominance_violations,
    exact_mcnemar_pvalue,
    paired_transition_matrix,
    site_only_error_floor,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AtomicOutcome",
    "CostRecord",
    "DegenerateProjectionError",
    "DirectionalHookManager",
    "ModelAdapter",
    "ModelCapabilities",
    "ObservationSite",
    "PreregSpec",
    "RunManifest",
    "RunStore",
    "SeedSpec",
    "StreamingMoments",
    "SubspaceValidationReport",
    "apply_weight_ortho",
    "build_direction",
    "cluster_bootstrap_diff",
    "compile_bias_free_affine",
    "early_dominance_violations",
    "exact_mcnemar_pvalue",
    "origin_position",
    "paired_transition_matrix",
    "refusal_axis_position",
    "site_only_error_floor",
    "validate_subspace_direction",
    "verify_realized_coordinates",
]
