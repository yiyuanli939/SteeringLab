"""Rank-revealing subspace geometry, calibration diagnostics, and numerical validation."""

from steeringlab.geometry.diagnostics import (
    DepthProfilePoint,
    compute_depth_profile,
    origin_position,
    refusal_axis_position,
    residual_separation_fraction,
)
from steeringlab.geometry.subspaces import (
    DegenerateProjectionError,
    apply_weight_ortho,
    build_direction,
    compile_bias_free_affine,
    orthonormal_basis_svd,
    rotated_direction,
    unit_vector,
)
from steeringlab.geometry.validation import (
    SubspaceValidationReport,
    calibration_resample_stability,
    validate_subspace_direction,
)

__all__ = [
    "DegenerateProjectionError",
    "DepthProfilePoint",
    "SubspaceValidationReport",
    "apply_weight_ortho",
    "build_direction",
    "calibration_resample_stability",
    "compile_bias_free_affine",
    "compute_depth_profile",
    "origin_position",
    "orthonormal_basis_svd",
    "refusal_axis_position",
    "residual_separation_fraction",
    "rotated_direction",
    "unit_vector",
    "validate_subspace_direction",
]
