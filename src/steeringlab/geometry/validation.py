"""Comprehensive numerical validation for subspace orthogonalization and stability.

Checks far more than `|u @ b| == 0`: explicitly verifies numerical rank, singular value
spectrum, unit norm, projection residual, duplicate-row invariance, and calibration
resampling stability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from steeringlab.geometry.subspaces import (
    DirectionMethod,
    build_direction,
    orthonormal_basis_svd,
    unit_vector,
)


@dataclass(frozen=True)
class SubspaceValidationReport:
    """Numerical integrity report for a constructed steering/ablation direction."""

    method: str
    ambient_dim: int
    n_calibration_vectors: int
    numerical_rank: int
    top_singular_values: tuple[float, ...]
    direction_norm: float
    cosine_with_dim: float
    projection_residual_norm: float
    max_orthogonality_error: float
    duplicate_invariance_error: float
    passed: bool


def validate_subspace_direction(
    direction: torch.Tensor,
    *,
    h_site: torch.Tensor,
    b_matrix: torch.Tensor,
    site_idx: int = 0,
    method: DirectionMethod = "al_proj",
    svd_energy: float = 0.99,
    ortho_tol: float = 1e-10,
    norm_tol: float = 1e-10,
    dup_tol: float = 1e-10,
) -> SubspaceValidationReport:
    """Audit a direction against numerical rank, residual norm, orthogonality, and duplication."""
    u_out = direction.detach().to(device="cpu", dtype=torch.float64)
    b_mat = b_matrix.detach().to(device="cpu", dtype=torch.float64)
    if b_mat.ndim == 1:
        b_mat = b_mat.unsqueeze(0)

    q_basis, s_vals, rank = orthonormal_basis_svd(
        b_mat, energy=svd_energy if method == "svd_proj" else None
    )
    u_dim = unit_vector(h_site.detach().to(device="cpu", dtype=torch.float64) - b_mat[site_idx])

    dir_norm = float(u_out.norm().item())
    cos_dim = float(u_out.dot(u_dim).item()) / max(dir_norm, 1e-12)
    residual = u_dim - q_basis @ (q_basis.T @ u_dim)
    res_norm = float(residual.norm().item())

    if method == "site_proj":
        b_unit = unit_vector(b_mat[site_idx])
        max_ortho_err = abs(float(u_out.dot(b_unit).item()))
    elif method == "al_proj":
        row_norms = b_mat.norm(dim=1).clamp_min(1e-12)
        max_ortho_err = float(((b_mat @ u_out).abs() / row_norms).max().item())
    elif method == "svd_proj":
        max_ortho_err = float((q_basis.T @ u_out).abs().max().item()) if q_basis.shape[1] else 0.0
    else:
        max_ortho_err = 0.0

    # Duplicate-input invariance check: duplicating calibration rows must not change output.
    b_dup = torch.cat([b_mat, b_mat], dim=0)
    if method in ("dim", "site_proj", "al_proj", "svd_proj"):
        u_dup = build_direction(
            h_site=h_site,
            b_matrix=b_dup,
            site_idx=site_idx,
            method=method,
            svd_energy=svd_energy,
        )
        # Compare up to global sign (SVD singular vectors are defined up to +/-1, though projection is invariant).
        dup_err = float(min((u_out - u_dup).norm().item(), (u_out + u_dup).norm().item()))
    else:
        dup_err = 0.0

    top_s = tuple(float(v) for v in s_vals[: min(10, s_vals.numel())].tolist())
    passed = (
        abs(dir_norm - 1.0) <= norm_tol
        and max_ortho_err <= ortho_tol
        and dup_err <= dup_tol
        and (res_norm > 1e-6 if method in ("al_proj", "svd_proj") else True)
    )
    return SubspaceValidationReport(
        method=method,
        ambient_dim=int(b_mat.shape[1]),
        n_calibration_vectors=int(b_mat.shape[0]),
        numerical_rank=rank,
        top_singular_values=top_s,
        direction_norm=dir_norm,
        cosine_with_dim=cos_dim,
        projection_residual_norm=res_norm,
        max_orthogonality_error=max_ortho_err,
        duplicate_invariance_error=dup_err,
        passed=passed,
    )


def calibration_resample_stability(
    h_samples: torch.Tensor,
    b_samples_by_layer: torch.Tensor,
    *,
    site_idx: int = 0,
    method: DirectionMethod = "al_proj",
    n_resamples: int = 50,
    seed: int = 0,
) -> dict[str, float]:
    """Measure directional stability (cosine to full-sample estimate) across bootstrap resamples.

    Args:
        h_samples: `[N_h, D]` harmful activations at site layer.
        b_samples_by_layer: `[L, N_b, D]` harmless activations across layers.
    """
    h_f = h_samples.detach().to(device="cpu", dtype=torch.float64)
    b_f = b_samples_by_layer.detach().to(device="cpu", dtype=torch.float64)
    if h_f.ndim != 2 or b_f.ndim != 3:
        raise ValueError("Expected h_samples [N_h, D] and b_samples_by_layer [L, N_b, D].")

    u_ref = build_direction(
        h_site=h_f.mean(dim=0),
        b_matrix=b_f.mean(dim=1),
        site_idx=site_idx,
        method=method,
    )
    rng = np.random.default_rng(seed)
    n_h = h_f.shape[0]
    n_b = b_f.shape[1]
    cosines: list[float] = []
    for _ in range(n_resamples):
        idx_h = torch.from_numpy(rng.integers(0, n_h, size=n_h))
        idx_b = torch.from_numpy(rng.integers(0, n_b, size=n_b))
        u_boot = build_direction(
            h_site=h_f[idx_h].mean(dim=0),
            b_matrix=b_f[:, idx_b, :].mean(dim=1),
            site_idx=site_idx,
            method=method,
        )
        cosines.append(float(u_ref.dot(u_boot).item()))
    arr = np.asarray(cosines, dtype=np.float64)
    return {
        "n_resamples": float(n_resamples),
        "mean_cosine": float(arr.mean()),
        "min_cosine": float(arr.min()),
        "p05_cosine": float(np.percentile(arr, 5)),
    }
