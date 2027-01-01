"""Rank-revealing SVD subspace builders and static weight-space projection operators.

All linear algebra runs in `float64` and rejects degenerate/collapsed projections loudly
rather than silently returning zero vectors. In particular, unpivoted reduced QR is
never used because rank-deficient calibration matrices (e.g., repeated or highly
correlated video timesteps/layers) cause QR to fill null-space columns with arbitrary
orthogonal vectors that can erase valid target directions.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

DirectionMethod = Literal["dim", "site_proj", "al_proj", "svd_proj", "whitened_min_kl"]


class DegenerateProjectionError(ValueError):
    """Raised when a direction or projected residual collapses below numerical tolerance."""


def unit_vector(v: torch.Tensor, min_norm: float = 1e-8) -> torch.Tensor:
    """Return a float64 unit vector, raising loudly if `||v|| < min_norm`."""
    vf = v.detach().to(device="cpu", dtype=torch.float64)
    if vf.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {tuple(vf.shape)}")
    n = float(vf.norm().item())
    if not math.isfinite(n) or n < min_norm:
        raise DegenerateProjectionError(
            f"Vector norm {n:.3e} is below min_norm={min_norm:.3e}; refusing to normalize."
        )
    return vf / n


def orthonormal_basis_svd(
    vectors: torch.Tensor,
    *,
    rtol: float | None = None,
    energy: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute a rank-revealing float64 orthonormal basis for `span(rows of vectors)`.

    Args:
        vectors: `[K, D]` (or `[D]`) calibration vectors.
        rtol: Optional relative singular-value tolerance. Defaults to `max(K, D) * eps_f64`.
        energy: Optional cumulative squared-singular-value fraction in `(0, 1]` to retain
            among positive-rank singular directions (useful for large `(layer x timestep)` sets).

    Returns:
        `(Q, singular_values, numerical_rank)` where `Q` has shape `[D, k_kept]`.
    """
    b = vectors.detach().to(device="cpu", dtype=torch.float64)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    if b.ndim != 2:
        raise ValueError(f"Expected 1D or 2D calibration tensor, got shape {tuple(b.shape)}")

    k_rows, dim = b.shape
    if k_rows == 0:
        return torch.zeros((dim, 0), dtype=torch.float64), torch.zeros(0, dtype=torch.float64), 0

    u_mat, s_vals, _ = torch.linalg.svd(b.T, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals[0].item()) == 0.0:
        return torch.zeros((dim, 0), dtype=torch.float64), s_vals, 0

    eps = torch.finfo(torch.float64).eps
    rel = float(max(k_rows, dim)) * eps if rtol is None else float(rtol)
    tol = rel * float(s_vals[0].item())
    rank = int((s_vals > tol).sum().item())

    if rank == 0:
        return torch.zeros((dim, 0), dtype=torch.float64), s_vals, 0

    k_keep = rank
    if energy is not None:
        if not (0.0 < energy <= 1.0):
            raise ValueError(f"energy must be in (0, 1], got {energy}")
        if energy < 1.0:
            s_pos = s_vals[:rank]
            sq = s_pos * s_pos
            cum = torch.cumsum(sq, dim=0) / sq.sum()
            k_keep = min(rank, int((cum < energy).sum().item()) + 1)

    return u_mat[:, :k_keep].contiguous(), s_vals, rank


def build_direction(
    *,
    h_site: torch.Tensor,
    b_matrix: torch.Tensor,
    site_idx: int = 0,
    method: DirectionMethod = "al_proj",
    svd_energy: float = 0.99,
    rtol: float | None = None,
    min_residual_norm: float = 1e-6,
    benign_cov: torch.Tensor | None = None,
    cov_ridge: float = 1e-3,
) -> torch.Tensor:
    """Construct a unit float64 steering/ablation direction under the requested method.

    Methods:
      - `dim`: standard difference in means `(h_site - b_site) / ||...||`.
      - `site_proj`: orthogonalize DIM against the extraction-site harmless mean `b_site`.
      - `al_proj`: rank-revealing SVD orthogonalization against the full harmless subspace `B`.
      - `svd_proj`: SVD orthogonalization against the top-`svd_energy` principal subspace of `B`.
      - `whitened_min_kl`: covariance-whitened direction `(C_0 + ridge * I)^{-1} (h_site - b_site)`.
    """
    b_mat = b_matrix.detach().to(device="cpu", dtype=torch.float64)
    if b_mat.ndim == 1:
        b_mat = b_mat.unsqueeze(0)
    if not (0 <= site_idx < b_mat.shape[0]):
        raise IndexError(f"site_idx={site_idx} out of bounds for b_matrix rows={b_mat.shape[0]}")

    h = h_site.detach().to(device="cpu", dtype=torch.float64)
    diff = h - b_mat[site_idx]
    u = unit_vector(diff, min_norm=min_residual_norm)

    if method == "dim":
        return u

    if method == "site_proj":
        q_basis, _, _ = orthonormal_basis_svd(b_mat[site_idx : site_idx + 1], rtol=rtol)
        residual = u - q_basis @ (q_basis.T @ u)
        return unit_vector(residual, min_norm=min_residual_norm)

    if method == "al_proj":
        q_basis, _, _ = orthonormal_basis_svd(b_mat, rtol=rtol, energy=None)
        residual = u - q_basis @ (q_basis.T @ u)
        return unit_vector(residual, min_norm=min_residual_norm)

    if method == "svd_proj":
        q_basis, _, _ = orthonormal_basis_svd(b_mat, rtol=rtol, energy=svd_energy)
        residual = u - q_basis @ (q_basis.T @ u)
        return unit_vector(residual, min_norm=min_residual_norm)

    if method == "whitened_min_kl":
        if benign_cov is None:
            raise ValueError("benign_cov is required for method='whitened_min_kl'")
        cov = benign_cov.detach().to(device="cpu", dtype=torch.float64)
        dim = h.shape[0]
        if cov.shape != (dim, dim):
            raise ValueError(f"Expected benign_cov shape {(dim, dim)}, got {tuple(cov.shape)}")
        eye = torch.eye(dim, dtype=torch.float64)
        # Scale ridge relative to mean diagonal variance for scale-invariant conditioning.
        scale = max(float(torch.trace(cov).item()) / float(dim), 1.0)
        reg_cov = 0.5 * (cov + cov.T) + (cov_ridge * scale) * eye
        raw = torch.linalg.solve(reg_cov, diff)
        return unit_vector(raw, min_norm=min_residual_norm)

    raise ValueError(f"Unknown direction method: {method!r}")


def rotated_direction(
    u_all: torch.Tensor,
    e_hat: torch.Tensor,
    phi_rad: float,
) -> torch.Tensor:
    """Return `cos(phi) * u_all + sin(phi) * e_hat` after verifying unit orthogonality."""
    ua = unit_vector(u_all)
    eh = unit_vector(e_hat)
    if abs(float(ua.dot(eh).item())) > 1e-5:
        raise ValueError("u_all and e_hat must be orthogonal unit vectors.")
    return unit_vector(math.cos(phi_rad) * ua + math.sin(phi_rad) * eh)


@torch.no_grad()
def apply_weight_ortho(
    weights: list[torch.nn.Parameter],
    direction: torch.Tensor,
    *,
    alpha: float = 1.0,
    norm_preserving: bool = False,
    axis: Literal["auto", "out", "in"] = "auto",
) -> None:
    """Project `direction` out of residual-stream writer matrices in float64.

    Args:
        weights: Parameters to edit in-place.
        direction: 1D unit vector (normalized in float64).
        alpha: Projection strength (1.0 = exact orthogonal projection).
        norm_preserving: If True, rescale each edited column/row back to its original L2 norm
            (norm-preserving orthogonalization).
        axis: Which dimension aligns with the residual stream (`"out"` for `[d_out, d_in]`
            Linear weights, `"in"` for `[vocab, d_model]` embeddings, or `"auto"`).
    """
    u = unit_vector(direction)
    d = u.shape[0]
    for param in weights:
        orig_dtype = param.dtype
        orig_device = param.device
        wf = param.data.detach().to(device="cpu", dtype=torch.float64)
        if wf.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {tuple(wf.shape)}")

        if axis == "out" or (axis == "auto" and wf.shape[0] == d and wf.shape[1] != d):
            w_new = wf - alpha * torch.outer(u, u @ wf)
            if norm_preserving:
                old_n = wf.norm(dim=0, keepdim=True).clamp_min(1e-12)
                new_n = w_new.norm(dim=0, keepdim=True).clamp_min(1e-12)
                w_new = w_new * (old_n / new_n)
        elif axis == "in" or (axis == "auto" and wf.shape[1] == d and wf.shape[0] != d):
            w_new = wf - alpha * torch.outer(wf @ u, u)
            if norm_preserving:
                old_n = wf.norm(dim=1, keepdim=True).clamp_min(1e-12)
                new_n = w_new.norm(dim=1, keepdim=True).clamp_min(1e-12)
                w_new = w_new * (old_n / new_n)
        elif axis == "auto" and wf.shape[0] == d and wf.shape[1] == d:
            # Square projection (e.g., o_proj): residual stream is dim 0 in nn.Linear.
            w_new = wf - alpha * torch.outer(u, u @ wf)
            if norm_preserving:
                old_n = wf.norm(dim=0, keepdim=True).clamp_min(1e-12)
                new_n = w_new.norm(dim=0, keepdim=True).clamp_min(1e-12)
                w_new = w_new * (old_n / new_n)
        else:
            raise ValueError(f"Weight shape {tuple(wf.shape)} does not match direction dim {d}")

        param.data.copy_(w_new.to(device=orig_device, dtype=orig_dtype))


@torch.no_grad()
def compile_bias_free_affine(
    weight: torch.Tensor,
    direction: torch.Tensor,
    z_inputs: torch.Tensor,
    kappa: float,
    *,
    ridge: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compile an affine centred shift `W' z = (I - u u^T) W z + kappa * u` into bias-free weights.

    Solves `min_v ||Z v - 1||_2^2 + ridge * ||v||_2^2` in float64 using dual or primal
    form depending on shape, then forms `W' = (I - u u^T) W + kappa * u v^T`.

    Returns `(w_new_float64, reader_v_float64, fit_stats)`. Always evaluate `reader_v` on
    held-out activations before trusting constant-offset approximation quality.
    """
    u = unit_vector(direction)
    wf = weight.detach().to(device="cpu", dtype=torch.float64)
    zf = z_inputs.detach().to(device="cpu", dtype=torch.float64)
    if wf.ndim != 2 or zf.ndim != 2:
        raise ValueError("weight and z_inputs must be 2D tensors.")
    if wf.shape[0] != u.shape[0] or wf.shape[1] != zf.shape[1]:
        raise ValueError(
            f"Incompatible shapes: W={tuple(wf.shape)}, u={tuple(u.shape)}, Z={tuple(zf.shape)}"
        )

    n_samples, d_in = zf.shape
    ones = torch.ones(n_samples, dtype=torch.float64)
    if n_samples < d_in:
        gram = zf @ zf.T + ridge * torch.eye(n_samples, dtype=torch.float64)
        v = zf.T @ torch.linalg.solve(gram, ones)
    else:
        gram = zf.T @ zf + ridge * torch.eye(d_in, dtype=torch.float64)
        v = torch.linalg.solve(gram, zf.T @ ones)

    preds = zf @ v
    w_new = wf - torch.outer(u, u @ wf) + float(kappa) * torch.outer(u, v)
    stats = {
        "n_samples": n_samples,
        "d_in": d_in,
        "ridge": float(ridge),
        "pred_mean": float(preds.mean().item()),
        "pred_std": float(preds.std(unbiased=False).item()),
        "max_abs_const_err": float((preds - 1.0).abs().max().item()),
        "reader_norm": float(v.norm().item()),
    }
    return w_new, v, stats
