"""Unit tests for rank-revealing SVD subspaces, numerical validation, and streaming moments."""

from __future__ import annotations

import math

import pytest
import torch

from steeringlab.geometry import (
    DegenerateProjectionError,
    apply_weight_ortho,
    build_direction,
    calibration_resample_stability,
    compile_bias_free_affine,
    compute_depth_profile,
    origin_position,
    orthonormal_basis_svd,
    refusal_axis_position,
    residual_separation_fraction,
    rotated_direction,
    validate_subspace_direction,
)
from steeringlab.representations import StreamingMoments


def test_al_proj_duplicate_row_invariance_regression() -> None:
    """Regression test for the unpivoted reduced-QR bug on rank-deficient calibration sets.

    With u = (0, 1, 0) and b = (1, 0, 0), duplicating b twice yields a rank-1 matrix
    whose naive reduced QR fills the second column with (0, 1, 0) and silently erases u.
    Rank-revealing SVD must return the exact unit vector (0, 1, 0) in both cases.
    """
    h_site = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    b_single = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    b_dup = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    b_tri = torch.tensor(
        [[1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=torch.float64
    )

    u1 = build_direction(h_site=h_site, b_matrix=b_single, site_idx=0, method="al_proj")
    u2 = build_direction(h_site=h_site, b_matrix=b_dup, site_idx=0, method="al_proj")
    u3 = build_direction(h_site=h_site, b_matrix=b_tri, site_idx=0, method="al_proj")

    expected = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    assert torch.allclose(u1, expected, atol=1e-12)
    assert torch.allclose(u2, expected, atol=1e-12)
    assert torch.allclose(u3, expected, atol=1e-12)

    report = validate_subspace_direction(u2, h_site=h_site, b_matrix=b_dup, site_idx=0)
    assert report.passed
    assert report.numerical_rank == 1
    assert abs(report.direction_norm - 1.0) < 1e-12
    assert report.max_orthogonality_error < 1e-12
    assert report.duplicate_invariance_error < 1e-12


def test_degenerate_projection_raises_loudly() -> None:
    """When u lies entirely inside span(B), build_direction must raise rather than return zero."""
    h_site = torch.tensor([3.0, 0.0, 0.0], dtype=torch.float64)
    b_mat = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(DegenerateProjectionError):
        build_direction(h_site=h_site, b_matrix=b_mat, site_idx=0, method="al_proj")


def test_svd_energy_truncation_and_rank_detection() -> None:
    gen = torch.Generator().manual_seed(7)
    base = torch.randn((4, 32), generator=gen, dtype=torch.float64)
    # Construct 12 rows spanning only rank 4.
    coeffs = torch.randn((12, 4), generator=gen, dtype=torch.float64)
    b_mat = coeffs @ base
    q_full, s_vals, rank = orthonormal_basis_svd(b_mat)
    assert rank == 4
    assert q_full.shape == (32, 4)
    assert torch.allclose(q_full.T @ q_full, torch.eye(4, dtype=torch.float64), atol=1e-12)
    assert float(s_vals[4].item()) < 1e-12

    h_site = b_mat[0] + torch.randn(32, generator=gen, dtype=torch.float64)
    u_svd = build_direction(
        h_site=h_site, b_matrix=b_mat, site_idx=0, method="svd_proj", svd_energy=0.95
    )
    rep = validate_subspace_direction(
        u_svd, h_site=h_site, b_matrix=b_mat, site_idx=0, method="svd_proj", svd_energy=0.95
    )
    assert rep.passed
    assert rep.numerical_rank == 4


def test_whitened_min_kl_suppresses_high_variance_benign_axis() -> None:
    # Axis 0 has huge benign variance (100.0); axis 1 has tiny benign variance (0.01).
    cov = torch.diag(torch.tensor([100.0, 0.01, 1.0], dtype=torch.float64))
    h_site = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    b_mat = torch.zeros((1, 3), dtype=torch.float64)

    u_white = build_direction(
        h_site=h_site,
        b_matrix=b_mat,
        site_idx=0,
        method="whitened_min_kl",
        benign_cov=cov,
        cov_ridge=1e-6,
    )
    # Whitened direction must concentrate strongly on the low-variance axis 1.
    assert abs(float(u_white[1].item())) > 0.99
    assert abs(float(u_white[0].item())) < 0.01


def test_apply_weight_ortho_exact_and_norm_preserving() -> None:
    gen = torch.Generator().manual_seed(11)
    lin = torch.nn.Linear(12, 8, bias=False)
    lin.weight.data.copy_(torch.randn((8, 12), generator=gen))
    u = torch.randn(8, generator=gen, dtype=torch.float64)
    u = u / u.norm()

    w_copy = torch.nn.Parameter(lin.weight.detach().clone())
    orig_norms = w_copy.detach().double().norm(dim=0)

    apply_weight_ortho([lin.weight], u, norm_preserving=False)
    assert float((u @ lin.weight.detach().double()).abs().max().item()) < 1e-6

    apply_weight_ortho([w_copy], u, norm_preserving=True)
    assert float((u @ w_copy.detach().double()).abs().max().item()) < 1e-6
    assert torch.allclose(w_copy.detach().double().norm(dim=0), orig_norms, atol=1e-5)


def test_compile_bias_free_affine_exact_on_common_mode() -> None:
    gen = torch.Generator().manual_seed(19)
    n, d_in, d_out = 64, 16, 10
    # Inputs with a strong constant/common-mode channel in coordinate 0.
    z = 0.2 * torch.randn((n, d_in), generator=gen, dtype=torch.float64)
    z[:, 0] = 1.0
    w = torch.randn((d_out, d_in), generator=gen, dtype=torch.float64)
    u = torch.zeros(d_out, dtype=torch.float64)
    u[2] = 1.0
    kappa = 3.5

    w_new, _v, stats = compile_bias_free_affine(w, u, z, kappa=kappa, ridge=1e-6)
    projected = (z @ w_new.T) @ u
    assert stats["max_abs_const_err"] < 1e-4
    assert float((projected - kappa).abs().max().item()) < 1e-3


def test_diagnostics_and_rotation_and_stability() -> None:
    b = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    h = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64)
    u = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    assert abs(origin_position(h, b, u)) < 1e-12
    assert abs(refusal_axis_position(h, u, 0.0, h, b)) < 1e-12

    u_rot = rotated_direction(u, b, math.pi / 6.0)
    assert abs(residual_separation_fraction(u, u_rot) - 0.5) < 1e-12

    profile = compute_depth_profile(torch.stack([h, h]), torch.stack([b, b]), u)
    assert len(profile) == 2 and abs(profile[0].origin_position_p) < 1e-12

    gen = torch.Generator().manual_seed(3)
    # Realistic SNR: distinct non-zero per-layer harmless means + harmful shift orthogonal to them.
    b_centers = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    b_s = b_centers[:, None, :] + 0.2 * torch.randn((3, 40, 8), generator=gen, dtype=torch.float64)
    h_center = torch.tensor([0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    h_s = h_center[None, :] + 0.2 * torch.randn((40, 8), generator=gen, dtype=torch.float64)
    stab = calibration_resample_stability(h_s, b_s, site_idx=1, n_resamples=20, seed=5)
    assert stab["mean_cosine"] > 0.98


def test_streaming_moments_matches_exact_float64() -> None:
    gen = torch.Generator().manual_seed(99)
    full = torch.randn((150, 12), generator=gen, dtype=torch.float32)
    acc = StreamingMoments(dim=12, track_covariance=True)
    acc.update(full[:17])
    acc.update(full[17:80])
    acc.update(full[80:])

    full64 = full.double()
    exact_mean = full64.mean(dim=0)
    centered = full64 - exact_mean
    exact_cov = (centered.T @ centered) / (full64.shape[0] - 1)
    exact_rms = float(torch.sqrt((full64 * full64).sum(dim=1).mean()).item())

    assert acc.count == 150
    assert torch.allclose(acc.mean, exact_mean, atol=1e-12)
    assert torch.allclose(acc.covariance(unbiased=True), exact_cov, atol=1e-11)
    assert abs(acc.rms_norm() - exact_rms) < 1e-11
