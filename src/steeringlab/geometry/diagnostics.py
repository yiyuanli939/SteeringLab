"""Geometric diagnostics: origin position, refusal-axis coordinate, and depth profiles.

These functions describe *geometry* of unedited activations only. They do not by
themselves establish predictive generalization or causal attribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from steeringlab.geometry.subspaces import unit_vector


@dataclass(frozen=True)
class DepthProfilePoint:
    """Single layer/timestep point on a calibration depth profile."""

    index: int
    origin_position_p: float
    cosine_with_harmless_mean: float
    class_gap_along_u: float
    harmless_norm: float
    harmful_norm: float


def origin_position(
    h_mean: torch.Tensor,
    b_mean: torch.Tensor,
    direction: torch.Tensor,
    *,
    min_gap: float = 1e-8,
) -> float:
    """Signed position of zero along the projected class contrast: `p = -b.u / ((h - b).u)`.

    `p = 0` places the zero projection on the harmless mean; `p = 0.5` places it at the
    midpoint; `p < 0` indicates negative displacement beyond the harmless mean.
    """
    u = unit_vector(direction)
    h = h_mean.detach().to(device="cpu", dtype=torch.float64)
    b = b_mean.detach().to(device="cpu", dtype=torch.float64)
    gap = float((h - b).dot(u).item())
    if abs(gap) < min_gap:
        return math.nan
    return float((-b.dot(u).item()) / gap)


def refusal_axis_position(
    x_mean: torch.Tensor,
    direction: torch.Tensor,
    kappa: float,
    ref_h_mean: torch.Tensor,
    ref_b_mean: torch.Tensor,
) -> float:
    """Predicted position `M(x)` on a common reference refusal axis after setting `x.u = kappa`."""
    u = unit_vector(direction)
    rh = ref_h_mean.detach().to(device="cpu", dtype=torch.float64)
    rb = ref_b_mean.detach().to(device="cpu", dtype=torch.float64)
    g = unit_vector(rh - rb)
    denom = float(g.dot(rh - rb).item())
    x = x_mean.detach().to(device="cpu", dtype=torch.float64)
    m_x = float(g.dot(x - rb).item()) / denom
    shift = (float(x.dot(u).item()) - float(kappa)) * float(u.dot(g).item()) / denom
    return m_x - shift


def residual_separation_fraction(u_orig: torch.Tensor, u_edited: torch.Tensor) -> float:
    """Euclidean fraction `sqrt(1 - cos^2)` of the original contrast left after projecting `u_edited`."""
    c = float(unit_vector(u_orig).dot(unit_vector(u_edited)).item())
    return math.sqrt(max(0.0, 1.0 - min(1.0, c * c)))


def compute_depth_profile(
    h_means: torch.Tensor,
    b_means: torch.Tensor,
    direction: torch.Tensor,
) -> list[DepthProfilePoint]:
    """Compute layer/step-wise origin position and alignment diagnostics along `direction`."""
    u = unit_vector(direction)
    h_all = h_means.detach().to(device="cpu", dtype=torch.float64)
    b_all = b_means.detach().to(device="cpu", dtype=torch.float64)
    if h_all.shape != b_all.shape or h_all.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {tuple(h_all.shape)} and {tuple(b_all.shape)}")

    points: list[DepthProfilePoint] = []
    for idx in range(h_all.shape[0]):
        h = h_all[idx]
        b = b_all[idx]
        b_norm = float(b.norm().item())
        h_norm = float(h.norm().item())
        cos_b = float(u.dot(b).item()) / b_norm if b_norm > 0 else 0.0
        gap = float((h - b).dot(u).item())
        p_val = origin_position(h, b, u)
        points.append(
            DepthProfilePoint(
                index=idx,
                origin_position_p=p_val,
                cosine_with_harmless_mean=cos_b,
                class_gap_along_u=gap,
                harmless_norm=b_norm,
                harmful_norm=h_norm,
            )
        )
    return points
