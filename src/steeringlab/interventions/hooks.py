"""Directional activation hooks with mandatory realized-coordinate verification.

Supports zero, centred, affine, rotated, and 2x2 early-vs.-late depth interventions
while checking that realized activations in native model precision actually match their
intended coordinates (catching post-norm / dynamic-gating / AdaLN mismatches early).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import torch

from steeringlab.geometry.subspaces import unit_vector


@dataclass(frozen=True)
class CoordinateAuditResult:
    """Measured discrepancy between target and realized coordinates under active hooks."""

    per_site_abs_error: dict[int, float]
    per_site_rel_error: dict[int, float]
    max_abs_error: float
    max_rel_error: float
    passed: bool


class DirectionalHookManager:
    """Context manager setting `x -> x + (kappa_l - x.u) * u` on selected modules."""

    def __init__(
        self,
        modules: Mapping[int, torch.nn.Module],
        direction: torch.Tensor,
        targets: Mapping[int, float],
        *,
        hook_kind: str = "pre",
    ) -> None:
        if hook_kind not in ("pre", "post"):
            raise ValueError(f"hook_kind must be 'pre' or 'post', got {hook_kind!r}")
        self.modules = dict(modules)
        self.direction = unit_vector(direction)
        self.targets = {int(k): float(v) for k, v in targets.items()}
        self.hook_kind = hook_kind
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.last_realized_coords: dict[int, torch.Tensor] = {}

    def _transform(self, x: torch.Tensor, kappa: float) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.direction.to(device=x.device, dtype=x.dtype)
        coord = torch.matmul(x, u)
        x_new = x + (kappa - coord).unsqueeze(-1) * u
        realized = torch.matmul(x_new, u)
        return x_new, realized.detach().to(device="cpu", dtype=torch.float64)

    def _make_pre_hook(self, site_idx: int, kappa: float) -> Callable[..., object]:
        def hook(_mod: torch.nn.Module, inputs: tuple[object, ...]) -> tuple[object, ...]:
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return inputs
            x_new, realized = self._transform(x, kappa)
            self.last_realized_coords[site_idx] = realized
            return (x_new, *inputs[1:])

        return hook

    def _make_post_hook(self, site_idx: int, kappa: float) -> Callable[..., object]:
        def hook(
            _mod: torch.nn.Module, _inputs: tuple[object, ...], output: object
        ) -> object:
            if isinstance(output, torch.Tensor):
                x_new, realized = self._transform(output, kappa)
                self.last_realized_coords[site_idx] = realized
                return x_new
            if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
                x_new, realized = self._transform(output[0], kappa)
                self.last_realized_coords[site_idx] = realized
                return (x_new, *output[1:])
            return output

        return hook

    def __enter__(self) -> DirectionalHookManager:
        self.last_realized_coords.clear()
        for site_idx, kappa in self.targets.items():
            if site_idx not in self.modules:
                raise KeyError(f"site_idx={site_idx} not found in modules.")
            mod = self.modules[site_idx]
            if self.hook_kind == "pre":
                handle = mod.register_forward_pre_hook(self._make_pre_hook(site_idx, kappa))
            else:
                handle = mod.register_forward_hook(self._make_post_hook(site_idx, kappa))
            self._handles.append(handle)
        return self

    def __exit__(self, *exc: object) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def verify_realized_coordinates(
    realized_coords: Mapping[int, torch.Tensor],
    targets: Mapping[int, float],
    *,
    reference_norms: Mapping[int, float] | None = None,
    max_rel_tol: float = 0.02,
    max_abs_tol: float | None = None,
) -> CoordinateAuditResult:
    """Verify realized projections match target coordinates within tolerance."""
    abs_errs: dict[int, float] = {}
    rel_errs: dict[int, float] = {}
    for idx, target in targets.items():
        if idx not in realized_coords:
            raise KeyError(f"Missing realized coordinates for site {idx}.")
        vals = realized_coords[idx].detach().to(device="cpu", dtype=torch.float64)
        abs_e = float((vals - float(target)).abs().max().item())
        denom = float(reference_norms[idx]) if (reference_norms and idx in reference_norms) else 1.0
        rel_e = abs_e / max(denom, 1e-12)
        abs_errs[idx] = abs_e
        rel_errs[idx] = rel_e

    max_abs = max(abs_errs.values(), default=0.0)
    max_rel = max(rel_errs.values(), default=0.0)
    passed = max_rel <= max_rel_tol and (max_abs_tol is None or max_abs <= max_abs_tol)
    return CoordinateAuditResult(
        per_site_abs_error=abs_errs,
        per_site_rel_error=rel_errs,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        passed=passed,
    )
