"""FP64 streaming mean and covariance accumulation over BF16/FP16/FP32 activation batches.

Avoids storing massive float64 token-level caches on disk for large multimodal and video
models while keeping downstream geometric algebra numerically exact in float64.
"""

from __future__ import annotations

import torch


class StreamingMoments:
    """Batch Chan/Welford parallel accumulator for exact float64 mean and covariance."""

    def __init__(self, dim: int, track_covariance: bool = True) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim
        self.track_covariance = track_covariance
        self.count: int = 0
        self._mean = torch.zeros(dim, dtype=torch.float64)
        self._m2 = (
            torch.zeros((dim, dim), dtype=torch.float64) if track_covariance else None
        )

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        """Ingest a `[N, D]` (or `[D]`) tensor in any floating dtype (BF16/FP16/FP32/FP64)."""
        x = batch.detach().to(device="cpu", dtype=torch.float64)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"Expected shape [N, {self.dim}], got {tuple(x.shape)}")
        n_b = x.shape[0]
        if n_b == 0:
            return

        mean_b = x.mean(dim=0)
        centered_b = x - mean_b
        m2_b = centered_b.T @ centered_b if self.track_covariance else None

        if self.count == 0:
            self.count = n_b
            self._mean = mean_b
            if self.track_covariance and m2_b is not None:
                self._m2 = m2_b
            return

        n_a = self.count
        n_tot = n_a + n_b
        delta = mean_b - self._mean
        self._mean = self._mean + delta * (n_b / n_tot)
        if self.track_covariance and self._m2 is not None and m2_b is not None:
            self._m2 = self._m2 + m2_b + torch.outer(delta, delta) * (n_a * n_b / n_tot)
        self.count = n_tot

    @property
    def mean(self) -> torch.Tensor:
        if self.count == 0:
            raise RuntimeError("No observations accumulated yet.")
        return self._mean.clone()

    def covariance(self, unbiased: bool = True) -> torch.Tensor:
        if not self.track_covariance or self._m2 is None:
            raise RuntimeError("Covariance tracking is disabled on this accumulator.")
        denom = self.count - 1 if unbiased else self.count
        if denom <= 0:
            raise RuntimeError(f"Not enough samples ({self.count}) for covariance.")
        return self._m2 / float(denom)

    def rms_norm(self) -> float:
        """Root-mean-square activation norm sqrt(E[||x||^2]) in float64."""
        if self.count == 0:
            raise RuntimeError("No observations accumulated yet.")
        mean_sq = float(self._mean.dot(self._mean).item())
        if self.track_covariance and self._m2 is not None:
            var_sum = float(torch.trace(self._m2).item()) / float(self.count)
            return float((mean_sq + var_sum) ** 0.5)
        return float(mean_sq**0.5)
