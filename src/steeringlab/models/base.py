"""Abstract adapter protocol decoupling model internals from geometry and auditing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import torch

from steeringlab.core.schema import ModelCapabilities, ObservationSite


class ModelAdapter(ABC):
    """Unified interface for language, unified multimodal, and image/video DiT models.

    Every concrete adapter declares its `capabilities` explicitly rather than assuming
    that static weight edits behave identically across pre-norm LLMs, post-norm MoEs,
    or dynamically gated (AdaLN) single-stream video/audio transformers.
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Canonical model identifier (e.g., Hugging Face repo ID)."""

    @property
    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """Explicit declaration of supported hooks, weight edits, and dynamic gating."""

    @abstractmethod
    def resolve_hook_module(self, site: ObservationSite) -> torch.nn.Module:
        """Map a structured `ObservationSite` to the exact PyTorch module to hook."""

    @abstractmethod
    def writer_parameters(self, component: str) -> list[torch.nn.Parameter]:
        """Return all residual-stream writer matrices for `component`."""

    @abstractmethod
    def collect_activations(
        self,
        inputs: Sequence[dict[str, object]],
        sites: Sequence[ObservationSite],
        cache_dtype: torch.dtype = torch.float32,
    ) -> dict[ObservationSite, torch.Tensor]:
        """Extract pooled activations at each requested `ObservationSite`."""
