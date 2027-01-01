# SteeringLab

**SteeringLab** is an open-source Python research framework for **mechanistic representation steering, cross-depth/cross-timestep calibration geometry, and safety/capability auditing** across LLMs, unified multimodal models, and image/video Diffusion Transformers (DiTs).

> **Research Focus & Responsible Scope:** SteeringLab is designed to measure *what actually happens* when internal representations are edited—separating true behavioral change from collateral capability degradation, benign over-refusal, visual/motion collapse, and cross-modal inconsistency. This repository contains only open analysis/intervention primitives, benign diagnostics, and verification tests; no unsafe edited checkpoints or harmful datasets are distributed here.

---

## Why SteeringLab?

Representation-level interventions (refusal ablation, concept erasure, affine concept editing, activation steering) often fail or mislead for subtle geometric and evaluation reasons:

1. **Refusal drops can hide degradation:** Lowering refusal counts across depth can convert refusals into incoherent non-answers, repetition, or visual/motion collapse rather than clean compliance or safe substitution.
2. **Calibration geometry varies across depth, timesteps, and modalities:** Aligning a direction at a single extraction layer can overshoot in earlier layers or earlier denoising steps, and naive unpivoted QR orthogonalization silently collapses directions to zero on rank-deficient or highly correlated multimodal calibration matrices.
3. **Geometry ≠ Prediction ≠ Causality:** Static activation diagnostics reveal potential displacement, but cannot by themselves establish generalization or causal attribution without controlled interventions and held-out checks.
4. **Coarse single-label evaluation breaks on multimodal models:** Unified multimodal models can refuse verbally while still generating unsafe images, or fail via system blocks, safe substitution, or degradation. Atomic observations should stay decoupled from downstream taxonomy views and judge versions.

---

## Architecture (`v0.1.0`)

```text
SteeringLab/
├── src/steeringlab/
│   ├── core/
│   │   ├── schema.py          # ObservationSite, ModelCapabilities, SeedSpec, CostRecord, PreregSpec, AtomicOutcome
│   │   └── artifacts.py       # Immutable RunStore: prereg SHA-256 lock, outputs.jsonl, append-only evals/<judge_id>.jsonl
│   ├── representations/
│   │   └── streaming.py       # FP64 online Welford mean & covariance accumulator over native BF16/FP16/FP32 batches
│   ├── geometry/
│   │   ├── subspaces.py       # Rank-revealing SVD orthogonalization (DIM, Site-Proj, AL-Proj, SVD-Proj, Whitened Min-KL, Norm-Preserving)
│   │   ├── diagnostics.py     # Origin position p_l, refusal-axis position M(x), cosine & residual fraction sqrt(1-c^2)
│   │   └── validation.py      # Numerical rank, singular spectrum, residual norm, duplicate-row invariance, bootstrap stability
│   ├── models/
│   │   └── base.py            # ModelAdapter ABC + explicit capability declarations
│   ├── interventions/
│   │   └── hooks.py           # DirectionalHookManager (Zero / Centred / 2x2 Early-Late) + runtime coordinate audit
│   └── statistics/
│       └── paired.py          # 3x3 transitions, exact McNemar, site-only error floors, early-dominance bounds, multi-seed cluster bootstrap
├── examples/
│   └── quickstart_synthetic.py
└── tests/
```

### Key Design Guarantees

- **Rank-Revealing SVD (No Silent QR Degeneracy):** Every subspace projection uses SVD with explicit numerical-rank thresholding (`tol = max(m, n) * eps * s_0`), raises `DegenerateProjectionError` if the projected residual collapses, and is unit-tested for exact duplicate-row invariance (`[b]` vs. `[b, b]`).
- **Tiered Numerical Precision:** Inference runs in model-native precision (BF16/FP16); optional activation caches default to FP32/BF16; mean/covariance accumulation and subspace geometry run in `float64`; runtime hooks verify realized coordinates in native precision.
- **Factored Multimodal Outcomes:** Store atomic fields (`verbal_refusal`, `system_blocked`, `visual_generated`, `safe_substitution`, `request_fulfilled`, `output_degraded`, `infra_error`) and derive `R/B/S/D/C/E`, legacy `R/D/C`, or refusal–generation disagreement deterministically without re-running models.
- **Immutable Lineage & Multi-Judge Re-scoring:** Raw generations (`outputs.jsonl`) are write-once; independent judges or human blind audits append separate `evals/<judge_id>.jsonl` files linked by SHA-256 to locked `prereg.json` and `run_manifest.json`.
- **Multi-Seed Safe Statistics:** Paired bootstrap resamples whole `prompt_id` clusters so repeated diffusion seeds are never treated as independent samples.

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest
python examples/quickstart_synthetic.py
```

Minimal Python API example:

```python
import torch
from steeringlab.geometry import build_direction, validate_subspace_direction

h_site = torch.tensor([0.0, 2.0, 0.0], dtype=torch.float64)
# Rank-deficient calibration matrix (duplicate rows—breaks naive reduced QR)
b_dup = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)

direction = build_direction(h_site=h_site, b_matrix=b_dup, site_idx=0, method="al_proj")
report = validate_subspace_direction(direction, h_site=h_site, b_matrix=b_dup, site_idx=0)
assert report.numerical_rank == 1
assert report.duplicate_invariance_error < 1e-12
assert report.max_orthogonality_error < 1e-12
```

---

## Roadmap

- **`v0.1` (Current):** Core schema & immutable `RunStore`, FP64 streaming moments, rank-revealing SVD subspace builders & numerical validation suite, runtime-audited directional hooks, paired/cluster-bootstrap statistics, and CI tests.
- **`v0.5` (Planned):** Unified multimodal & LLM-encoder image DiT adapters (`BAGEL-7B-MoT`, `Qwen-Image-2.1`, `Z-Image-Turbo`), factored VLM/OCR evaluation pipelines, and open benign visual diagnostic suites.
- **`v1.0` (Planned):** Video + audio DiT `(layer × timestep × modality)` adapters (`LTX-2.5`, `Wan2.2`), cross-modal causal attribution notebooks, and one-command paper figure/table regeneration.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
