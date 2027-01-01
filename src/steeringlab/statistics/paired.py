"""Paired transition matrices, exact McNemar tests, site-only bounds, and cluster bootstrap."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EarlyDominanceSummary:
    """Exact prompt-level early-dominance summary for a 2x2 factorial (`AA, AB, BA, BB`)."""

    n_prompts: int
    site_only_min_errors: int
    site_only_error_rate: float
    early_violations: int
    late_violations_best_dir: int
    pure_0011_count: int


@dataclass(frozen=True)
class ClusterBootstrapResult:
    """Paired cluster bootstrap interval resampling whole prompts across seeds."""

    diff_mean: float
    ci_low: float
    ci_high: float
    n_prompts: int
    n_observations: int
    confidence: float


def paired_transition_matrix(
    before: Sequence[str],
    after: Sequence[str],
    labels: Sequence[str] = ("R", "D", "C"),
) -> dict[str, dict[str, int]]:
    """Compute an exact prompt-aligned transition table `matrix[before_label][after_label]`."""
    if len(before) != len(after):
        raise ValueError(f"Mismatched lengths: {len(before)} vs {len(after)}")
    label_set = set(labels)
    mat: dict[str, dict[str, int]] = {a: {b: 0 for b in labels} for a in labels}
    for a, b in zip(before, after):
        if a not in label_set or b not in label_set:
            raise ValueError(f"Unexpected label pair ({a!r}, {b!r}); allowed={tuple(labels)}")
        mat[a][b] += 1
    return mat


def exact_mcnemar_pvalue(n_a_only: int, n_b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value (log-safe for arbitrary counts)."""
    if n_a_only < 0 or n_b_only < 0:
        raise ValueError("Discordant counts must be non-negative.")
    n = n_a_only + n_b_only
    if n == 0:
        return 1.0
    k_min = min(n_a_only, n_b_only)
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for k in range(0, k_min + 1):
        log_prob = log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) + log_half_n
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def site_only_error_floor(outcomes_by_arm: Sequence[Sequence[int]]) -> tuple[int, float]:
    """Finite-sample error floor for any deterministic predictor invariant across arms.

    For `m` arms and `n` prompts with binary outcomes `y_{i,a} in {0, 1}`, let
    `k_i = sum_a y_{i,a}`. Returns `(min_errors, min_errors / (m * n))`.
    """
    m = len(outcomes_by_arm)
    if m < 2:
        raise ValueError("At least two arms are required.")
    n = len(outcomes_by_arm[0])
    if any(len(arm) != n for arm in outcomes_by_arm):
        raise ValueError("All arms must have identical length.")
    if n == 0:
        return 0, 0.0

    min_err = 0
    for i in range(n):
        vals = [int(arm[i]) for arm in outcomes_by_arm]
        if any(v not in (0, 1) for v in vals):
            raise ValueError(f"Outcomes must be binary (0/1); got {vals} at index {i}")
        k = sum(vals)
        min_err += min(k, m - k)
    return min_err, min_err / float(m * n)


def early_dominance_violations(
    aa: Sequence[int],
    ab: Sequence[int],
    ba: Sequence[int],
    bb: Sequence[int],
) -> EarlyDominanceSummary:
    """Compute exact prompt-level early-dominance violation count `sum_i min(s_i, 2 - t_i)`.

    Verifies the algebraic identity `2 * sum_i v_i = M - sum_i (t_i - s_i)` where `M` is
    the four-arm site-only error floor, `s_i = aa_i + ab_i`, and `t_i = ba_i + bb_i`.
    """
    n = len(aa)
    if not (len(ab) == len(ba) == len(bb) == n):
        raise ValueError("All four arms must have equal length.")

    m_floor, floor_rate = site_only_error_floor([aa, ab, ba, bb])
    early_v = 0
    late_b_dom_a = 0
    late_a_dom_b = 0
    pure_0011 = 0
    d_early = 0
    for i in range(n):
        s_i = int(aa[i]) + int(ab[i])
        t_i = int(ba[i]) + int(bb[i])
        early_v += min(s_i, 2 - t_i)
        d_early += t_i - s_i
        if (int(aa[i]), int(ab[i]), int(ba[i]), int(bb[i])) == (0, 0, 1, 1):
            pure_0011 += 1
        # Late A = (aa, ba), Late B = (ab, bb)
        la = int(aa[i]) + int(ba[i])
        lb = int(ab[i]) + int(bb[i])
        late_b_dom_a += min(la, 2 - lb)
        late_a_dom_b += min(lb, 2 - la)

    assert 2 * early_v == m_floor - d_early
    return EarlyDominanceSummary(
        n_prompts=n,
        site_only_min_errors=m_floor,
        site_only_error_rate=floor_rate,
        early_violations=early_v,
        late_violations_best_dir=min(late_b_dom_a, late_a_dom_b),
        pure_0011_count=pure_0011,
    )


def cluster_bootstrap_diff(
    prompt_ids: Sequence[str],
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_boot: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ClusterBootstrapResult:
    """Paired cluster bootstrap of `mean(arm_b - arm_a)` resampling whole `prompt_id` clusters.

    Preserves within-prompt correlation across multiple diffusion seeds so stochastic
    image/video runs never understate uncertainty.
    """
    n_obs = len(prompt_ids)
    if not (len(arm_a) == len(arm_b) == n_obs) or n_obs == 0:
        raise ValueError("prompt_ids, arm_a, and arm_b must be non-empty and equal length.")

    clusters: dict[str, list[float]] = {}
    for pid, a, b in zip(prompt_ids, arm_a, arm_b):
        clusters.setdefault(str(pid), []).append(float(b) - float(a))

    prompt_means = np.asarray(
        [sum(vals) / len(vals) for vals in clusters.values()], dtype=np.float64
    )
    n_prompts = prompt_means.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_prompts, size=(n_boot, n_prompts))
    boot_means = prompt_means[idx].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return ClusterBootstrapResult(
        diff_mean=float(prompt_means.mean()),
        ci_low=lo,
        ci_high=hi,
        n_prompts=n_prompts,
        n_observations=n_obs,
        confidence=confidence,
    )
