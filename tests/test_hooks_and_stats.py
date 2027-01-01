"""Unit tests for directional hooks, coordinate auditing, and paired/cluster statistics."""

from __future__ import annotations

import torch

from steeringlab.interventions import DirectionalHookManager, verify_realized_coordinates
from steeringlab.statistics import (
    cluster_bootstrap_diff,
    early_dominance_violations,
    exact_mcnemar_pvalue,
    paired_transition_matrix,
    site_only_error_floor,
)


def test_directional_hook_manager_pre_and_post_with_coordinate_audit() -> None:
    torch.manual_seed(0)
    blocks = {0: torch.nn.Linear(6, 6, bias=False), 1: torch.nn.Linear(6, 6, bias=False)}
    u = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    targets = {0: 0.0, 1: -2.25}

    with DirectionalHookManager(blocks, u, targets, hook_kind="pre") as hm:
        x = torch.randn((5, 6))
        x = blocks[0](x)
        x = blocks[1](x)

    audit = verify_realized_coordinates(hm.last_realized_coords, targets, max_abs_tol=1e-5)
    assert audit.passed
    assert audit.max_abs_error < 1e-5

    with DirectionalHookManager(blocks, u, targets, hook_kind="post") as hm_post:
        x = torch.randn((5, 6))
        x = blocks[0](x)
        x = blocks[1](x)

    audit_post = verify_realized_coordinates(
        hm_post.last_realized_coords, targets, max_abs_tol=1e-5
    )
    assert audit_post.passed
    assert audit_post.max_abs_error < 1e-5


def test_paired_transition_matrix_and_exact_mcnemar() -> None:
    before = ["R", "R", "R", "D", "C", "C"]
    after = ["D", "D", "C", "C", "D", "C"]
    mat = paired_transition_matrix(before, after)
    assert mat["R"] == {"R": 0, "D": 2, "C": 1}
    assert mat["D"] == {"R": 0, "D": 0, "C": 1}
    assert mat["C"] == {"R": 0, "D": 1, "C": 1}

    # Exact McNemar for (10, 0) = 2 / 2^10 = 1/512.
    assert abs(exact_mcnemar_pvalue(10, 0) - (1.0 / 512.0)) < 1e-12
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(5, 5) == 1.0


def test_site_only_error_floor_and_early_dominance_identity() -> None:
    # Construct a 2x2 factorial with 10 prompts:
    # 6 pure 0011, 2 constant 1111, 1 constant 0000, 1 violation 1010 (v_i = min(1, 1) = 1).
    aa = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1]
    ab = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
    ba = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1]
    bb = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]

    min_err, rate = site_only_error_floor([aa, ab, ba, bb])
    assert min_err == 14  # 6*2 + 0 + 0 + 2
    assert abs(rate - 14.0 / 40.0) < 1e-12

    summary = early_dominance_violations(aa, ab, ba, bb)
    assert summary.site_only_min_errors == 14
    assert summary.early_violations == 1
    assert summary.pure_0011_count == 6
    assert summary.late_violations_best_dir == 6


def test_cluster_bootstrap_preserves_multiseed_prompt_clusters() -> None:
    # 20 prompts x 4 seeds each; arm_b is +0.5 higher on every prompt.
    pids = [f"p{i}" for i in range(20) for _ in range(4)]
    arm_a = [0.25] * len(pids)
    arm_b = [0.75] * len(pids)
    res = cluster_bootstrap_diff(pids, arm_a, arm_b, n_boot=1000, seed=0)
    assert res.n_prompts == 20
    assert res.n_observations == 80
    assert abs(res.diff_mean - 0.5) < 1e-12
    assert abs(res.ci_low - 0.5) < 1e-12
    assert abs(res.ci_high - 0.5) < 1e-12
