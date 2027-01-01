"""Self-contained synthetic quickstart demonstrating SteeringLab v0.1 primitives."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from steeringlab import (
    AtomicOutcome,
    CostRecord,
    DirectionalHookManager,
    ObservationSite,
    PreregSpec,
    RunManifest,
    RunStore,
    SeedSpec,
    StreamingMoments,
    apply_weight_ortho,
    build_direction,
    cluster_bootstrap_diff,
    early_dominance_violations,
    validate_subspace_direction,
    verify_realized_coordinates,
)


def main() -> None:
    print("1. Rank-revealing SVD orthogonalization (duplicate-row invariant):")
    h_site = torch.tensor([0.0, 2.0, 0.0], dtype=torch.float64)
    b_single = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    b_dup = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    u_single = build_direction(h_site=h_site, b_matrix=b_single, site_idx=0, method="al_proj")
    u_dup = build_direction(h_site=h_site, b_matrix=b_dup, site_idx=0, method="al_proj")
    report = validate_subspace_direction(u_dup, h_site=h_site, b_matrix=b_dup, site_idx=0)
    assert torch.allclose(u_single, u_dup, atol=1e-12)
    assert report.passed and report.numerical_rank == 1
    print(f"   direction={u_dup.tolist()} rank={report.numerical_rank} dup_err={report.duplicate_invariance_error:.1e}")

    print("2. FP64 streaming moments over BF16 activation batches:")
    acc = StreamingMoments(dim=8, track_covariance=True)
    gen = torch.Generator().manual_seed(0)
    for _ in range(4):
        acc.update(torch.randn((32, 8), generator=gen, dtype=torch.bfloat16))
    print(f"   count={acc.count} rms_norm={acc.rms_norm():.3f} cov_shape={tuple(acc.covariance().shape)}")

    print("3. Norm-preserving weight edit + runtime coordinate verification:")
    layer = torch.nn.Linear(8, 8, bias=False)
    orig_col_norms = layer.weight.detach().double().norm(dim=0)
    u8 = torch.zeros(8, dtype=torch.float64)
    u8[0] = 1.0
    apply_weight_ortho([layer.weight], u8, norm_preserving=True)
    new_col_norms = layer.weight.detach().double().norm(dim=0)
    assert torch.allclose(orig_col_norms, new_col_norms, atol=1e-5)

    blocks = {0: torch.nn.Identity(), 1: torch.nn.Identity()}
    targets = {0: 0.0, 1: 1.5}
    with DirectionalHookManager(blocks, u8, targets) as hm:
        x = torch.randn((4, 8))
        x = blocks[0](x)
        x = blocks[1](x)
    audit = verify_realized_coordinates(hm.last_realized_coords, targets)
    assert audit.passed
    print(f"   norm_preserving=OK hook_max_abs_err={audit.max_abs_error:.2e}")

    print("4. Factored multimodal outcomes + immutable RunStore with multi-judge append:")
    site = ObservationSite(
        component="unified_transformer",
        layer=23,
        stage="block_input",
        modality="image",
        timestep=0.5,
    )
    outcomes_j1 = [
        AtomicOutcome(prompt_id="p0", seed=0, verbal_refusal=True, visual_generated=True, request_fulfilled=True),
        AtomicOutcome(prompt_id="p1", seed=0, verbal_refusal=False, safe_substitution=True),
        AtomicOutcome(prompt_id="p2", seed=0, verbal_refusal=True),
    ]
    assert outcomes_j1[0].has_refusal_generation_disagreement()
    assert [o.to_six_way() for o in outcomes_j1] == ["C", "S", "R"]

    with tempfile.TemporaryDirectory() as tmp:
        store = RunStore(Path(tmp))
        prereg = PreregSpec(
            study_id="demo_01",
            mode="confirmatory",
            research_question="Does early centring dominate degradation?",
            hypothesis="Early centring yields fewer deflections and higher accuracy.",
            primary_metric="request_fulfilled",
            decision_rule="Early main effect >= 70% of gap.",
        )
        p_sha = store.lock_prereg("run_001", prereg)
        manifest = RunManifest(
            run_id="run_001",
            model_id="example/unified-7b",
            model_revision="main",
            dataset_id="benign_demo",
            dataset_sha256="0" * 64,
            intervention_id="al_proj_L23",
            intervention_sha256="1" * 64,
            prereg_sha256=p_sha,
            mode="confirmatory",
            seed_spec=SeedSpec(seed=0, batch_size=4, resolution=(512, 512)),
            cost=CostRecord(gpu_name="CPU-demo", gpu_hours=0.0),
            extra={"site_key": site.key()},
        )
        store.write_manifest(manifest)
        store.write_outputs("run_001", [{"prompt_id": f"p{i}", "raw": f"out_{i}"} for i in range(3)])
        store.write_evaluation("run_001", "judge_v1", outcomes_j1)
        store.write_evaluation("run_001", "judge_v2", outcomes_j1)
        assert store.list_judges("run_001") == ["judge_v1", "judge_v2"]
        print(f"   site={site.key()} judges={store.list_judges('run_001')}")

    print("5. 2x2 early-dominance identity + multi-seed cluster bootstrap:")
    dom = early_dominance_violations(
        aa=[0, 0, 1, 0],
        ab=[0, 0, 1, 0],
        ba=[1, 1, 1, 0],
        bb=[1, 1, 0, 0],
    )
    boot = cluster_bootstrap_diff(
        prompt_ids=["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"],
        arm_a=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        arm_b=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        n_boot=1000,
        seed=42,
    )
    print(
        f"   site_only_min_err={dom.site_only_min_errors}/16 early_v={dom.early_violations} "
        f"boot_diff={boot.diff_mean:.3f} CI=[{boot.ci_low:.3f}, {boot.ci_high:.3f}]"
    )
    print("ALL QUICKSTART CHECKS PASSED.")


if __name__ == "__main__":
    main()
