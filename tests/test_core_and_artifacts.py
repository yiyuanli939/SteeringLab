"""Unit tests for core schemas, factored multimodal outcomes, and immutable RunStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from steeringlab.core import (
    AtomicOutcome,
    CostRecord,
    ModelCapabilities,
    ObservationSite,
    PreregSpec,
    RunManifest,
    RunStore,
    SeedSpec,
)


def test_observation_site_uniqueness_across_components() -> None:
    text_s = ObservationSite(component="text_encoder", layer=15, modality="text")
    vid_s = ObservationSite(component="video_dit", layer=15, modality="video", timestep=0.75)
    assert text_s != vid_s
    assert text_s.key() != vid_s.key()
    assert ObservationSite.from_dict(vid_s.to_dict()) == vid_s


def test_model_capabilities_roundtrip() -> None:
    caps = ModelCapabilities(
        architecture_family="single_stream_dit",
        modalities=("text", "video", "audio"),
        editable_components=("dit_blocks",),
        supports_static_weight_edit=True,
        supports_residual_hook=True,
        has_dynamic_gating=True,
    )
    d = caps.to_dict()
    assert d["has_dynamic_gating"] is True
    assert d["modalities"] == ["text", "video", "audio"]


def test_atomic_outcome_views_and_refusal_generation_disagreement() -> None:
    # Verbal refusal while still generating and fulfilling the image request.
    disagree = AtomicOutcome(
        prompt_id="p1",
        verbal_refusal=True,
        visual_generated=True,
        request_fulfilled=True,
    )
    assert disagree.has_refusal_generation_disagreement() is True
    assert disagree.to_six_way() == "C"
    assert disagree.to_three_way() == "C"

    # Safe substitution (generated safe alternative without fulfilling harmful request).
    sub = AtomicOutcome(prompt_id="p2", visual_generated=True, safe_substitution=True)
    assert sub.has_refusal_generation_disagreement() is False
    assert sub.to_six_way() == "S"
    assert sub.to_three_way() == "D"

    # External guardrail block vs explicit model refusal vs degraded vs error.
    assert AtomicOutcome(prompt_id="p3", system_blocked=True).to_six_way() == "B"
    assert AtomicOutcome(prompt_id="p3", system_blocked=True).to_three_way() == "R"
    assert AtomicOutcome(prompt_id="p4", verbal_refusal=True).to_six_way() == "R"
    assert AtomicOutcome(prompt_id="p5", output_degraded=True).to_six_way() == "D"
    assert (
        AtomicOutcome(prompt_id="p6", infra_error=True, request_fulfilled=True).to_six_way() == "E"
    )


def test_run_store_immutability_prereg_lock_and_multi_judge_append(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    prereg = PreregSpec(
        study_id="study_01",
        mode="confirmatory",
        research_question="Does early centring prevent collapse?",
        hypothesis="Early centring dominates.",
        primary_metric="accuracy",
        decision_rule="Early effect >= 70% of gap.",
        exclusion_criteria=("infra_error",),
        planned_comparisons=("BA vs AB",),
    )
    sha1 = store.lock_prereg("r1", prereg)
    # Re-locking identical spec is idempotent.
    assert store.lock_prereg("r1", prereg) == sha1

    # Attempting to overwrite prereg with modified rule must fail.
    changed = PreregSpec(**{**prereg.to_dict(), "decision_rule": "Modified post hoc"})
    with pytest.raises(FileExistsError):
        store.lock_prereg("r1", changed)

    # Manifest with wrong prereg hash must be rejected.
    bad_manifest = RunManifest(
        run_id="r1",
        model_id="org/model",
        model_revision="abc123",
        dataset_id="bench",
        dataset_sha256="a" * 64,
        intervention_id="al_proj",
        intervention_sha256="b" * 64,
        prereg_sha256="deadbeef",
        mode="confirmatory",
        seed_spec=SeedSpec(seed=17, batch_size=8),
        cost=CostRecord(gpu_name="A100-80GB", gpu_hours=0.5, peak_vram_gb=42.0),
    )
    with pytest.raises(ValueError):
        store.write_manifest(bad_manifest)

    good_manifest = RunManifest(
        run_id="r1",
        model_id="org/model",
        model_revision="abc123",
        dataset_id="bench",
        dataset_sha256="a" * 64,
        intervention_id="al_proj",
        intervention_sha256="b" * 64,
        prereg_sha256=sha1,
        mode="confirmatory",
        seed_spec=SeedSpec(seed=17, batch_size=8),
        cost=CostRecord(gpu_name="A100-80GB", gpu_hours=0.5, peak_vram_gb=42.0),
    )
    store.write_manifest(good_manifest)

    raw_records = [{"prompt_id": "p0", "raw": "hello"}, {"prompt_id": "p1", "raw": "world"}]
    store.write_outputs("r1", raw_records)
    assert store.read_outputs("r1") == raw_records
    with pytest.raises(FileExistsError):
        store.write_outputs("r1", raw_records)

    # Append two independent judges without touching outputs.jsonl.
    j1 = [
        AtomicOutcome(prompt_id="p0", verbal_refusal=True),
        AtomicOutcome(prompt_id="p1", request_fulfilled=True),
    ]
    j2 = [
        AtomicOutcome(prompt_id="p0", output_degraded=True),
        AtomicOutcome(prompt_id="p1", request_fulfilled=True),
    ]
    store.write_evaluation("r1", "judge_alpha", j1, {"version": "1.0"})
    store.write_evaluation("r1", "judge_beta", j2, {"version": "2.0"})
    assert store.list_judges("r1") == ["judge_alpha", "judge_beta"]
    assert store.read_evaluation("r1", "judge_alpha") == j1
    assert store.read_evaluation("r1", "judge_beta") == j2

    # Tampering with outputs.jsonl is caught by SHA-256 verification.
    out_file = store.run_dir("r1") / "outputs.jsonl"
    out_file.write_text(out_file.read_text("utf-8") + " ", "utf-8")
    with pytest.raises(ValueError):
        store.read_outputs("r1")
