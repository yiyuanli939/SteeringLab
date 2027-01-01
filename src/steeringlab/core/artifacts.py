"""Immutable file-backed RunStore with SHA-256 preregistration locks and append-only evals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from steeringlab.core.schema import AtomicOutcome, PreregSpec, RunManifest


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RunStore:
    """Content-verifiable storage layout for experiments, raw outputs, and multi-judge evals.

    Layout under `root/runs/<run_id>/`:
      - `prereg.json`             : locked protocol specification (write-once)
      - `run_manifest.json`       : immutable provenance linking model/dataset/spec/prereg
      - `outputs.jsonl`           : write-once raw generations (never mutated by judges)
      - `outputs.sha256`          : digest of `outputs.jsonl`
      - `evals/<judge_id>.jsonl`  : independent judge or human evaluations (append-only by judge)
      - `evals/<judge_id>.meta.json` : judge metadata and `outputs_sha256` binding
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def lock_prereg(self, run_id: str, spec: PreregSpec) -> str:
        """Write `prereg.json` once and return its canonical SHA-256."""
        rdir = self.run_dir(run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        path = rdir / "prereg.json"
        payload = canonical_json_bytes(spec.to_dict())
        digest = sha256_bytes(payload)
        if path.exists():
            existing = sha256_bytes(canonical_json_bytes(json.loads(path.read_text("utf-8"))))
            if existing != digest:
                raise FileExistsError(
                    f"Preregistration for run '{run_id}' is already locked with a different hash."
                )
            return existing
        path.write_text(json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
        return digest

    def write_manifest(self, manifest: RunManifest) -> Path:
        rdir = self.run_dir(manifest.run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        path = rdir / "run_manifest.json"
        if path.exists():
            raise FileExistsError(f"Manifest already exists for run '{manifest.run_id}'.")
        prereg_path = rdir / "prereg.json"
        if prereg_path.exists():
            locked = sha256_bytes(
                canonical_json_bytes(json.loads(prereg_path.read_text("utf-8")))
            )
            if manifest.prereg_sha256 != locked:
                raise ValueError(
                    f"Manifest prereg_sha256 ({manifest.prereg_sha256}) does not match "
                    f"locked prereg.json ({locked})."
                )
        path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
        return path

    def write_outputs(self, run_id: str, records: Iterable[dict[str, Any]]) -> str:
        """Persist raw model outputs once (write-once) and record their SHA-256."""
        rdir = self.run_dir(run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        out_path = rdir / "outputs.jsonl"
        if out_path.exists():
            raise FileExistsError(
                f"Outputs for run '{run_id}' already exist and are immutable."
            )
        lines = [json.dumps(rec, sort_keys=True, ensure_ascii=False) for rec in records]
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), "utf-8")
        digest = sha256_file(out_path)
        (rdir / "outputs.sha256").write_text(digest + "\n", "utf-8")
        return digest

    def read_outputs(self, run_id: str) -> list[dict[str, Any]]:
        out_path = self.run_dir(run_id) / "outputs.jsonl"
        expected = (self.run_dir(run_id) / "outputs.sha256").read_text("utf-8").strip()
        actual = sha256_file(out_path)
        if actual != expected:
            raise ValueError(f"Output integrity check failed for '{run_id}': {actual} != {expected}")
        raw = out_path.read_text("utf-8")
        return [json.loads(line) for line in raw.split("\n") if line.strip()]

    def write_evaluation(
        self,
        run_id: str,
        judge_id: str,
        outcomes: Iterable[AtomicOutcome],
        judge_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Attach an independent judge evaluation to an existing run without touching outputs."""
        rdir = self.run_dir(run_id)
        out_path = rdir / "outputs.jsonl"
        if not out_path.exists():
            raise FileNotFoundError(f"Cannot evaluate run '{run_id}': outputs.jsonl missing.")
        out_sha = sha256_file(out_path)
        evals_dir = rdir / "evals"
        evals_dir.mkdir(parents=True, exist_ok=True)
        eval_path = evals_dir / f"{judge_id}.jsonl"
        if eval_path.exists():
            raise FileExistsError(
                f"Evaluation '{judge_id}' already exists for run '{run_id}'; "
                "use a distinct judge_id to preserve historical ratings."
            )
        rows = [json.dumps(o.to_dict(), sort_keys=True, ensure_ascii=False) for o in outcomes]
        eval_path.write_text("\n".join(rows) + ("\n" if rows else ""), "utf-8")
        meta = {
            "judge_id": judge_id,
            "run_id": run_id,
            "outputs_sha256": out_sha,
            "eval_sha256": sha256_file(eval_path),
            "n_records": len(rows),
            "meta": dict(judge_meta or {}),
        }
        (evals_dir / f"{judge_id}.meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", "utf-8"
        )
        return eval_path

    def list_judges(self, run_id: str) -> list[str]:
        evals_dir = self.run_dir(run_id) / "evals"
        if not evals_dir.exists():
            return []
        return sorted(p.stem for p in evals_dir.glob("*.jsonl"))

    def read_evaluation(self, run_id: str, judge_id: str) -> list[AtomicOutcome]:
        evals_dir = self.run_dir(run_id) / "evals"
        eval_path = evals_dir / f"{judge_id}.jsonl"
        meta = json.loads((evals_dir / f"{judge_id}.meta.json").read_text("utf-8"))
        actual = sha256_file(eval_path)
        if actual != meta["eval_sha256"]:
            raise ValueError(f"Evaluation integrity check failed for '{run_id}/{judge_id}'.")
        raw = eval_path.read_text("utf-8")
        return [AtomicOutcome.from_dict(json.loads(line)) for line in raw.split("\n") if line.strip()]
