"""Per-project provenance for fresh production analyses.

The provenance record is deliberately separate from ``project.json`` and the
workflow manifest.  It records where a result came from without changing any
model, scoring, or project-stage behaviour.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.safe_persistence import (
    atomic_write_json,
    project_write_lock,
    read_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVENANCE_FILENAME = "analysis_provenance.json"
ADDITIONAL_FINAL_ARTIFACTS = {
    "emotion_analysis": (
        "working/analysis/emotion/"
        "emotion_analysis_goemotions_experimental.json"
    ),
    "technique_recommendations": (
        "working/analysis/recommendations/"
        "technique_recommendations_stage5b1_experimental.json"
    ),
    "coaching_presentation": (
        "working/analysis/recommendations/coaching/stage5c1/"
        "coaching_cards_stage5c1_presentation.json"
    ),
    "learner_guidance_v1": (
        "working/analysis/guidance/learner_v1/learner_guidance_v1.json"
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def provenance_path(project_directory: Path) -> Path:
    return project_directory / PROVENANCE_FILENAME


def _write(path: Path, document: dict[str, Any]) -> None:
    atomic_write_json(path, document)


def create_fresh_analysis_provenance(
    project_directory: Path,
    *,
    project_id: str,
    uploaded_filename: str,
    audio_sha256: str,
    created_at_utc: str,
    settings: dict[str, Any],
    duplicate_project_ids: list[str] | None = None,
) -> dict[str, Any]:
    document = {
        "schema_version": 1,
        "project_id": project_id,
        "creation_timestamp_utc": created_at_utc,
        "updated_at_utc": utc_now(),
        "uploaded_filename": Path(uploaded_filename).name,
        "audio_sha256": audio_sha256,
        "fresh_analysis": True,
        "previous_project_outputs_reused": False,
        "previous_lyrics_reused": False,
        "annotation_database_used": False,
        "previous_project_data_loaded": False,
        "duplicate_audio_notice": {
            "matching_previous_project_ids": duplicate_project_ids or [],
            "results_reused": False,
        },
        "models_and_checkpoints": {
            "note_transcription_backend": settings.get(
                "note_transcription_backend"
            ),
            "lyrics_backend": settings.get("lyrics_backend"),
            "technique_checkpoint": settings.get("technique_checkpoint"),
            "technique_checkpoint_path": settings.get(
                "technique_checkpoint_path"
            ),
        },
        "pipeline_stages": [],
        "final_artifacts": {},
        "lyrics": {
            "source": "machine_generated_pending_review",
            "machine_generated": False,
            "user_corrected": False,
            "confirmed_at_utc": None,
        },
    }
    with project_write_lock(project_directory):
        _write(provenance_path(project_directory), document)
    return document


def load_provenance(project_directory: Path) -> dict[str, Any]:
    path = provenance_path(project_directory)
    if not path.exists():
        return {}
    return read_json(path)


def record_stage(
    project_directory: Path,
    stage_id: str,
    status: str,
    *,
    model_or_configuration: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    with project_write_lock(project_directory):
        path = provenance_path(project_directory)
        document = load_provenance(project_directory)
        if not document:
            return
        stages = document.setdefault("pipeline_stages", [])
        record = next(
            (item for item in stages if item.get("stage_id") == stage_id),
            None,
        )
        now = utc_now()
        if record is None:
            record = {
                "stage_id": stage_id,
                "status": status,
                "started_at_utc": now if status == "running" else None,
                "completed_at_utc": None,
                "error": None,
                "model_or_configuration": None,
                "project_level_cache_reused": False,
            }
            stages.append(record)
        record["status"] = status
        if status == "running" and not record.get("started_at_utc"):
            record["started_at_utc"] = now
        if status in {"completed", "failed"}:
            record["completed_at_utc"] = now
        record["error"] = error
        if model_or_configuration:
            record["model_or_configuration"] = model_or_configuration
            document.setdefault("models_and_checkpoints", {}).update(
                {
                    f"{stage_id}_configuration": model_or_configuration,
                }
            )
        document["updated_at_utc"] = now
        _write(path, document)


def record_lyrics_source(
    project_directory: Path,
    *,
    source: str,
    machine_generated: bool,
    user_corrected: bool,
    confirmed_at_utc: str | None = None,
) -> None:
    with project_write_lock(project_directory):
        path = provenance_path(project_directory)
        document = load_provenance(project_directory)
        if not document:
            return
        document["lyrics"] = {
            "source": source,
            "machine_generated": machine_generated,
            "user_corrected": user_corrected,
            "confirmed_at_utc": confirmed_at_utc,
        }
        document["updated_at_utc"] = utc_now()
        _write(path, document)


def refresh_final_artifacts(project_directory: Path) -> None:
    """Record only artifacts produced inside this fresh project directory."""

    with project_write_lock(project_directory):
        path = provenance_path(project_directory)
        document = load_provenance(project_directory)
        metadata_path = project_directory / "project.json"
        if not document or not metadata_path.exists():
            return
        metadata = read_json(metadata_path)
        artifacts: dict[str, Any] = {}
        for artifact_id, stored_path in metadata.get("outputs", {}).items():
            if not stored_path:
                continue
            candidate = (PROJECT_ROOT / str(stored_path)).resolve()
            if candidate != project_directory and project_directory not in candidate.parents:
                continue
            artifacts[str(artifact_id)] = {
                "source_file": _relative(candidate),
                "exists": candidate.exists(),
                "sha256": (
                    sha256_file(candidate)
                    if candidate.is_file()
                    else None
                ),
            }
        for artifact_id, relative_path in ADDITIONAL_FINAL_ARTIFACTS.items():
            candidate = project_directory / relative_path
            if candidate.exists():
                artifacts[artifact_id] = {
                    "source_file": _relative(candidate),
                    "exists": True,
                    "sha256": sha256_file(candidate),
                }
        document["final_artifacts"] = artifacts
        document["updated_at_utc"] = utc_now()
        _write(path, document)
