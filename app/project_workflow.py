"""Persisted Stage 6 workflow and lyric-review helpers.

This module deliberately keeps experimental workflow state outside
``project.json`` so existing production metadata remains compatible.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.safe_persistence import (
    atomic_write_json as safe_atomic_write_json,
    atomic_write_text as safe_atomic_write_text,
    project_write_lock,
    read_json as safe_read_json,
    read_text as safe_read_text,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"
WORKFLOW_FILENAME = "pipeline_status.json"
WORKFLOW_SCHEMA_VERSION = 1
MAX_LYRIC_CHARACTERS = 100_000
MAX_LYRIC_LINES = 2_000

PROJECT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,119}$")
WORKFLOW_STATES = {
    "created",
    "core_processing",
    "awaiting_lyrics_review",
    "lyrics_draft_saved",
    "post_review_processing",
    "guidance_ready",
    "failed",
}
LYRIC_REVIEW_STATUSES = {
    "review_required",
    "unknown",
    "draft_saved",
    "confirmed",
}

LEARNER_FAILURES = {
    "project_persistence": (
        "Saving project progress",
        "Vocalis could not save the project's analysis progress. "
        "Close any duplicate Vocalis windows and try again.",
    ),
    "project_created": ("Preparing analysis", "Vocalis could not prepare this analysis. Please try again."),
    "ingestion": ("Preparing analysis", "Vocalis could not prepare the uploaded audio. Please try again."),
    "vocal_separation": ("Separating vocals", "Vocalis could not separate the vocals. Please try again."),
    "music_analysis": ("Detecting notes", "Vocalis could not analyse the song's musical timing. Please try again."),
    "note_transcription": ("Detecting notes", "Vocalis could not detect the vocal notes. Please try again."),
    "automatic_lyrics": ("Transcribing lyrics", "Vocalis could not prepare the draft lyrics. Please try again."),
}

CORE_STAGE_IDS = (
    "project_created",
    "ingestion",
    "vocal_separation",
    "music_analysis",
    "note_transcription",
    "automatic_lyrics",
)
POST_REVIEW_STAGE_IDS = (
    "lyrics_alignment",
    "technique_analysis",
    "vocal_dynamics_v1",
    "score_generation",
    "emotion_context",
    "lyric_quality",
    "emotion_inference",
    "recommendations_stage5b1",
    "coaching_stage5c",
    "coaching_presentation_stage5c1",
    "learner_guidance_v1",
    "vocal_coaching_v1",
    "emotional_direction_v2",
)

EXPERIMENTAL_ARTIFACTS = {
    "vocal_dynamics_v1": (
        "working/analysis/dynamics/vocal_dynamics_v1.json"
    ),
    "emotion_context": (
        "working/analysis/emotion/contextual_english_phrase_inputs.json"
    ),
    "lyric_quality": "working/analysis/emotion/lyric_quality_gate.json",
    "emotion_inference": (
        "working/analysis/emotion/"
        "emotion_analysis_goemotions_experimental.json"
    ),
    "recommendations_stage5b1": (
        "working/analysis/recommendations/"
        "technique_recommendations_stage5b1_experimental.json"
    ),
    "coaching_stage5c": (
        "working/analysis/recommendations/coaching/"
        "coaching_cards_stage5c_experimental.json"
    ),
    "coaching_presentation_stage5c1": (
        "working/analysis/recommendations/coaching/stage5c1/"
        "coaching_cards_stage5c1_presentation.json"
    ),
    "coaching_presentation_report_stage5c1": (
        "working/analysis/recommendations/coaching/stage5c1/"
        "wording_quality_report_stage5c1.json"
    ),
    "learner_guidance_v1": (
        "working/analysis/guidance/learner_v1/learner_guidance_v1.json"
    ),
    "learner_guidance_report_v1": (
        "working/analysis/guidance/learner_v1/"
        "learner_guidance_quality_report.json"
    ),
    "vocal_coaching_v1": (
        "working/analysis/guidance/vocal_coaching_v1/"
        "vocal_coaching_v1.json"
    ),
    "vocal_coaching_report_v1": (
        "working/analysis/guidance/vocal_coaching_v1/"
        "vocal_coaching_quality_report.json"
    ),
    "emotional_direction_v2": (
        "working/analysis/guidance/emotional_direction_v2/"
        "emotional_direction_v2.json"
    ),
    "emotional_direction_report_v2": (
        "working/analysis/guidance/emotional_direction_v2/"
        "emotional_direction_quality_report.json"
    ),
}
SCORE_ARTIFACTS = {
    "score_musicxml": "output/scores/lead_vocal_annotated.musicxml",
    "score_midi": "output/scores/lead_vocal_annotated.mid",
    "score_metadata": "output/scores/score_metadata.json",
    "score_lyric_warnings": (
        "output/scores/lyric_attachment_warnings.json"
    ),
    "melisma_notation": (
        "working/analysis/notation/melisma_notation_v1.json"
    ),
}

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def learner_failure(stage_id: str | None) -> tuple[str, str]:
    return LEARNER_FAILURES.get(
        str(stage_id or ""),
        ("Processing analysis", "Vocalis could not complete this analysis. Please try again."),
    )


def validate_project_id(project_id: str) -> str:
    if not isinstance(project_id, str) or not PROJECT_ID_PATTERN.fullmatch(
        project_id
    ):
        raise ValueError("Invalid project ID.")
    return project_id


def project_directory(
    project_id: str, projects_root: Path = PROJECTS_ROOT
) -> Path:
    validated = validate_project_id(project_id)
    root = projects_root.resolve()
    directory = (root / validated).resolve()
    if directory.parent != root:
        raise ValueError("Invalid project path.")
    if not directory.is_dir():
        raise FileNotFoundError(f"Project not found: {validated}")
    return directory


def workflow_path(
    project_id: str, projects_root: Path = PROJECTS_ROOT
) -> Path:
    return (
        project_directory(project_id, projects_root)
        / "working"
        / WORKFLOW_FILENAME
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return safe_read_json(path)


def _artifact_project_directory(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(PROJECTS_ROOT.resolve())
    except ValueError:
        return resolved.parent
    return PROJECTS_ROOT.resolve() / relative.parts[0]


def atomic_write_text(path: Path, text: str) -> None:
    with project_write_lock(_artifact_project_directory(path)):
        safe_atomic_write_text(path, text)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    with project_write_lock(_artifact_project_directory(path)):
        safe_atomic_write_json(path, payload)


def _stage_records(stage_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    return {
        stage_id: {
            "status": "pending",
            "started_at_utc": None,
            "completed_at_utc": None,
            "error": None,
            "input_lyrics_sha256": None,
            "output_available": False,
            "model_or_configuration": None,
        }
        for stage_id in stage_ids
    }


def _existing_project_review_status(project_directory: Path) -> str:
    """Never infer human confirmation from a legacy corrected-lyrics file."""

    corrected = (
        project_directory / "working" / "lyrics" / "corrected_lyrics.txt"
    )
    if corrected.exists() and safe_read_text(corrected).strip():
        return "unknown"
    return "review_required"


def create_workflow_state(
    project_id: str,
    *,
    projects_root: Path = PROJECTS_ROOT,
    new_project: bool = False,
) -> dict[str, Any]:
    directory = project_directory(project_id, projects_root)
    metadata_file = directory / "project.json"
    metadata = read_json(metadata_file)
    review_status = (
        "review_required"
        if new_project
        else _existing_project_review_status(directory)
    )
    automatic = directory / "working" / "lyrics" / "automatic_lyrics.json"
    state = (
        "awaiting_lyrics_review"
        if automatic.exists()
        else "created"
    )
    now = utc_now()
    core_stages = _stage_records(CORE_STAGE_IDS)
    completed_stages: list[str] = []
    if not new_project:
        project_stage_map = {
            "ingestion": "ingestion",
            "vocal_separation": "vocal_separation",
            "music_analysis": "music_analysis",
            "note_transcription": "note_transcription",
            "automatic_lyrics": "automatic_lyrics",
        }
        core_stages["project_created"].update(
            {
                "status": "completed",
                "completed_at_utc": metadata.get("created_at_utc"),
                "output_available": True,
            }
        )
        completed_stages.append("project_created")
        for workflow_stage, metadata_stage in project_stage_map.items():
            metadata_record = metadata.get("stages", {}).get(
                metadata_stage, {}
            )
            if metadata_record.get("status") != "completed":
                continue
            core_stages[workflow_stage].update(
                {
                    "status": "completed",
                    "started_at_utc": metadata_record.get(
                        "started_at_utc"
                    ),
                    "completed_at_utc": metadata_record.get(
                        "completed_at_utc"
                    ),
                    "error": None,
                    "output_available": True,
                }
            )
            completed_stages.append(workflow_stage)
    return {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "project_id": project_id,
        "state": state,
        "current_stage": None,
        "completed_stages": completed_stages,
        "failed_stage": None,
        "error_message": None,
        "created_at_utc": now,
        "updated_at_utc": now,
        "configuration_snapshot": metadata.get("settings", {}),
        "lyric_review": {
            "status": review_status,
            "language": (
                metadata.get("settings", {}).get("lyrics_language") or "en"
            ),
            "draft_updated_at_utc": None,
            "draft_sha256": None,
            "confirmed_at_utc": None,
            "confirmed_lyrics_sha256": None,
            "confirmation_method": None,
        },
        "core_processing": {
            "status": "completed" if automatic.exists() else "not_started",
            "stages": core_stages,
        },
        "experimental_analysis": {
            "status": "not_started",
            "current_lyrics_sha256": None,
            "stale_since_utc": None,
            "stages": _stage_records(POST_REVIEW_STAGE_IDS),
            "model_and_configuration_versions": {},
        },
    }


def _upgrade_workflow_state(
    state: dict[str, Any], directory: Path
) -> bool:
    """Add safe derived metadata without changing lyric confirmation."""

    changed = False
    metadata_path = directory / "project.json"
    metadata = read_json(metadata_path)
    if "configuration_snapshot" not in state:
        state["configuration_snapshot"] = metadata.get("settings", {})
        changed = True
    state.setdefault("completed_stages", [])
    state.setdefault("core_processing", {}).setdefault(
        "stages", _stage_records(CORE_STAGE_IDS)
    )
    state.setdefault("experimental_analysis", {}).setdefault(
        "stages", _stage_records(POST_REVIEW_STAGE_IDS)
    )
    for stage_id, record in _stage_records(CORE_STAGE_IDS).items():
        if stage_id not in state["core_processing"]["stages"]:
            state["core_processing"]["stages"][stage_id] = record
            changed = True
    for stage_id, record in _stage_records(
        POST_REVIEW_STAGE_IDS
    ).items():
        if stage_id not in state["experimental_analysis"]["stages"]:
            state["experimental_analysis"]["stages"][stage_id] = record
            changed = True

    project_created = state["core_processing"]["stages"][
        "project_created"
    ]
    if project_created.get("status") == "pending":
        project_created.update(
            {
                "status": "completed",
                "completed_at_utc": metadata.get("created_at_utc"),
                "output_available": True,
            }
        )
        if "project_created" not in state["completed_stages"]:
            state["completed_stages"].append("project_created")
        changed = True

    stage_map = {
        "ingestion": "ingestion",
        "vocal_separation": "vocal_separation",
        "music_analysis": "music_analysis",
        "note_transcription": "note_transcription",
        "automatic_lyrics": "automatic_lyrics",
    }
    for workflow_stage, metadata_stage in stage_map.items():
        source = metadata.get("stages", {}).get(metadata_stage, {})
        target = state["core_processing"]["stages"][workflow_stage]
        if (
            source.get("status") == "completed"
            and target.get("status") == "pending"
        ):
            target.update(
                {
                    "status": "completed",
                    "started_at_utc": source.get("started_at_utc"),
                    "completed_at_utc": source.get("completed_at_utc"),
                    "error": None,
                    "output_available": True,
                }
            )
            if workflow_stage not in state["completed_stages"]:
                state["completed_stages"].append(workflow_stage)
            changed = True
    if (
        (directory / "working" / "lyrics" / "automatic_lyrics.json").exists()
        and state["core_processing"].get("status") == "not_started"
    ):
        state["core_processing"]["status"] = "completed"
        changed = True
    return changed


def load_workflow_state(
    project_id: str,
    *,
    projects_root: Path = PROJECTS_ROOT,
    create_if_missing: bool = True,
    new_project: bool = False,
) -> dict[str, Any]:
    path = workflow_path(project_id, projects_root)
    directory = path.parent.parent
    with project_write_lock(directory):
        if path.exists():
            state = read_json(path)
            if _upgrade_workflow_state(state, directory):
                atomic_write_json(path, state)
        elif create_if_missing:
            state = create_workflow_state(
                project_id,
                projects_root=projects_root,
                new_project=new_project,
            )
            atomic_write_json(path, state)
        else:
            raise FileNotFoundError(path)
    return state


def save_workflow_state(
    project_id: str,
    state: dict[str, Any],
    *,
    projects_root: Path = PROJECTS_ROOT,
) -> dict[str, Any]:
    if state.get("state") not in WORKFLOW_STATES:
        raise ValueError(f"Invalid workflow state: {state.get('state')}")
    review_status = state.get("lyric_review", {}).get("status")
    if review_status not in LYRIC_REVIEW_STATUSES:
        raise ValueError(f"Invalid lyric-review status: {review_status}")
    state["schema_version"] = WORKFLOW_SCHEMA_VERSION
    state["project_id"] = validate_project_id(project_id)
    state["updated_at_utc"] = utc_now()
    with project_write_lock(project_directory(project_id, projects_root)):
        atomic_write_json(workflow_path(project_id, projects_root), state)
    return state


def _update_workflow_unlocked(
    project_id: str,
    *,
    projects_root: Path = PROJECTS_ROOT,
    **values: Any,
) -> dict[str, Any]:
    state = load_workflow_state(project_id, projects_root=projects_root)
    state.update(values)
    return save_workflow_state(
        project_id, state, projects_root=projects_root
    )


def update_workflow(
    project_id: str,
    *,
    projects_root: Path = PROJECTS_ROOT,
    **values: Any,
) -> dict[str, Any]:
    with project_write_lock(project_directory(project_id, projects_root)):
        return _update_workflow_unlocked(
            project_id, projects_root=projects_root, **values
        )


def _mark_stage_unlocked(
    project_id: str,
    stage_id: str,
    status: str,
    *,
    group: str,
    projects_root: Path = PROJECTS_ROOT,
    error: str | None = None,
    input_lyrics_sha256: str | None = None,
    output_available: bool | None = None,
    model_or_configuration: Any = None,
) -> dict[str, Any]:
    if group not in {"core_processing", "experimental_analysis"}:
        raise ValueError(f"Unknown stage group: {group}")
    state = load_workflow_state(project_id, projects_root=projects_root)
    stages = state[group]["stages"]
    if stage_id not in stages:
        stages[stage_id] = _stage_records((stage_id,))[stage_id]
    record = stages[stage_id]
    now = utc_now()
    record["status"] = status
    if status == "running":
        record["started_at_utc"] = now
        record["completed_at_utc"] = None
        record["error"] = None
    elif status in {"completed", "failed", "stale"}:
        record["completed_at_utc"] = now
        record["error"] = error
    if input_lyrics_sha256 is not None:
        record["input_lyrics_sha256"] = input_lyrics_sha256
    if output_available is not None:
        record["output_available"] = output_available
    if model_or_configuration is not None:
        record["model_or_configuration"] = model_or_configuration

    completed = set(state.get("completed_stages", []))
    if status == "completed":
        completed.add(stage_id)
    else:
        completed.discard(stage_id)
    state["completed_stages"] = sorted(completed)
    state["current_stage"] = stage_id if status == "running" else None
    if status == "failed":
        state["state"] = "failed"
        state["failed_stage"] = stage_id
        state["error_message"] = error
        state[group]["status"] = "failed"
    return save_workflow_state(
        project_id, state, projects_root=projects_root
    )


def mark_stage(
    project_id: str,
    stage_id: str,
    status: str,
    *,
    group: str,
    projects_root: Path = PROJECTS_ROOT,
    error: str | None = None,
    input_lyrics_sha256: str | None = None,
    output_available: bool | None = None,
    model_or_configuration: Any = None,
) -> dict[str, Any]:
    with project_write_lock(project_directory(project_id, projects_root)):
        return _mark_stage_unlocked(
            project_id,
            stage_id,
            status,
            group=group,
            projects_root=projects_root,
            error=error,
            input_lyrics_sha256=input_lyrics_sha256,
            output_available=output_available,
            model_or_configuration=model_or_configuration,
        )


def normalize_lyric_lines(lines: Iterable[Any]) -> list[str]:
    normalized = []
    for raw_line in lines:
        if not isinstance(raw_line, str):
            raise ValueError("Every lyric line must be text.")
        line = raw_line.replace("\x00", "").strip()
        if line:
            normalized.append(line)
    if not normalized:
        raise ValueError("Lyrics cannot be empty.")
    if len(normalized) > MAX_LYRIC_LINES:
        raise ValueError("Lyrics contain too many lines.")
    if sum(len(line) for line in normalized) > MAX_LYRIC_CHARACTERS:
        raise ValueError("Lyrics are too large.")
    return normalized


def lyric_text(lines: Iterable[Any]) -> str:
    return "\n".join(normalize_lyric_lines(lines)) + "\n"


def _archive_experimental_artifacts(
    directory: Path,
    confirmation_time: str,
    *,
    include_score: bool = False,
) -> list[str]:
    archived: list[str] = []
    timestamp = re.sub(r"[^0-9]", "", confirmation_time)
    history_root = (
        directory
        / "working"
        / "analysis"
        / "history"
        / f"lyrics_{timestamp}"
    )
    artifact_paths = list(EXPERIMENTAL_ARTIFACTS.values())
    if include_score:
        artifact_paths.extend(SCORE_ARTIFACTS.values())
    for relative in artifact_paths:
        source = directory / relative
        if not source.exists():
            continue
        destination = history_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        archived.append(relative)
    return archived


def invalidate_downstream(
    state: dict[str, Any],
    *,
    changed_at_utc: str,
    include_score: bool = False,
) -> None:
    state["experimental_analysis"]["status"] = "stale"
    state["experimental_analysis"]["current_lyrics_sha256"] = None
    state["experimental_analysis"]["stale_since_utc"] = changed_at_utc
    for stage_id, record in state["experimental_analysis"]["stages"].items():
        if stage_id == "score_generation" and not include_score:
            continue
        record.update(
            {
                "status": "stale",
                "completed_at_utc": changed_at_utc,
                "error": None,
                "output_available": False,
            }
        )
        if stage_id in state.get("completed_stages", []):
            state["completed_stages"].remove(stage_id)


def save_lyric_draft(
    project_id: str,
    lines: Iterable[Any],
    *,
    language: str = "en",
    projects_root: Path = PROJECTS_ROOT,
) -> dict[str, Any]:
    directory = project_directory(project_id, projects_root)
    text = lyric_text(lines)
    draft_path = (
        directory / "working" / "lyrics" / "lyrics_review_draft.txt"
    )
    atomic_write_text(draft_path, text)
    now = utc_now()
    state = load_workflow_state(project_id, projects_root=projects_root)
    previous_confirmed = state["lyric_review"].get(
        "confirmed_lyrics_sha256"
    )
    draft_hash = sha256_text(text)
    corrected_path = (
        directory / "working" / "lyrics" / "corrected_lyrics.txt"
    )
    corrected_text = safe_read_text(corrected_path) if corrected_path.exists() else ""
    reference_hash = (
        previous_confirmed
        or (sha256_text(corrected_text) if corrected_text.strip() else None)
    )
    has_downstream_artifacts = any(
        (directory / relative).exists()
        for relative in EXPERIMENTAL_ARTIFACTS.values()
    )
    if (
        reference_hash
        and reference_hash != draft_hash
        and has_downstream_artifacts
    ):
        invalidate_downstream(
            state,
            changed_at_utc=now,
            include_score=False,
        )
    state["state"] = "lyrics_draft_saved"
    state["current_stage"] = "lyrics_review"
    state["failed_stage"] = None
    state["error_message"] = None
    state["lyric_review"].update(
        {
            "status": "draft_saved",
            "language": language or "en",
            "draft_updated_at_utc": now,
            "draft_sha256": draft_hash,
            "confirmed_at_utc": None,
            "confirmed_lyrics_sha256": None,
            "confirmation_method": None,
        }
    )
    save_workflow_state(project_id, state, projects_root=projects_root)
    return {
        "project_id": project_id,
        "saved": True,
        "confirmed": False,
        "state": "lyrics_draft_saved",
        "draft_sha256": draft_hash,
    }


def confirm_lyrics(
    project_id: str,
    lines: Iterable[Any] | None = None,
    *,
    language: str = "en",
    confirmation_method: str = "api_explicit_confirmation",
    projects_root: Path = PROJECTS_ROOT,
) -> dict[str, Any]:
    directory = project_directory(project_id, projects_root)
    draft_path = (
        directory / "working" / "lyrics" / "lyrics_review_draft.txt"
    )
    corrected_path = (
        directory / "working" / "lyrics" / "corrected_lyrics.txt"
    )
    if lines is None:
        draft_text = safe_read_text(draft_path) if draft_path.exists() else ""
        corrected_text = (
            safe_read_text(corrected_path) if corrected_path.exists() else ""
        )
        if draft_text.strip():
            text = lyric_text(draft_text.splitlines())
        elif corrected_text.strip():
            text = lyric_text(corrected_text.splitlines())
        else:
            raise ValueError("No lyric draft is available to confirm.")
    else:
        text = lyric_text(lines)

    state = load_workflow_state(project_id, projects_root=projects_root)
    now = utc_now()
    new_hash = sha256_text(text)
    previous_hash = state["lyric_review"].get("confirmed_lyrics_sha256")
    text_changed = previous_hash != new_hash
    archived = (
        _archive_experimental_artifacts(
            directory,
            now,
            include_score=True,
        )
        if text_changed
        else []
    )
    atomic_write_text(corrected_path, text)
    atomic_write_text(draft_path, text)
    if text_changed:
        invalidate_downstream(
            state,
            changed_at_utc=now,
            include_score=True,
        )

    metadata_path = directory / "project.json"
    metadata = read_json(metadata_path)
    relative_corrected = corrected_path.relative_to(PROJECT_ROOT).as_posix()
    metadata.setdefault("outputs", {})["corrected_lyrics"] = (
        relative_corrected
    )
    metadata.setdefault("settings", {})["lyrics_language"] = language or "en"
    correction_stage = metadata.setdefault("stages", {}).setdefault(
        "lyrics_correction", {}
    )
    correction_stage.update(
        {
            "status": "completed",
            "started_at_utc": (
                correction_stage.get("started_at_utc") or now
            ),
            "completed_at_utc": now,
            "error": None,
        }
    )
    if text_changed:
        score_stage = metadata.setdefault("stages", {}).setdefault(
            "score_generation", {}
        )
        score_stage.update(
            {
                "status": "stale",
                "completed_at_utc": now,
                "error": None,
            }
        )
    metadata["updated_at_utc"] = now
    atomic_write_json(metadata_path, metadata)

    state["state"] = "awaiting_lyrics_review"
    state["current_stage"] = "lyrics_review"
    state["failed_stage"] = None
    state["error_message"] = None
    state["lyric_review"].update(
        {
            "status": "confirmed",
            "language": language or "en",
            "draft_updated_at_utc": now,
            "draft_sha256": new_hash,
            "confirmed_at_utc": now,
            "confirmed_lyrics_sha256": new_hash,
            "confirmation_method": confirmation_method,
        }
    )
    state["experimental_analysis"]["status"] = (
        "pending" if text_changed else state["experimental_analysis"]["status"]
    )
    save_workflow_state(project_id, state, projects_root=projects_root)
    return {
        "project_id": project_id,
        "saved": True,
        "confirmed": True,
        "state": "awaiting_lyrics_review",
        "lyrics_sha256": new_hash,
        "lyrics_changed": text_changed,
        "archived_artifact_count": len(archived),
        "invalidated_stages": list(POST_REVIEW_STAGE_IDS)
        if text_changed
        else [],
    }


def workflow_public_view(state: dict[str, Any]) -> dict[str, Any]:
    core = state.get("core_processing", {})
    experimental = state.get("experimental_analysis", {})
    stages = []
    for group_name, group in (
        ("core", core),
        ("post_review", experimental),
    ):
        for stage_id, record in group.get("stages", {}).items():
            stages.append(
                {
                    "id": stage_id,
                    "group": group_name,
                    "status": record.get("status", "pending"),
                    "started_at_utc": record.get("started_at_utc"),
                    "completed_at_utc": record.get("completed_at_utc"),
                    "error": (
                        learner_failure(stage_id)[1]
                        if record.get("status") == "failed"
                        else None
                    ),
                    "output_available": bool(
                        record.get("output_available")
                    ),
                }
            )
    lyric_status = state.get("lyric_review", {}).get(
        "status", "review_required"
    )
    all_records = list(core.get("stages", {}).values()) + list(
        experimental.get("stages", {}).values()
    )
    completed_count = sum(
        record.get("status") == "completed" for record in all_records
    )
    progress = (
        round(100 * completed_count / len(all_records))
        if all_records
        else 0
    )
    failed_stage = state.get("failed_stage")
    failure_category, failure_message = learner_failure(failed_stage)
    if state.get("state") == "guidance_ready":
        # The terminal workflow state is authoritative. Optional legacy stage
        # records must not leave a completed learner workflow below 100%.
        progress = 100
    elif state.get("state") == "failed":
        progress = min(progress, 99)
    return {
        "schema_version": state.get("schema_version"),
        "project_id": state.get("project_id"),
        "created_at_utc": state.get("created_at_utc"),
        "state": state.get("state"),
        "active_stage": (
            None
            if state.get("state") == "guidance_ready"
            else state.get("current_stage")
        ),
        "completed_stages": state.get("completed_stages", []),
        "failed_stage": failed_stage,
        "failure_category": (
            failure_category if state.get("state") == "failed" else None
        ),
        "error": failure_message if state.get("state") == "failed" else None,
        "lyric_review_status": lyric_status,
        "lyric_confirmation_timestamp": state.get(
            "lyric_review", {}
        ).get("confirmed_at_utc"),
        "experimental_analysis_status": experimental.get("status"),
        "progress": progress,
        "can_review_lyrics": state.get("state")
        in {
            "awaiting_lyrics_review",
            "lyrics_draft_saved",
            "failed",
        },
        "can_explore_guidance": (
            state.get("state") == "guidance_ready"
            and experimental.get("status") == "completed"
        ),
        "stages": stages,
        "updated_at_utc": state.get("updated_at_utc"),
    }
