"""Local HTTP API that connects the Vocalis UI to the Python pipeline."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
import uuid
import wave
import unicodedata
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from app.analysis_provenance import (
    create_fresh_analysis_provenance,
    record_lyrics_source,
    record_stage as record_provenance_stage,
    refresh_final_artifacts,
)
from app.project_api_data import (
    build_aggregate_analysis,
    build_lyrics_payload,
    build_phrase_evidence,
    list_projects,
)
from app.manual_guidance import delete_annotation, save_annotation
from app.project_workflow import (
    confirm_lyrics,
    load_workflow_state,
    mark_stage,
    project_directory,
    save_lyric_draft,
    save_workflow_state,
    workflow_public_view,
)
from app.project_job_control import (
    release_project_job,
    reserve_project_job,
)
from app.run_project_guidance import run_guidance
from app.safe_persistence import PersistenceWriteError, read_json as safe_read_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"
UPLOADS_ROOT = PROJECT_ROOT / "data" / "uploads"


def learner_download_filename(title: str, extension: str) -> str:
    """Create a readable, header-safe filename without project identifiers."""
    ascii_title = unicodedata.normalize("NFKD", str(title or "song")).encode(
        "ascii", "ignore"
    ).decode("ascii")
    stem = re.sub(r"[^A-Za-z0-9]+", "-", ascii_title).strip("-").lower()
    stem = re.sub(r"-+", "-", stem)[:80].rstrip("-") or "song"
    return f"{stem}-vocal-score.{extension.lstrip('.')}"


def active_score_state(
    workflow_state: dict[str, Any], musicxml_path: Path | None
) -> tuple[bool, str, str]:
    """Validate that the score belongs to the currently confirmed lyrics."""
    review = workflow_state.get("lyric_review", {})
    record = workflow_state.get("experimental_analysis", {}).get(
        "stages", {}
    ).get("score_generation", {})
    status = str(record.get("status", "pending"))
    confirmed_hash = review.get("confirmed_lyrics_sha256")
    current = bool(
        review.get("status") == "confirmed"
        and confirmed_hash
        and status == "completed"
        and record.get("input_lyrics_sha256") == confirmed_hash
        and record.get("output_available") is not False
        and musicxml_path
        and musicxml_path.exists()
    )
    if current:
        return True, "available", "Your music sheet is ready to download."
    if review.get("status") != "confirmed":
        return (
            False,
            "lyrics_review_required",
            "Finish reviewing the lyrics to generate the music sheet.",
        )
    if status in {"pending", "running", "stale"}:
        return (
            False,
            "preparing",
            "The music sheet is still being prepared.",
        )
    return (
        False,
        "failed",
        "The music sheet could not be generated. Please process the song again.",
    )
WHISPER_PYTHON = PROJECT_ROOT / ".venv-whisperx" / "Scripts" / "python.exe"
SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
ACTIVE_GUIDANCE_JOB_STATUSES = {
    "starting_guidance",
    "post_review_processing",
}
ACTIVE_INITIAL_JOB_STATUSES = {"queued", "running"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return value[:60] or "song"


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def fresh_project_id(filename: str) -> str:
    """Return a collision-resistant ID for one completely independent run."""

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    nonce = uuid.uuid4().hex[:10]
    return f"{safe_slug(Path(filename).stem)}_{timestamp}_{nonce}"


def matching_audio_projects(audio_sha256: str) -> list[str]:
    """Find duplicates for a notice only; results are never reused."""

    matches: list[str] = []
    if not PROJECTS_ROOT.exists():
        return matches
    for directory in PROJECTS_ROOT.iterdir():
        provenance = directory / "analysis_provenance.json"
        if not directory.is_dir() or not provenance.exists():
            continue
        try:
            document = safe_read_json(provenance)
        except (OSError, json.JSONDecodeError):
            continue
        if document.get("audio_sha256") == audio_sha256:
            matches.append(directory.name)
    return sorted(matches)


def update_job(job_id: str, **values: Any) -> None:
    with JOBS_LOCK:
        JOBS.setdefault(job_id, {}).update(values)


def public_job_view(job: dict[str, Any]) -> dict[str, Any]:
    """Return polling fields without internal exceptions or lock tokens."""

    return {
        key: value
        for key, value in job.items()
        if not key.startswith("_") and key not in {"error", "technical_error"}
    }


def apply_failure_fallback(project_id: str, view: dict[str, Any]) -> dict[str, Any]:
    if view.get("state") == "failed":
        return view
    directory = PROJECTS_ROOT / project_id / "working" / "failures"
    candidates = sorted(
        directory.glob("failure-*.json") if directory.exists() else [],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return view
    try:
        marker = safe_read_json(candidates[0])
    except (OSError, ValueError, json.JSONDecodeError):
        return view
    failed_stage = str(marker.get("failed_stage") or "project_persistence")
    from app.project_workflow import learner_failure

    category, message = learner_failure(failed_stage)
    return {
        **view,
        "state": "failed",
        "active_stage": None,
        "failed_stage": failed_stage,
        "failure_category": category,
        "error": message,
        "progress": min(int(view.get("progress") or 0), 99),
        "updated_at_utc": marker.get("failed_at_utc"),
    }


def reserve_guidance_job(project_id: str) -> bool:
    """Atomically prevent concurrent guidance runs for one project."""

    with JOBS_LOCK:
        current_status = JOBS.get(project_id, {}).get("status")
        if current_status in ACTIVE_GUIDANCE_JOB_STATUSES:
            return False
        token = reserve_project_job(PROJECTS_ROOT / project_id, "guidance")
        if token is None:
            return False
        JOBS.setdefault(project_id, {}).update(
            {
                "project_id": project_id,
                "status": "starting_guidance",
                "message": "Starting post-review analysis",
                "error": None,
                "_reservation_token": token,
            }
        )
        return True


def reserve_initial_job(project_id: str) -> str | None:
    """Reserve the initial pipeline across threads and backend instances."""

    with JOBS_LOCK:
        current = JOBS.get(project_id, {})
        if (
            current.get("status") in ACTIVE_INITIAL_JOB_STATUSES
            and current.get("_reservation_token")
        ):
            return None
        token = reserve_project_job(PROJECTS_ROOT / project_id, "initial")
        if token is None:
            return None
        JOBS.setdefault(project_id, {})["_reservation_token"] = token
        return token


def run_module(project_id: str, python: Path, module: str, *arguments: str) -> None:
    command = [str(python), "-m", module, *arguments]
    environment = os.environ.copy()
    environment.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    executable_directories = [
        str(PROJECT_ROOT / ".venv" / "Scripts"),
        str(PROJECT_ROOT / ".venv-whisperx" / "Scripts"),
    ]
    environment["PATH"] = os.pathsep.join(
        executable_directories + [environment.get("PATH", "")]
    )
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log_file = PROJECTS_ROOT / project_id / "logs" / "local_pipeline.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as file:
        file.write(f"\n=== {' '.join(command[2:])} ===\n")
        file.write(result.stdout)
        file.write(result.stderr)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"{module} exited with code {result.returncode}")


def ingest_with_python(project_id: str) -> None:
    """Create canonical audio without depending on a system FFmpeg command."""
    project_directory = PROJECTS_ROOT / project_id
    metadata_file = project_directory / "project.json"
    metadata = safe_read_json(metadata_file)
    source = PROJECT_ROOT / metadata["source_audio"]["stored_path"]
    audio, sample_rate = librosa.load(source, sr=44100, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    canonical = project_directory / "working" / "audio" / "canonical.wav"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    sf.write(canonical, audio.T, sample_rate, subtype="PCM_16")
    duration = audio.shape[-1] / sample_rate
    audio_metadata_file = canonical.parent / "audio_metadata.json"
    audio_metadata_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "project_id": project_id,
                "created_at_utc": utc_now(),
                "canonical": {
                    "path": canonical.relative_to(PROJECT_ROOT).as_posix(),
                    "duration_s": duration,
                    "sample_rate": sample_rate,
                    "channels": 2,
                    "codec_name": "pcm_s16le",
                },
                "conversion_settings": {
                    "sample_rate": 44100,
                    "channels": 2,
                    "codec": "pcm_s16le",
                    "implementation": "librosa_soundfile_local_fallback",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metadata["outputs"]["canonical_audio"] = canonical.relative_to(PROJECT_ROOT).as_posix()
    metadata["outputs"]["audio_metadata"] = audio_metadata_file.relative_to(PROJECT_ROOT).as_posix()
    stage = metadata["stages"]["ingestion"]
    stage.update(
        {
            "status": "completed",
            "started_at_utc": stage.get("started_at_utc") or utc_now(),
            "completed_at_utc": utc_now(),
            "error": None,
        }
    )
    metadata["updated_at_utc"] = utc_now()
    metadata_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_fresh_project(
    project_id: str,
    upload_path: Path,
    title: str,
    original_filename: str,
    audio_sha256: str,
    duplicate_project_ids: list[str],
) -> None:
    """Synchronously create a brand-new project and empty workflow manifest."""

    run_module(
        project_id,
        Path(sys.executable),
        "app.create_project",
        str(upload_path),
        "--project-id",
        project_id,
        "--title",
        title,
    )
    project_path = PROJECTS_ROOT / project_id
    metadata_file = project_path / "project.json"
    metadata = safe_read_json(metadata_file)
    metadata["source_audio"]["original_filename"] = Path(
        original_filename
    ).name
    metadata["source_audio"]["sha256"] = audio_sha256
    metadata.setdefault("settings", {})["fresh_analysis"] = True
    metadata_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    state = load_workflow_state(project_id, new_project=True)
    state["state"] = "core_processing"
    state["current_stage"] = "project_created"
    state["core_processing"]["status"] = "running"
    state["configuration_snapshot"]["fresh_analysis"] = True
    save_workflow_state(project_id, state)
    mark_stage(
        project_id,
        "project_created",
        "completed",
        group="core_processing",
        output_available=True,
        model_or_configuration={"fresh_analysis": True},
    )
    create_fresh_analysis_provenance(
        project_path,
        project_id=project_id,
        uploaded_filename=original_filename,
        audio_sha256=audio_sha256,
        created_at_utc=str(metadata.get("created_at_utc") or utc_now()),
        settings=metadata.get("settings", {}),
        duplicate_project_ids=duplicate_project_ids,
    )
    record_provenance_stage(
        project_path,
        "project_created",
        "completed",
        model_or_configuration={"fresh_analysis": True},
    )
    refresh_final_artifacts(project_path)


def _log_internal_failure(project_id: str, error: BaseException) -> None:
    log_file = PROJECTS_ROOT / project_id / "logs" / "local_pipeline.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(
            f"\n=== orchestration failure {utc_now()} ===\n"
            f"{type(error).__name__}: {error}\n"
        )


def _write_failure_fallback(project_id: str, stage_id: str) -> None:
    """Persist a unique failure marker if the workflow target cannot be replaced."""

    directory = PROJECTS_ROOT / project_id / "working" / "failures"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"failure-{uuid.uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "project_id": project_id,
                "failed_stage": stage_id,
                "failed_at_utc": utc_now(),
            },
            handle,
            indent=2,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _process_project_reserved(project_id: str) -> None:
    project_path = PROJECTS_ROOT / project_id
    try:
        update_job(
            project_id,
            status="running",
            step_index=0,
            message="Preparing audio",
        )
        record_provenance_stage(project_path, "ingestion", "running")
        mark_stage(
            project_id,
            "ingestion",
            "running",
            group="core_processing",
        )
        ingest_with_python(project_id)
        mark_stage(
            project_id,
            "ingestion",
            "completed",
            group="core_processing",
            output_available=True,
        )
        record_provenance_stage(
            project_path,
            "ingestion",
            "completed",
            model_or_configuration={
                "implementation": "librosa_soundfile_local_fallback",
                "librosa_version": package_version("librosa"),
                "soundfile_version": package_version("soundfile"),
                "sample_rate": 44100,
                "channels": 2,
            },
        )
        refresh_final_artifacts(project_path)

        update_job(project_id, step_index=1, message="Separating vocals and accompaniment")
        record_provenance_stage(project_path, "vocal_separation", "running")
        mark_stage(
            project_id,
            "vocal_separation",
            "running",
            group="core_processing",
        )
        run_module(project_id, Path(sys.executable), "app.separate_project_vocals", project_id)
        mark_stage(
            project_id,
            "vocal_separation",
            "completed",
            group="core_processing",
            output_available=True,
        )
        separation_metadata = read_json(
            project_path / "working" / "stems" / "separation_metadata.json"
        )
        record_provenance_stage(
            project_path,
            "vocal_separation",
            "completed",
            model_or_configuration={
                "model": separation_metadata.get("model", "htdemucs"),
                "mode": separation_metadata.get("mode"),
                "package_version": package_version("demucs-infer"),
            },
        )
        refresh_final_artifacts(project_path)

        update_job(project_id, step_index=2, message="Detecting tempo and key")
        record_provenance_stage(project_path, "music_analysis", "running")
        mark_stage(
            project_id,
            "music_analysis",
            "running",
            group="core_processing",
        )
        run_module(project_id, Path(sys.executable), "app.analyze_project_music", project_id)
        mark_stage(
            project_id,
            "music_analysis",
            "completed",
            group="core_processing",
            output_available=True,
        )
        record_provenance_stage(
            project_path,
            "music_analysis",
            "completed",
            model_or_configuration={
                "implementation": "librosa",
                "librosa_version": package_version("librosa"),
            },
        )
        refresh_final_artifacts(project_path)
        update_job(project_id, step_index=2, message="Transcribing vocal notes and rhythm")
        record_provenance_stage(project_path, "note_transcription", "running")
        mark_stage(
            project_id,
            "note_transcription",
            "running",
            group="core_processing",
        )
        run_module(project_id, Path(sys.executable), "app.transcribe_project_notes", project_id)
        mark_stage(
            project_id,
            "note_transcription",
            "completed",
            group="core_processing",
            output_available=True,
        )
        note_metadata = read_json(
            project_path
            / "working"
            / "analysis"
            / "notes"
            / "note_transcription.json"
        )
        record_provenance_stage(
            project_path,
            "note_transcription",
            "completed",
            model_or_configuration={
                "backend": "basic_pitch",
                "package_version": package_version("basic-pitch"),
                "settings": note_metadata.get("settings", {}),
            },
        )
        refresh_final_artifacts(project_path)

        update_job(project_id, step_index=3, message="Recognizing English lyrics")
        record_provenance_stage(project_path, "automatic_lyrics", "running")
        mark_stage(
            project_id,
            "automatic_lyrics",
            "running",
            group="core_processing",
        )
        run_module(
            project_id,
            WHISPER_PYTHON,
            "app.transcribe_project_lyrics",
            project_id,
            "--language",
            "en",
        )
        automatic_metadata = read_json(
            PROJECTS_ROOT
            / project_id
            / "working"
            / "lyrics"
            / "automatic_lyrics.json"
        )
        mark_stage(
            project_id,
            "automatic_lyrics",
            "completed",
            group="core_processing",
            output_available=True,
            model_or_configuration={
                "model": automatic_metadata.get("model"),
                "device": automatic_metadata.get("device"),
                "compute_type": automatic_metadata.get("compute_type"),
                "beam_size": automatic_metadata.get("beam_size"),
                "language": "en",
            },
        )
        record_provenance_stage(
            project_path,
            "automatic_lyrics",
            "completed",
            model_or_configuration={
                "model": automatic_metadata.get("model"),
                "device": automatic_metadata.get("device"),
                "compute_type": automatic_metadata.get("compute_type"),
                "beam_size": automatic_metadata.get("beam_size"),
                "language": "en",
            },
        )
        record_provenance_stage(
            project_path,
            "lyric_hallucination_filter",
            "completed",
            model_or_configuration={
                "version": automatic_metadata.get(
                    "hallucination_filter_version"
                ),
                "raw_evidence_preserved": True,
                "segment_state_counts": automatic_metadata.get(
                    "segment_state_counts", {}
                ),
                "project_level_cache_reused": False,
            },
        )
        record_lyrics_source(
            project_path,
            source="machine_generated_pending_review",
            machine_generated=True,
            user_corrected=False,
        )
        refresh_final_artifacts(project_path)
        state = load_workflow_state(project_id)
        state["state"] = "awaiting_lyrics_review"
        state["current_stage"] = "lyrics_review"
        state["core_processing"]["status"] = "completed"
        state["lyric_review"]["status"] = "review_required"
        save_workflow_state(project_id, state)
        update_job(
            project_id,
            status="awaiting_lyrics_review",
            step_index=4,
            total_steps=4,
            message="Automatic lyrics ready for review",
            completed_at_utc=utc_now(),
        )
    except Exception as error:
        try:
            _log_internal_failure(project_id, error)
        except OSError:
            pass
        persistence_failure = isinstance(error, PersistenceWriteError)
        failed_stage = "project_persistence" if persistence_failure else None
        try:
            failed_stage = failed_stage or load_workflow_state(project_id).get(
                "current_stage"
            ) or "core_processing"
            record_provenance_stage(
                project_path,
                str(failed_stage),
                "failed",
                error=f"{type(error).__name__}: {error}",
            )
        except Exception:
            pass
        try:
            directory = PROJECTS_ROOT / project_id
            if (directory / "project.json").exists():
                state = load_workflow_state(project_id)
                failed_stage = failed_stage or state.get("current_stage") or "core_processing"
                mark_stage(
                    project_id,
                    failed_stage,
                    "failed",
                    group="core_processing",
                    error=f"{type(error).__name__}: {error}",
                )
        except Exception:
            try:
                _write_failure_fallback(
                    project_id,
                    str(failed_stage or "project_persistence"),
                )
            except OSError:
                pass
        update_job(
            project_id,
            status="failed",
            message=(
                "Saving project progress"
                if persistence_failure
                else "Analysis needs attention"
            ),
            error=None,
            technical_error=f"{type(error).__name__}: {error}",
            completed_at_utc=utc_now(),
        )


def process_project(project_id: str, reservation_token: str | None = None) -> None:
    token = reservation_token or reserve_initial_job(project_id)
    if token is None:
        return
    try:
        _process_project_reserved(project_id)
    finally:
        release_project_job(PROJECTS_ROOT / project_id, token)
        with JOBS_LOCK:
            job = JOBS.get(project_id)
            if job and job.get("_reservation_token") == token:
                job.pop("_reservation_token", None)


def _process_guidance_reserved(project_id: str, force: bool = False) -> None:
    update_job(
        project_id,
        status="post_review_processing",
        message="Running post-review analysis",
        error=None,
    )
    try:
        run_guidance(project_id, force=force)
        project_path = PROJECTS_ROOT / project_id
        state = load_workflow_state(project_id)
        for stage_id, record in state.get(
            "experimental_analysis", {}
        ).get("stages", {}).items():
            if record.get("status") == "completed":
                record_provenance_stage(
                    project_path,
                    stage_id,
                    "completed",
                    model_or_configuration=record.get(
                        "model_or_configuration"
                    ),
                )
        refresh_final_artifacts(project_path)
        update_job(
            project_id,
            status="guidance_ready",
            message="Experimental guidance is ready",
            completed_at_utc=utc_now(),
        )
    except Exception as error:
        try:
            state = load_workflow_state(project_id)
            project_path = PROJECTS_ROOT / project_id
            for stage_id, record in state.get(
                "experimental_analysis", {}
            ).get("stages", {}).items():
                if record.get("status") == "completed":
                    record_provenance_stage(
                        project_path,
                        stage_id,
                        "completed",
                        model_or_configuration=record.get(
                            "model_or_configuration"
                        ),
                    )
            failed_stage = state.get("failed_stage") or state.get(
                "current_stage"
            ) or "post_review_processing"
            record_provenance_stage(
                PROJECTS_ROOT / project_id,
                str(failed_stage),
                "failed",
                error=f"{type(error).__name__}: {error}",
            )
            refresh_final_artifacts(project_path)
        except Exception:
            pass
        update_job(
            project_id,
            status="failed",
            message="Post-review analysis failed",
            error=f"{type(error).__name__}: {error}",
            completed_at_utc=utc_now(),
        )


def process_guidance(project_id: str, force: bool = False) -> None:
    with JOBS_LOCK:
        token = JOBS.get(project_id, {}).get("_reservation_token")
    if not token:
        if not reserve_guidance_job(project_id):
            return
        with JOBS_LOCK:
            token = JOBS.get(project_id, {}).get("_reservation_token")
    try:
        _process_guidance_reserved(project_id, force=force)
    finally:
        release_project_job(PROJECTS_ROOT / project_id, token)
        with JOBS_LOCK:
            job = JOBS.get(project_id)
            if job and job.get("_reservation_token") == token:
                job.pop("_reservation_token", None)


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return safe_read_json(path)


def resolve_output(metadata: dict[str, Any], name: str) -> Path | None:
    value = metadata.get("outputs", {}).get(name)
    if not value:
        return None
    path = (PROJECT_ROOT / value).resolve()
    if path != PROJECT_ROOT and PROJECT_ROOT not in path.parents:
        return None
    return path


def audio_duration(path: Path | None) -> float:
    if path is None or not path.exists():
        return 0.0
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def audio_asset_view(
    metadata: dict[str, Any],
    workflow_state: dict[str, Any],
    base: str,
    *,
    kind: str,
    output_name: str,
    stage_name: str,
) -> dict[str, Any]:
    """Describe a playable asset without advertising a file before it exists."""

    registered_value = metadata.get("outputs", {}).get(output_name)
    path = resolve_output(metadata, output_name)
    stage_status = metadata.get("stages", {}).get(stage_name, {}).get(
        "status", "pending"
    )

    if path is not None and path.exists() and path.is_file():
        stat = path.stat()
        version = f"{stat.st_mtime_ns}:{stat.st_size}"
        query = urllib.parse.urlencode({"v": version})
        return {
            "status": "available",
            "url": f"{base}/asset/{kind}?{query}",
            "version": version,
        }

    workflow_status = workflow_state.get("state", "core_processing")
    terminal_workflow = workflow_status not in {
        "core_processing",
        "post_review_processing",
    }
    if (
        workflow_status == "failed"
        or stage_status == "failed"
        or stage_status == "completed"
        or terminal_workflow
    ):
        status = "failed"
    elif registered_value:
        status = "temporarily_unavailable"
    else:
        status = "preparing"

    return {"status": status, "url": "", "version": None}


def build_project_result(project_id: str) -> dict[str, Any]:
    project_directory = project_directory_for_api(project_id)
    metadata_file = project_directory / "project.json"
    if not metadata_file.exists():
        raise FileNotFoundError(project_id)
    metadata = read_json(metadata_file)
    tempo_data = read_json(resolve_output(metadata, "tempo_analysis"))
    key_data = read_json(resolve_output(metadata, "key_analysis"))
    alignment = read_json(resolve_output(metadata, "word_alignment"))
    techniques = read_json(resolve_output(metadata, "technique_analysis"))
    notes_path = resolve_output(metadata, "quantized_notes") or resolve_output(metadata, "detected_notes")
    note_count = 0
    if notes_path and notes_path.exists():
        with notes_path.open("r", encoding="utf-8", newline="") as file:
            note_count = sum(1 for _ in csv.DictReader(file))

    lines = alignment.get("lines", [])
    phrases_by_id = {
        str(item.get("phrase_id")): item
        for item in techniques.get("phrase_mappings", [])
    }
    phrase_rows = []
    for index, line in enumerate(lines, start=1):
        phrase = phrases_by_id.get(str(line.get("line_id")), {})
        display = phrase.get("display_technique", {})
        phrase_rows.append(
            {
                "id": str(index).zfill(2),
                "lyric": line.get("text", ""),
                "start": line.get("start_s", 0),
                "end": line.get("end_s", 0),
                "technique": display.get("name", "No distinct technique detected"),
            }
        )

    word_count = sum(len(line.get("words", [])) for line in lines)
    duration = audio_duration(resolve_output(metadata, "canonical_audio"))
    base = f"http://127.0.0.1:8000/projects/{urllib.parse.quote(project_id)}"
    workflow_state = load_workflow_state(project_id)
    audio_assets = {
        "original": audio_asset_view(
            metadata,
            workflow_state,
            base,
            kind="original",
            output_name="canonical_audio",
            stage_name="ingestion",
        ),
        "vocals": audio_asset_view(
            metadata,
            workflow_state,
            base,
            kind="vocals",
            output_name="vocals",
            stage_name="vocal_separation",
        ),
        "accompaniment": audio_asset_view(
            metadata,
            workflow_state,
            base,
            kind="accompaniment",
            output_name="accompaniment",
            stage_name="vocal_separation",
        ),
    }
    score_record = workflow_state.get(
        "experimental_analysis", {}
    ).get("stages", {}).get("score_generation", {})
    score_status = score_record.get("status", "pending")
    musicxml_path = resolve_output(metadata, "musicxml")
    midi_path = resolve_output(metadata, "midi")
    note_midi_path = resolve_output(metadata, "note_midi")
    score_current, score_download_status, score_download_message = (
        active_score_state(workflow_state, musicxml_path)
    )
    score_metadata = read_json(resolve_output(metadata, "score_metadata"))
    score_version_marker = (
        score_metadata.get("created_at_utc")
        or (
            str(musicxml_path.stat().st_mtime_ns)
            if musicxml_path and musicxml_path.exists()
            else "unavailable"
        )
    )
    score_version = (
        f"{score_version_marker}:{musicxml_path.stat().st_mtime_ns}"
        if musicxml_path and musicxml_path.exists()
        else str(score_version_marker)
    )
    version_query = urllib.parse.urlencode({"v": score_version})
    musicxml_download_query = urllib.parse.urlencode(
        {"v": score_version, "download": "1"}
    )
    midi_download_query = urllib.parse.urlencode(
        {"v": score_version, "download": "1"}
    )
    musicxml_filename = learner_download_filename(
        metadata.get("title", project_id), "musicxml"
    )
    note_midi_version = (
        str(note_midi_path.stat().st_mtime_ns)
        if note_midi_path and note_midi_path.exists()
        else "unavailable"
    )
    note_midi_query = urllib.parse.urlencode({"v": note_midi_version})
    result = {
        "project_id": project_id,
        "title": metadata.get("title", project_id),
        "original_filename": metadata.get("source_audio", {}).get("original_filename", ""),
        "duration": duration,
        "tempo": round(float(tempo_data.get("displayed_bpm", tempo_data.get("estimated_bpm", 0)))),
        "key": key_data.get("detected_key", "Unknown"),
        "word_count": word_count,
        "note_count": note_count,
        "phrase_count": len(lines),
        "lyrics": [line.get("text", "") for line in lines],
        "phrases": phrase_rows,
        "score": {
            "status": score_status,
            "current": score_current,
            "version": score_version if score_current else None,
            "download_status": score_download_status,
            "download_message": score_download_message,
            "download_filename": musicxml_filename,
        },
        "assets": {
            "original": audio_assets["original"]["url"],
            "vocals": audio_assets["vocals"]["url"],
            "accompaniment": audio_assets["accompaniment"]["url"],
            "musicxml": (
                f"{base}/asset/musicxml?{version_query}"
                if score_current
                else ""
            ),
            "musicxml_download": (
                f"{base}/asset/musicxml?{musicxml_download_query}"
                if score_current
                else ""
            ),
            "midi": (
                f"{base}/asset/midi?{version_query}"
                if score_current and midi_path and midi_path.exists()
                else (
                    f"{base}/asset/note_midi?{note_midi_query}"
                    if score_status == "pending"
                    and note_midi_path
                    and note_midi_path.exists()
                    else ""
                )
            ),
            "midi_download": (
                f"{base}/asset/midi?{midi_download_query}"
                if score_current and midi_path and midi_path.exists()
                else ""
            ),
        },
        "audio_assets": audio_assets,
    }
    result["workflow"] = workflow_public_view(
        workflow_state
    )
    return result


def project_directory_for_api(project_id: str) -> Path:
    return project_directory(project_id)


ASSET_OUTPUTS = {
    "original": "canonical_audio",
    "vocals": "vocals",
    "accompaniment": "accompaniment",
    "musicxml": "musicxml",
    "midi": "midi",
    "note_midi": "note_midi",
}


class VocalisHandler(BaseHTTPRequestHandler):
    server_version = "VocalisLocal/1.0"

    def end_headers(self) -> None:
        # The Vite development server chooses the next free local port when
        # 3000 is unavailable. Reflect only a local browser origin so the UI
        # can still reach this loopback-only API on (for example) port 3001.
        # Do not use a wildcard: uploads and project updates must remain local.
        origin = self.headers.get("Origin", "")
        parsed_origin = urllib.parse.urlparse(origin)
        if parsed_origin.scheme == "http" and parsed_origin.hostname in {
            "localhost",
            "127.0.0.1",
        }:
            allowed_origin = origin
        else:
            allowed_origin = "http://localhost:3000"

        self.send_header("Access-Control-Allow-Origin", allowed_origin)
        self.send_header("Vary", "Origin")
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"
        )
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._do_post_impl()
        except PersistenceWriteError as error:
            debug_file = UPLOADS_ROOT / "api_error.log"
            debug_file.parent.mkdir(parents=True, exist_ok=True)
            with debug_file.open("a", encoding="utf-8") as handle:
                handle.write(f"{utc_now()} {type(error).__name__}: {error}\n")
            self.send_json(
                {
                    "error": (
                        "Vocalis could not save the project's analysis progress. "
                        "Close any duplicate Vocalis windows and try again."
                    )
                },
                500,
            )
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except FileNotFoundError:
            self.send_json({"error": "Project not found"}, 404)
        except RuntimeError as error:
            self.send_json({"error": str(error)}, 409)
        except Exception as error:
            debug_file = UPLOADS_ROOT / "api_error.log"
            debug_file.parent.mkdir(parents=True, exist_ok=True)
            with debug_file.open("a", encoding="utf-8") as handle:
                handle.write(f"{utc_now()} {type(error).__name__}: {error}\n")
            try:
                self.send_json(
                    {
                        "error": (
                            "Vocalis could not start this analysis. "
                            "Please try again."
                        )
                    },
                    500,
                )
            except Exception:
                pass

    def do_PUT(self) -> None:  # noqa: N802
        try:
            self._do_put_impl()
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except FileNotFoundError:
            self.send_json({"error": "Project not found"}, 404)
        except RuntimeError as error:
            self.send_json({"error": str(error)}, 409)
        except Exception as error:
            self.send_json(
                {"error": f"{type(error).__name__}: {error}"}, 500
            )

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        parts = [
            urllib.parse.unquote(part)
            for part in parsed.path.strip("/").split("/")
            if part
        ]
        if (
            len(parts) == 4
            and parts[0] == "projects"
            and parts[2] == "guidance-annotations"
        ):
            try:
                project_directory_for_api(parts[1])
                if not delete_annotation(parts[1], parts[3]):
                    self.send_json({"error": "Manual guidance annotation not found"}, 404)
                    return
                self.send_json(
                    {"deleted": True, "annotation_id": parts[3]},
                    200,
                )
            except FileNotFoundError:
                self.send_json({"error": "Project not found"}, 404)
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
            return
        if not (len(parts) == 2 and parts[0] == "projects"):
            self.send_json({"error": "Not found"}, 404)
            return
        project_id = parts[1]
        try:
            directory = project_directory_for_api(project_id).resolve()
            projects_root = PROJECTS_ROOT.resolve()
            if directory.parent != projects_root:
                raise ValueError("Invalid project path.")
            with JOBS_LOCK:
                job = JOBS.get(project_id, {})
                if job.get("status") in {
                    "queued",
                    "running",
                    "starting_guidance",
                    "post_review_processing",
                }:
                    self.send_json(
                        {
                            "error": (
                                "This analysis is still running and cannot "
                                "be deleted yet."
                            )
                        },
                        409,
                    )
                    return
            shutil.rmtree(directory)
            with JOBS_LOCK:
                JOBS.pop(project_id, None)
            self.send_json({"deleted": True, "project_id": project_id})
        except FileNotFoundError:
            self.send_json({"error": "Project not found"}, 404)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except OSError as error:
            self.send_json(
                {"error": f"Project could not be deleted: {error}"}, 409
            )

    def read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_JSON_BODY_BYTES:
            raise ValueError(
                "JSON body must be between 1 byte and 1 MB."
            )
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid JSON body.") from error
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object.")
        return payload

    def _do_post_impl(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [
            urllib.parse.unquote(part)
            for part in parsed.path.strip("/").split("/")
            if part
        ]
        if (
            len(parts) == 3
            and parts[0] == "projects"
            and parts[2] == "guidance-annotations"
        ):
            project_directory_for_api(parts[1])
            payload = self.read_json_body()
            analysis = build_aggregate_analysis(parts[1])
            known_ai_mark_ids = {
                str(mark.get("mark_id"))
                for phrase in analysis.get("phrases", [])
                for mark in phrase.get("lyric_rendering", {}).get(
                    "original_guidance_marks", []
                )
            }
            annotation = save_annotation(
                parts[1], payload, known_ai_mark_ids=known_ai_mark_ids
            )
            self.send_json({"annotation": annotation}, 201)
            return
        if (
            len(parts) == 3
            and parts[0] == "projects"
            and parts[2] == "guidance"
        ):
            project_directory_for_api(parts[1])
            payload = self.read_json_body()
            state = load_workflow_state(parts[1])
            if state.get("lyric_review", {}).get("status") != "confirmed":
                self.send_json(
                    {
                        "error": (
                            "Lyrics must be explicitly confirmed before "
                            "guidance analysis."
                        )
                    },
                    409,
                )
                return
            if not reserve_guidance_job(parts[1]):
                self.send_json(
                    {
                        "error": (
                            "Guidance analysis is already running for "
                            "this project."
                        ),
                        "project_id": parts[1],
                        "state": "post_review_processing",
                    },
                    409,
                )
                return
            force = bool(payload.get("force", False))
            threading.Thread(
                target=process_guidance,
                args=(parts[1], force),
                daemon=True,
            ).start()
            self.send_json(
                {
                    "project_id": parts[1],
                    "state": "post_review_processing",
                    "experimental": True,
                    "accuracy_validated": False,
                },
                202,
            )
            return
        if parsed.path != "/analyze":
            self.send_json({"error": "Not found"}, 404)
            return
        query = urllib.parse.parse_qs(parsed.query)
        filename = query.get("filename", [self.headers.get("X-Filename", "song.mp3")])[0]
        title = query.get("title", [Path(filename).stem])[0].strip() or Path(filename).stem
        fresh_analysis = query.get("fresh_analysis", ["true"])[0].lower()
        if fresh_analysis not in {"true", "1", "yes"}:
            self.send_json(
                {
                    "error": (
                        "Production uploads currently require Fresh analysis "
                        "mode."
                    )
                },
                400,
            )
            return
        extension = Path(filename).suffix.lower()
        length = int(self.headers.get("Content-Length", "0"))
        if extension not in SUPPORTED_EXTENSIONS:
            self.send_json({"error": f"Unsupported audio type: {extension}"}, 400)
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self.send_json({"error": "Audio must be between 1 byte and 150 MB."}, 400)
            return

        uploaded_bytes = self.rfile.read(length)
        audio_sha256 = hashlib.sha256(uploaded_bytes).hexdigest()
        duplicate_project_ids = matching_audio_projects(audio_sha256)
        project_id = fresh_project_id(filename)
        while (PROJECTS_ROOT / project_id).exists():
            project_id = fresh_project_id(filename)
        UPLOADS_ROOT.mkdir(parents=True, exist_ok=True)
        upload_path = UPLOADS_ROOT / f"{project_id}{extension}"
        upload_path.write_bytes(uploaded_bytes)
        update_job(
            project_id,
            project_id=project_id,
            status="queued",
            step_index=0,
            total_steps=4,
            message="Upload received",
            error=None,
            created_at_utc=utc_now(),
        )
        try:
            prepare_fresh_project(
                project_id,
                upload_path,
                title,
                filename,
                audio_sha256,
                duplicate_project_ids,
            )
        except Exception:
            failed_directory = (PROJECTS_ROOT / project_id).resolve()
            projects_root = PROJECTS_ROOT.resolve()
            if (
                failed_directory.parent == projects_root
                and failed_directory.exists()
            ):
                shutil.rmtree(failed_directory)
            with JOBS_LOCK:
                JOBS.pop(project_id, None)
            raise
        finally:
            upload_path.unlink(missing_ok=True)
        reservation_token = reserve_initial_job(project_id)
        if reservation_token is None:
            self.send_json(
                {
                    "error": (
                        "This analysis is already processing. "
                        "Wait for it to finish before trying again."
                    )
                },
                409,
            )
            return
        threading.Thread(
            target=process_project,
            args=(project_id, reservation_token),
            daemon=True,
        ).start()
        self.send_json(
            {
                "project_id": project_id,
                "status": "queued",
                "state": "core_processing",
                "status_url": f"/projects/{project_id}/status",
                "fresh_analysis": True,
                "previous_project_outputs_reused": False,
                "duplicate_audio_notice": (
                    {
                        "matching_previous_project_ids": (
                            duplicate_project_ids
                        ),
                        "results_reused": False,
                    }
                    if duplicate_project_ids
                    else None
                ),
            },
            202,
        )

    def _do_put_impl(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [
            urllib.parse.unquote(part)
            for part in parsed.path.strip("/").split("/")
            if part
        ]
        if (
            len(parts) == 4
            and parts[0] == "projects"
            and parts[2] == "guidance-annotations"
        ):
            project_directory_for_api(parts[1])
            payload = self.read_json_body()
            analysis = build_aggregate_analysis(parts[1])
            known_ai_mark_ids = {
                str(mark.get("mark_id"))
                for phrase in analysis.get("phrases", [])
                for mark in phrase.get("lyric_rendering", {}).get(
                    "original_guidance_marks", []
                )
            }
            try:
                annotation = save_annotation(
                    parts[1],
                    payload,
                    annotation_id=parts[3],
                    known_ai_mark_ids=known_ai_mark_ids,
                )
            except KeyError:
                self.send_json({"error": "Manual guidance annotation not found"}, 404)
                return
            self.send_json({"annotation": annotation}, 200)
            return
        if not (
            len(parts) == 3
            and parts[0] == "projects"
            and parts[2] == "lyrics"
        ):
            self.send_json({"error": "Not found"}, 404)
            return
        project_id = parts[1]
        project_directory_for_api(project_id)
        payload = self.read_json_body()
        lines = payload.get("lines")
        if not isinstance(lines, list):
            raise ValueError("'lines' must be an array of lyric lines.")
        language = str(payload.get("language") or "en")
        confirmed = bool(payload.get("confirm", False))
        if confirmed:
            automatic = read_json(
                PROJECTS_ROOT
                / project_id
                / "working"
                / "lyrics"
                / "automatic_lyrics.json"
            )
            machine_text = str(
                automatic.get("primary_transcript") or ""
            )
            submitted_text = "\n".join(
                str(line).strip() for line in lines if str(line).strip()
            )
            user_corrected = (
                " ".join(submitted_text.split()).casefold()
                != " ".join(machine_text.split()).casefold()
            )
            result = confirm_lyrics(
                project_id,
                lines,
                language=language,
                confirmation_method="api_explicit_confirmation",
            )
            record_lyrics_source(
                PROJECTS_ROOT / project_id,
                source=(
                    "user_corrected_confirmed"
                    if user_corrected
                    else "machine_transcript_confirmed"
                ),
                machine_generated=True,
                user_corrected=user_corrected,
                confirmed_at_utc=load_workflow_state(project_id).get(
                    "lyric_review", {}
                ).get("confirmed_at_utc"),
            )
            self.send_json(
                {
                    **result,
                    "experimental": True,
                    "accuracy_validated": False,
                },
                200,
            )
        else:
            self.send_json(
                save_lyric_draft(
                    project_id, lines, language=language
                )
            )

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        parts = [
            urllib.parse.unquote(part)
            for part in parsed.path.strip("/").split("/")
            if part
        ]
        if parsed.path == "/health":
            self.send_json({"status": "ok"})
            return
        if parts == ["projects"]:
            self.send_json(list_projects())
            return
        if len(parts) == 3 and parts[0] == "projects" and parts[2] == "status":
            try:
                state = apply_failure_fallback(
                    parts[1],
                    workflow_public_view(load_workflow_state(parts[1])),
                )
                with JOBS_LOCK:
                    live = public_job_view(dict(JOBS.get(parts[1], {})))
                self.send_json({**state, "live_job": live or None})
            except FileNotFoundError:
                self.send_json({"error": "Unknown project"}, 404)
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
            return
        if len(parts) == 3 and parts[0] == "projects" and parts[2] == "lyrics":
            try:
                self.send_json(build_lyrics_payload(parts[1]))
            except FileNotFoundError:
                self.send_json({"error": "Project not found"}, 404)
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
            return
        if len(parts) == 3 and parts[0] == "projects" and parts[2] == "analysis":
            try:
                self.send_json(build_aggregate_analysis(parts[1]))
            except FileNotFoundError:
                self.send_json({"error": "Project not found"}, 404)
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
            return
        if (
            len(parts) == 6
            and parts[0] == "projects"
            and parts[2] == "analysis"
            and parts[3] == "phrases"
            and parts[5] == "evidence"
        ):
            try:
                self.send_json(
                    build_phrase_evidence(parts[1], parts[4])
                )
            except FileNotFoundError:
                self.send_json(
                    {"error": "Project or phrase evidence not found"},
                    404,
                )
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
            except RuntimeError as error:
                self.send_json({"error": str(error)}, 409)
            return
        if len(parts) == 2 and parts[0] == "projects":
            try:
                self.send_json(build_project_result(parts[1]))
            except FileNotFoundError:
                self.send_json({"error": "Project not found"}, 404)
            return
        if len(parts) == 4 and parts[0] == "projects" and parts[2] == "asset":
            query = urllib.parse.parse_qs(parsed.query)
            self.serve_asset(
                parts[1],
                parts[3],
                download=query.get("download") == ["1"],
            )
            return
        self.send_json({"error": "Not found"}, 404)

    def serve_asset(
        self, project_id: str, kind: str, *, download: bool = False
    ) -> None:
        output_name = ASSET_OUTPUTS.get(kind)
        try:
            directory = project_directory_for_api(project_id)
        except (FileNotFoundError, ValueError):
            self.send_json({"error": "Asset not found"}, 404)
            return
        metadata_file = directory / "project.json"
        if not output_name or not metadata_file.exists():
            self.send_json({"error": "Asset not found"}, 404)
            return
        metadata = read_json(metadata_file)
        if kind in {"musicxml", "midi"}:
            workflow_state = load_workflow_state(project_id)
            score_status = workflow_state.get(
                "experimental_analysis", {}
            ).get("stages", {}).get(
                "score_generation", {}
            ).get("status", "pending")
            active, _, _ = active_score_state(
                workflow_state, resolve_output(metadata, "musicxml")
            )
            if not active:
                self.send_json(
                    {
                        "error": (
                            "The lead vocal score is being updated for "
                            "the confirmed lyrics."
                        ),
                        "score_status": score_status,
                    },
                    409,
                )
                return
        path = resolve_output(metadata, output_name)
        if path is None or not path.exists() or PROJECT_ROOT not in path.parents:
            self.send_json({"error": "Asset not found"}, 404)
            return

        file_size = path.stat().st_size
        start, end = 0, file_size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                if match.group(1):
                    start = int(match.group(1))
                if match.group(2):
                    end = min(int(match.group(2)), file_size - 1)
                status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, end - start + 1)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix.lower() in {".musicxml", ".xml"}:
            content_type = "application/vnd.recordare.musicxml+xml"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        disposition = "attachment" if download else "inline"
        filename = (
            learner_download_filename(
                metadata.get("title", project_id),
                "musicxml" if kind == "musicxml" else "mid",
            )
            if download and kind in {"musicxml", "midi"}
            else path.name
        )
        self.send_header(
            "Content-Disposition", f'{disposition}; filename="{filename}"'
        )
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        with path.open("rb") as file:
            file.seek(start)
            remaining = length
            while remaining:
                chunk = file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[Vocalis API] {format % args}")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), VocalisHandler)
    print("Vocalis local API: http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
