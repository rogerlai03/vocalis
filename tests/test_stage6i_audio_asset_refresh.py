from __future__ import annotations

import json
import shutil
import tempfile
import wave
from pathlib import Path

from app.local_api import build_project_result
from app.project_workflow import PROJECTS_ROOT, load_workflow_state, save_workflow_state


def write_silent_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(44_100)
        audio.writeframes(b"\x00\x00" * 2 * 4_410)


def create_project() -> tuple[Path, str]:
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="stage6i_test_", dir=PROJECTS_ROOT))
    project_id = directory.name
    metadata = {
        "schema_version": 1,
        "project_id": project_id,
        "title": "Stage 6I Test",
        "created_at_utc": "2026-07-21T00:00:00+00:00",
        "updated_at_utc": "2026-07-21T00:00:00+00:00",
        "source_audio": {"original_filename": "fresh.mp3"},
        "settings": {"lyrics_language": "en"},
        "stages": {
            "ingestion": {"status": "pending"},
            "vocal_separation": {"status": "pending"},
        },
        "outputs": {},
    }
    (directory / "project.json").write_text(json.dumps(metadata), encoding="utf-8")
    state = load_workflow_state(project_id, new_project=True)
    state["state"] = "core_processing"
    save_workflow_state(project_id, state)
    return directory, project_id


def update_metadata(directory: Path, update) -> None:
    path = directory / "project.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    update(metadata)
    path.write_text(json.dumps(metadata), encoding="utf-8")


def test_audio_assets_activate_independently_with_stable_versions() -> None:
    directory, project_id = create_project()
    try:
        initial = build_project_result(project_id)
        assert initial["audio_assets"]["original"]["status"] == "preparing"
        assert initial["audio_assets"]["vocals"]["status"] == "preparing"
        assert initial["assets"]["vocals"] == ""

        canonical = directory / "working" / "audio" / "canonical.wav"
        write_silent_wav(canonical)

        def register_original(metadata: dict) -> None:
            metadata["outputs"]["canonical_audio"] = canonical.relative_to(
                Path(__file__).resolve().parents[1]
            ).as_posix()
            metadata["stages"]["ingestion"]["status"] = "completed"

        update_metadata(directory, register_original)
        ingested = build_project_result(project_id)
        original = ingested["audio_assets"]["original"]
        assert original["status"] == "available"
        assert original["version"]
        assert f"v={original['version'].replace(':', '%3A')}" in original["url"]
        assert ingested["audio_assets"]["vocals"]["status"] == "preparing"

        vocals = directory / "working" / "stems" / "vocals.wav"
        accompaniment = directory / "working" / "stems" / "accompaniment.wav"
        write_silent_wav(vocals)
        write_silent_wav(accompaniment)

        def register_stems(metadata: dict) -> None:
            root = Path(__file__).resolve().parents[1]
            metadata["outputs"]["vocals"] = vocals.relative_to(root).as_posix()
            metadata["outputs"]["accompaniment"] = accompaniment.relative_to(root).as_posix()
            metadata["stages"]["vocal_separation"]["status"] = "completed"

        update_metadata(directory, register_stems)
        separated = build_project_result(project_id)
        assert separated["audio_assets"]["vocals"]["status"] == "available"
        assert separated["audio_assets"]["accompaniment"]["status"] == "available"
        assert separated["assets"]["vocals"] == separated["audio_assets"]["vocals"]["url"]
        assert separated["assets"]["accompaniment"] == separated["audio_assets"]["accompaniment"]["url"]
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_completed_but_missing_audio_is_a_persistent_failure() -> None:
    directory, project_id = create_project()
    try:
        missing = directory / "working" / "stems" / "vocals.wav"

        def register_missing(metadata: dict) -> None:
            metadata["outputs"]["vocals"] = missing.relative_to(
                Path(__file__).resolve().parents[1]
            ).as_posix()
            metadata["stages"]["vocal_separation"]["status"] = "completed"

        update_metadata(directory, register_missing)
        result = build_project_result(project_id)
        assert result["audio_assets"]["vocals"] == {
            "status": "failed",
            "url": "",
            "version": None,
        }
    finally:
        shutil.rmtree(directory, ignore_errors=True)
