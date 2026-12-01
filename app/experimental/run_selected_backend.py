"""Run a selected experimental backend without replacing production outputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"

NOTE_BACKENDS = {"basic_pitch", "game", "some"}
LYRICS_BACKENDS = {
    "medium.en",
    "large-v3",
    "hearttranscriptor",
    "google_chirp3",
    "azure_fast",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_project(project_id: str) -> tuple[Path, dict[str, Any]]:
    path = PROJECTS_ROOT / project_id / "project.json"
    if not path.exists():
        raise FileNotFoundError(f"Project not found: {path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def save_selection(
    path: Path,
    project: dict[str, Any],
    note_backend: str | None,
    lyrics_backend: str | None,
) -> None:
    settings = project.setdefault("settings", {})
    if note_backend:
        settings["note_transcription_backend"] = note_backend
    if lyrics_backend:
        settings["lyrics_backend"] = lyrics_backend
    project["updated_at_utc"] = utc_now()
    path.write_text(json.dumps(project, indent=2, ensure_ascii=False), encoding="utf-8")


def run(command: list[str]) -> None:
    environment = os.environ.copy()
    environment.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    print(f"Running: {subprocess.list2cmdline(command)}")
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Backend process exited with code {result.returncode}")


def note_command(project_id: str, backend: str) -> list[str]:
    if backend == "basic_pitch":
        return [sys.executable, "-m", "app.transcribe_project_notes", project_id]
    if backend == "game":
        python = PROJECT_ROOT / ".venv-game" / "Scripts" / "python.exe"
        return [str(python), "-m", "app.experimental.game_adapter", project_id]
    raise RuntimeError(
        "SOME is a recognized comparison backend but is not installed because GAME "
        "installed and ran successfully. Install SOME in its own environment before use."
    )


def lyrics_command(project_id: str, backend: str, language: str) -> list[str]:
    if backend in {"medium.en", "large-v3"}:
        python = PROJECT_ROOT / ".venv-whisperx" / "Scripts" / "python.exe"
        return [
            str(python),
            "-m",
            "app.experimental.faster_whisper_benchmark",
            project_id,
            "--model",
            backend,
            "--language",
            language,
        ]
    if backend == "hearttranscriptor":
        python = PROJECT_ROOT / ".venv-heart" / "Scripts" / "python.exe"
        return [
            str(python),
            "-m",
            "app.experimental.hearttranscriptor_adapter",
            project_id,
        ]
    python = PROJECT_ROOT / ".venv-whisperx" / "Scripts" / "python.exe"
    if backend == "google_chirp3":
        return [
            str(python),
            "-m",
            "app.experimental.google_chirp3_benchmark",
            project_id,
            "--language",
            "en-US" if language == "en" else language,
        ]
    return [
        str(python),
        "-m",
        "app.experimental.azure_fast_transcription_benchmark",
        project_id,
        "--locale",
        "en-US" if language == "en" else language,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select and run isolated experimental transcription backends."
    )
    parser.add_argument("project_id")
    parser.add_argument("--note-backend", choices=sorted(NOTE_BACKENDS))
    parser.add_argument("--lyrics-backend", choices=sorted(LYRICS_BACKENDS))
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--save-only",
        action="store_true",
        help="Record selections in project.json without running inference.",
    )
    arguments = parser.parse_args()
    if not arguments.note_backend and not arguments.lyrics_backend:
        parser.error("Select --note-backend and/or --lyrics-backend")

    project_path, project = load_project(arguments.project_id)
    save_selection(
        project_path,
        project,
        arguments.note_backend,
        arguments.lyrics_backend,
    )
    if arguments.save_only:
        print(f"Saved backend selection: {project_path}")
        return

    if arguments.note_backend:
        run(note_command(arguments.project_id, arguments.note_backend))
    if arguments.lyrics_backend:
        run(
            lyrics_command(
                arguments.project_id,
                arguments.lyrics_backend,
                arguments.language,
            )
        )

    print("Experimental backend run completed; production default outputs were unchanged.")


if __name__ == "__main__":
    main()
