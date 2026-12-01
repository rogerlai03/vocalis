from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.model_config import (
    PRODUCTION_TECHNIQUE_CHECKPOINT,
    PRODUCTION_TECHNIQUE_CHECKPOINT_NAME,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROJECTS_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "projects"
)

SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
}


def create_project_id(
    value: str,
) -> str:
    """
    Convert a title or filename into a filesystem-safe project ID.
    """

    normalized = value.strip().lower()

    normalized = re.sub(
        pattern=r"[^a-z0-9]+",
        repl="_",
        string=normalized,
    )

    normalized = normalized.strip("_")

    if not normalized:
        raise ValueError(
            "The project ID cannot be empty."
        )

    return normalized


def relative_to_project_root(
    path: Path,
) -> str:
    """
    Store portable paths inside project metadata.
    """

    try:
        relative_path = path.relative_to(
            PROJECT_ROOT
        )

        return relative_path.as_posix()

    except ValueError:
        return str(path.resolve())


def create_directory_structure(
    project_directory: Path,
) -> dict[str, Path]:
    directories = {
        "input": (
            project_directory
            / "input"
        ),
        "working": (
            project_directory
            / "working"
        ),
        "audio": (
            project_directory
            / "working"
            / "audio"
        ),
        "stems": (
            project_directory
            / "working"
            / "stems"
        ),
        "lyrics": (
            project_directory
            / "working"
            / "lyrics"
        ),
        "analysis": (
            project_directory
            / "working"
            / "analysis"
        ),
        "output": (
            project_directory
            / "output"
        ),
        "scores": (
            project_directory
            / "output"
            / "scores"
        ),
        "reports": (
            project_directory
            / "output"
            / "reports"
        ),
        "json": (
            project_directory
            / "output"
            / "json"
        ),
        "logs": (
            project_directory
            / "logs"
        ),
    }

    for directory in directories.values():
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    return directories


def create_stage_statuses() -> dict[str, dict[str, Any]]:
    stage_names = [
        "ingestion",
        "vocal_separation",
        "music_analysis",
        "note_transcription",
        "automatic_lyrics",
        "lyrics_correction",
        "lyrics_alignment",
        "technique_analysis",
        "score_generation",
        "report_generation",
    ]

    return {
        stage_name: {
            "status": "pending",
            "started_at_utc": None,
            "completed_at_utc": None,
            "error": None,
        }
        for stage_name in stage_names
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a new FYP song-analysis project."
        )
    )

    parser.add_argument(
        "audio_file",
        type=Path,
        help=(
            "Path to the song that will be analysed."
        ),
    )

    parser.add_argument(
        "--project-id",
        type=str,
        default=None,
        help=(
            "Optional project identifier. "
            "The audio filename is used by default."
        ),
    )

    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help=(
            "Optional human-readable song title."
        ),
    )

    arguments = parser.parse_args()

    source_audio = (
        arguments.audio_file
        .expanduser()
        .resolve()
    )

    if not source_audio.exists():
        raise FileNotFoundError(
            f"Audio file not found: {source_audio}"
        )

    if not source_audio.is_file():
        raise ValueError(
            f"Audio path is not a file: {source_audio}"
        )

    extension = (
        source_audio.suffix.lower()
    )

    if extension not in (
        SUPPORTED_AUDIO_EXTENSIONS
    ):
        supported_text = ", ".join(
            sorted(
                SUPPORTED_AUDIO_EXTENSIONS
            )
        )

        raise ValueError(
            f"Unsupported audio extension: "
            f"{extension}\n"
            f"Supported extensions: "
            f"{supported_text}"
        )

    raw_project_id = (
        arguments.project_id
        if arguments.project_id
        else source_audio.stem
    )

    project_id = create_project_id(
        raw_project_id
    )

    project_directory = (
        PROJECTS_DIRECTORY
        / project_id
    )

    if project_directory.exists():
        raise FileExistsError(
            "A project with this ID already exists:\n"
            f"{project_directory}\n"
            "Choose another --project-id."
        )

    directories = (
        create_directory_structure(
            project_directory
        )
    )

    stored_audio = (
        directories["input"]
        / (
            "original"
            + extension
        )
    )

    shutil.copy2(
        source_audio,
        stored_audio,
    )

    title = (
        arguments.title.strip()
        if arguments.title
        else source_audio.stem
    )

    created_at = datetime.now(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )

    project_metadata = {
        "schema_version": 1,
        "project_id": project_id,
        "title": title,
        "created_at_utc": created_at,
        "updated_at_utc": created_at,
        "project_directory": (
            relative_to_project_root(
                project_directory
            )
        ),
        "source_audio": {
            "original_filename": (
                source_audio.name
            ),
            "stored_path": (
                relative_to_project_root(
                    stored_audio
                )
            ),
            "extension": extension,
            "size_bytes": (
                stored_audio.stat().st_size
            ),
        },
        "settings": {
            "fresh_analysis": True,
            "lyrics_language": None,
            "note_transcription_backend": (
                "basic_pitch"
            ),
            "lyrics_backend": (
                "medium.en"
            ),
            "technique_level": (
                "phrase"
            ),
            "technique_checkpoint": (
                PRODUCTION_TECHNIQUE_CHECKPOINT_NAME
            ),
            "technique_checkpoint_path": (
                PRODUCTION_TECHNIQUE_CHECKPOINT
                .relative_to(PROJECT_ROOT)
                .as_posix()
            ),
            "manual_lyrics_correction": (
                True
            ),
        },
        "stages": (
            create_stage_statuses()
        ),
        "outputs": {
            "canonical_audio": None,
            "vocals": None,
            "accompaniment": None,
            "tempo_analysis": None,
            "key_analysis": None,
            "detected_notes": None,
            "automatic_transcript": None,
            "corrected_lyrics": None,
            "word_alignment": None,
            "syllable_alignment": None,
            "technique_analysis": None,
            "melisma_notation": None,
            "musicxml": None,
            "midi": None,
            "pdf_score": None,
            "analysis_report": None,
        },
    }

    metadata_file = (
        project_directory
        / "project.json"
    )

    metadata_file.write_text(
        json.dumps(
            project_metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    corrected_lyrics_file = (
        directories["lyrics"]
        / "corrected_lyrics.txt"
    )

    corrected_lyrics_file.write_text(
        "",
        encoding="utf-8",
    )

    print(
        "Project created successfully."
    )

    print(
        f"Project ID: "
        f"{project_id}"
    )

    print(
        f"Title: "
        f"{title}"
    )

    print(
        f"Audio copied to: "
        f"{stored_audio}"
    )

    print(
        f"Metadata created: "
        f"{metadata_file}"
    )

    print(
        "Corrected-lyrics file created: "
        f"{corrected_lyrics_file}"
    )

    print(
        "\nProject folders:"
    )

    for name, directory in (
        directories.items()
    ):
        print(
            f"  {name:<10} "
            f"{directory}"
        )


if __name__ == "__main__":
    main()
