from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROJECTS_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "projects"
)

TARGET_SAMPLE_RATE = 44100
TARGET_CHANNELS = 2
TARGET_CODEC = "pcm_s16le"


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


def load_project(
    project_id: str,
) -> tuple[Path, Path, dict[str, Any]]:
    project_directory = (
        PROJECTS_DIRECTORY
        / project_id
    )

    metadata_file = (
        project_directory
        / "project.json"
    )

    if not project_directory.exists():
        raise FileNotFoundError(
            "Project directory not found: "
            f"{project_directory}"
        )

    if not metadata_file.exists():
        raise FileNotFoundError(
            "Project metadata not found: "
            f"{metadata_file}"
        )

    metadata = json.loads(
        metadata_file.read_text(
            encoding="utf-8"
        )
    )

    return (
        project_directory,
        metadata_file,
        metadata,
    )


def save_project(
    metadata_file: Path,
    metadata: dict[str, Any],
) -> None:
    metadata["updated_at_utc"] = (
        utc_now()
    )

    metadata_file.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def resolve_project_path(
    stored_path: str,
) -> Path:
    path = Path(
        stored_path
    )

    if path.is_absolute():
        return path

    return (
        PROJECT_ROOT
        / path
    ).resolve()


def relative_to_project_root(
    path: Path,
) -> str:
    resolved_path = path.resolve()

    try:
        return resolved_path.relative_to(
            PROJECT_ROOT
        ).as_posix()

    except ValueError:
        return str(
            resolved_path
        )


def set_stage_running(
    metadata: dict[str, Any],
    stage_name: str,
) -> None:
    stage = metadata[
        "stages"
    ][stage_name]

    stage["status"] = "running"
    stage["started_at_utc"] = (
        utc_now()
    )
    stage["completed_at_utc"] = None
    stage["error"] = None


def set_stage_completed(
    metadata: dict[str, Any],
    stage_name: str,
) -> None:
    stage = metadata[
        "stages"
    ][stage_name]

    stage["status"] = "completed"
    stage["completed_at_utc"] = (
        utc_now()
    )
    stage["error"] = None


def set_stage_failed(
    metadata: dict[str, Any],
    stage_name: str,
    error_message: str,
) -> None:
    stage = metadata[
        "stages"
    ][stage_name]

    stage["status"] = "failed"
    stage["completed_at_utc"] = (
        utc_now()
    )
    stage["error"] = error_message


def require_executable(
    executable_name: str,
) -> str:
    executable_path = shutil.which(
        executable_name
    )

    if executable_path is None:
        raise RuntimeError(
            f"{executable_name} was not found "
            "in the system PATH."
        )

    return executable_path


def run_command(
    command: list[str],
    log_file: Path,
    description: str,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    with log_file.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            f"\n=== {description} ===\n"
        )

        file.write(
            "Command:\n"
        )

        file.write(
            subprocess.list2cmdline(
                command
            )
        )

        file.write(
            "\n\nStandard output:\n"
        )

        file.write(
            result.stdout
        )

        file.write(
            "\n\nStandard error:\n"
        )

        file.write(
            result.stderr
        )

        file.write(
            "\n"
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"{description} failed with "
            f"exit code {result.returncode}. "
            f"See log: {log_file}"
        )

    return result


def safe_float(
    value: Any,
) -> float | None:
    if value is None:
        return None

    try:
        return float(
            value
        )

    except (
        TypeError,
        ValueError,
    ):
        return None


def safe_int(
    value: Any,
) -> int | None:
    if value is None:
        return None

    try:
        return int(
            value
        )

    except (
        TypeError,
        ValueError,
    ):
        return None


def probe_audio(
    audio_file: Path,
    ffprobe_path: str,
    log_file: Path,
) -> dict[str, Any]:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        (
            "format=filename,format_name,"
            "duration,size,bit_rate:"
            "stream=index,codec_name,codec_type,"
            "sample_rate,channels,channel_layout"
        ),
        "-of",
        "json",
        str(audio_file),
    ]

    result = run_command(
        command=command,
        log_file=log_file,
        description=(
            f"Probe {audio_file.name}"
        ),
    )

    probe_data = json.loads(
        result.stdout
    )

    audio_stream = None

    for stream in probe_data.get(
        "streams",
        [],
    ):
        if (
            stream.get(
                "codec_type"
            )
            == "audio"
        ):
            audio_stream = stream
            break

    if audio_stream is None:
        raise RuntimeError(
            "No audio stream was found in: "
            f"{audio_file}"
        )

    format_data = probe_data.get(
        "format",
        {},
    )

    return {
        "path": (
            relative_to_project_root(
                audio_file
            )
        ),
        "filename": (
            audio_file.name
        ),
        "format_name": (
            format_data.get(
                "format_name"
            )
        ),
        "codec_name": (
            audio_stream.get(
                "codec_name"
            )
        ),
        "duration_s": safe_float(
            format_data.get(
                "duration"
            )
        ),
        "size_bytes": safe_int(
            format_data.get(
                "size"
            )
        ),
        "bit_rate": safe_int(
            format_data.get(
                "bit_rate"
            )
        ),
        "sample_rate": safe_int(
            audio_stream.get(
                "sample_rate"
            )
        ),
        "channels": safe_int(
            audio_stream.get(
                "channels"
            )
        ),
        "channel_layout": (
            audio_stream.get(
                "channel_layout"
            )
        ),
    }


def convert_to_canonical_audio(
    source_audio: Path,
    canonical_audio: Path,
    ffmpeg_path: str,
    log_file: Path,
) -> None:
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(source_audio),
        "-map_metadata",
        "-1",
        "-vn",
        "-acodec",
        TARGET_CODEC,
        "-ar",
        str(
            TARGET_SAMPLE_RATE
        ),
        "-ac",
        str(
            TARGET_CHANNELS
        ),
        str(canonical_audio),
    ]

    run_command(
        command=command,
        log_file=log_file,
        description=(
            "Canonical audio conversion"
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a project song into the "
            "canonical WAV format used by the pipeline."
        )
    )

    parser.add_argument(
        "project_id",
        type=str,
        help=(
            "ID of the project under "
            "data/projects."
        ),
    )

    arguments = parser.parse_args()

    (
        project_directory,
        metadata_file,
        metadata,
    ) = load_project(
        arguments.project_id
    )

    stage_name = "ingestion"

    set_stage_running(
        metadata,
        stage_name,
    )

    save_project(
        metadata_file,
        metadata,
    )

    log_file = (
        project_directory
        / "logs"
        / "ingestion.log"
    )

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_file.write_text(
        (
            "Project audio ingestion log\n"
            f"Project ID: "
            f"{arguments.project_id}\n"
            f"Started: {utc_now()}\n"
        ),
        encoding="utf-8",
    )

    try:
        ffmpeg_path = require_executable(
            "ffmpeg"
        )

        ffprobe_path = require_executable(
            "ffprobe"
        )

        stored_path = metadata[
            "source_audio"
        ][
            "stored_path"
        ]

        source_audio = (
            resolve_project_path(
                stored_path
            )
        )

        if not source_audio.exists():
            raise FileNotFoundError(
                "Stored source audio was not found: "
                f"{source_audio}"
            )

        audio_directory = (
            project_directory
            / "working"
            / "audio"
        )

        audio_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        canonical_audio = (
            audio_directory
            / "canonical.wav"
        )

        audio_metadata_file = (
            audio_directory
            / "audio_metadata.json"
        )

        print(
            f"Project: "
            f"{metadata['title']}"
        )

        print(
            f"Source audio: "
            f"{source_audio}"
        )

        print(
            "Converting to canonical audio..."
        )

        source_metadata = probe_audio(
            audio_file=source_audio,
            ffprobe_path=ffprobe_path,
            log_file=log_file,
        )

        convert_to_canonical_audio(
            source_audio=source_audio,
            canonical_audio=canonical_audio,
            ffmpeg_path=ffmpeg_path,
            log_file=log_file,
        )

        canonical_metadata = probe_audio(
            audio_file=canonical_audio,
            ffprobe_path=ffprobe_path,
            log_file=log_file,
        )

        audio_metadata = {
            "schema_version": 1,
            "project_id": (
                metadata[
                    "project_id"
                ]
            ),
            "created_at_utc": (
                utc_now()
            ),
            "source": source_metadata,
            "canonical": (
                canonical_metadata
            ),
            "conversion_settings": {
                "sample_rate": (
                    TARGET_SAMPLE_RATE
                ),
                "channels": (
                    TARGET_CHANNELS
                ),
                "codec": (
                    TARGET_CODEC
                ),
                "sample_format": (
                    "signed 16-bit PCM"
                ),
            },
        }

        audio_metadata_file.write_text(
            json.dumps(
                audio_metadata,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        metadata["outputs"][
            "canonical_audio"
        ] = relative_to_project_root(
            canonical_audio
        )

        metadata["outputs"][
            "audio_metadata"
        ] = relative_to_project_root(
            audio_metadata_file
        )

        set_stage_completed(
            metadata,
            stage_name,
        )

        save_project(
            metadata_file,
            metadata,
        )

        duration = canonical_metadata.get(
            "duration_s"
        )

        sample_rate = canonical_metadata.get(
            "sample_rate"
        )

        channels = canonical_metadata.get(
            "channels"
        )

        print(
            "\nIngestion completed."
        )

        print(
            f"Canonical audio: "
            f"{canonical_audio}"
        )

        print(
            f"Duration: "
            f"{duration:.3f}s"
            if duration is not None
            else "Duration: unknown"
        )

        print(
            f"Sample rate: "
            f"{sample_rate} Hz"
        )

        print(
            f"Channels: "
            f"{channels}"
        )

        print(
            f"Audio metadata: "
            f"{audio_metadata_file}"
        )

        print(
            f"Log file: "
            f"{log_file}"
        )

    except Exception as error:
        error_message = (
            f"{type(error).__name__}: "
            f"{error}"
        )

        set_stage_failed(
            metadata,
            stage_name,
            error_message,
        )

        save_project(
            metadata_file,
            metadata,
        )

        print(
            "\nIngestion failed."
        )

        print(
            error_message
        )

        raise


if __name__ == "__main__":
    main()