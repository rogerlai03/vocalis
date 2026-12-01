from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_DIRECTORY = PROJECT_ROOT / "data" / "projects"

MODEL_NAME = "htdemucs"
STEM_NAME = "vocals"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_project(project_id: str) -> tuple[Path, Path, dict[str, Any]]:
    project_directory = PROJECTS_DIRECTORY / project_id
    metadata_file = project_directory / "project.json"

    if not project_directory.exists():
        raise FileNotFoundError(
            f"Project directory not found: {project_directory}"
        )

    if not metadata_file.exists():
        raise FileNotFoundError(
            f"Project metadata not found: {metadata_file}"
        )

    metadata = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )

    return project_directory, metadata_file, metadata


def save_project(
    metadata_file: Path,
    metadata: dict[str, Any],
) -> None:
    metadata["updated_at_utc"] = utc_now()

    metadata_file.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def resolve_project_path(stored_path: str) -> Path:
    path = Path(stored_path)

    if path.is_absolute():
        return path

    return (PROJECT_ROOT / path).resolve()


def relative_to_project_root(path: Path) -> str:
    resolved_path = path.resolve()

    try:
        return resolved_path.relative_to(
            PROJECT_ROOT
        ).as_posix()

    except ValueError:
        return str(resolved_path)


def set_stage_running(
    metadata: dict[str, Any],
    stage_name: str,
) -> None:
    stage = metadata["stages"][stage_name]
    stage["status"] = "running"
    stage["started_at_utc"] = utc_now()
    stage["completed_at_utc"] = None
    stage["error"] = None


def set_stage_completed(
    metadata: dict[str, Any],
    stage_name: str,
) -> None:
    stage = metadata["stages"][stage_name]
    stage["status"] = "completed"
    stage["completed_at_utc"] = utc_now()
    stage["error"] = None


def set_stage_failed(
    metadata: dict[str, Any],
    stage_name: str,
    error_message: str,
) -> None:
    stage = metadata["stages"][stage_name]
    stage["status"] = "failed"
    stage["completed_at_utc"] = utc_now()
    stage["error"] = error_message


def require_executable(name: str) -> str:
    executable_path = shutil.which(name)

    if executable_path is None:
        raise RuntimeError(
            f"{name} was not found in the active environment."
        )

    return executable_path


def run_command(
    command: list[str],
    log_file: Path,
) -> None:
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
        file.write("\n=== Vocal separation ===\n")
        file.write("Command:\n")
        file.write(subprocess.list2cmdline(command))
        file.write("\n\nStandard output:\n")
        file.write(result.stdout)
        file.write("\n\nStandard error:\n")
        file.write(result.stderr)
        file.write("\n")

    if result.returncode != 0:
        raise RuntimeError(
            "Demucs separation failed with "
            f"exit code {result.returncode}. "
            f"See log: {log_file}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Separate project audio into vocals and accompaniment."
        )
    )

    parser.add_argument(
        "project_id",
        type=str,
        help="Project ID under data/projects.",
    )

    arguments = parser.parse_args()

    (
        project_directory,
        metadata_file,
        metadata,
    ) = load_project(arguments.project_id)

    stage_name = "vocal_separation"

    ingestion_status = metadata["stages"]["ingestion"]["status"]

    if ingestion_status != "completed":
        raise RuntimeError(
            "The ingestion stage must be completed before "
            "vocal separation."
        )

    canonical_audio_value = metadata["outputs"].get(
        "canonical_audio"
    )

    if not canonical_audio_value:
        raise RuntimeError(
            "project.json does not contain outputs.canonical_audio."
        )

    canonical_audio = resolve_project_path(
        canonical_audio_value
    )

    if not canonical_audio.exists():
        raise FileNotFoundError(
            f"Canonical audio not found: {canonical_audio}"
        )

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
        / "vocal_separation.log"
    )

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_file.write_text(
        (
            "Project vocal-separation log\n"
            f"Project ID: {arguments.project_id}\n"
            f"Started: {utc_now()}\n"
        ),
        encoding="utf-8",
    )

    try:
        stems_directory = (
            project_directory
            / "working"
            / "stems"
        )

        temporary_directory = (
            stems_directory
            / "_demucs"
        )

        if temporary_directory.exists():
            shutil.rmtree(
                temporary_directory
            )

        temporary_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"Project: {metadata['title']}"
        )

        print(
            f"Canonical audio: {canonical_audio}"
        )

        print(
            f"Model: {MODEL_NAME}"
        )

        print(
            "Separating vocals and accompaniment..."
        )

        command = [
            sys.executable,
            "-m",
            "demucs_infer",
            "--two-stems",
            STEM_NAME,
            "-n",
            MODEL_NAME,
            "-o",
            str(temporary_directory),
            str(canonical_audio),
        ]

        run_command(
            command=command,
            log_file=log_file,
        )

        generated_directory = (
            temporary_directory
            / MODEL_NAME
            / canonical_audio.stem
        )

        generated_vocals = (
            generated_directory
            / "vocals.wav"
        )

        generated_accompaniment = (
            generated_directory
            / "no_vocals.wav"
        )

        if not generated_vocals.exists():
            raise FileNotFoundError(
                "Demucs did not create the expected vocals file: "
                f"{generated_vocals}"
            )

        if not generated_accompaniment.exists():
            raise FileNotFoundError(
                "Demucs did not create the expected accompaniment file: "
                f"{generated_accompaniment}"
            )

        final_vocals = (
            stems_directory
            / "vocals.wav"
        )

        final_accompaniment = (
            stems_directory
            / "accompaniment.wav"
        )

        shutil.copy2(
            generated_vocals,
            final_vocals,
        )

        shutil.copy2(
            generated_accompaniment,
            final_accompaniment,
        )

        separation_metadata_file = (
            stems_directory
            / "separation_metadata.json"
        )

        separation_metadata = {
            "schema_version": 1,
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "model": MODEL_NAME,
            "mode": "two_stems_vocals",
            "source_audio": relative_to_project_root(
                canonical_audio
            ),
            "vocals": relative_to_project_root(
                final_vocals
            ),
            "accompaniment": relative_to_project_root(
                final_accompaniment
            ),
            "vocals_size_bytes": final_vocals.stat().st_size,
            "accompaniment_size_bytes": (
                final_accompaniment.stat().st_size
            ),
        }

        separation_metadata_file.write_text(
            json.dumps(
                separation_metadata,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        metadata["outputs"]["vocals"] = (
            relative_to_project_root(
                final_vocals
            )
        )

        metadata["outputs"]["accompaniment"] = (
            relative_to_project_root(
                final_accompaniment
            )
        )

        metadata["outputs"]["separation_metadata"] = (
            relative_to_project_root(
                separation_metadata_file
            )
        )

        set_stage_completed(
            metadata,
            stage_name,
        )

        save_project(
            metadata_file,
            metadata,
        )

        shutil.rmtree(
            temporary_directory,
            ignore_errors=True,
        )

        print(
            "\nVocal separation completed."
        )

        print(
            f"Vocals: {final_vocals}"
        )

        print(
            f"Accompaniment: {final_accompaniment}"
        )

        print(
            f"Metadata: {separation_metadata_file}"
        )

        print(
            f"Log file: {log_file}"
        )

    except Exception as error:
        error_message = (
            f"{type(error).__name__}: {error}"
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
            "\nVocal separation failed."
        )

        print(
            error_message
        )

        raise


if __name__ == "__main__":
    main()
