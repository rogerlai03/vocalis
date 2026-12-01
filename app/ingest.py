import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_AUDIO = PROJECT_ROOT / "data" / "input" / "sample.mp3"
WORKING_DIRECTORY = PROJECT_ROOT / "data" / "working"

OUTPUT_AUDIO = WORKING_DIRECTORY / "sample.wav"
METADATA_FILE = WORKING_DIRECTORY / "metadata.json"


def run_command(command: list[str]) -> str:
    """Run a command and return its standard output."""

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return result.stdout


def inspect_audio(audio_path: Path) -> dict:
    """Read audio metadata using FFprobe."""

    output = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(audio_path),
        ]
    )

    return json.loads(output)


def main() -> None:
    if not INPUT_AUDIO.exists():
        raise FileNotFoundError(f"Input audio not found: {INPUT_AUDIO}")

    WORKING_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print("Converting audio to standard WAV format...")

    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(INPUT_AUDIO),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(OUTPUT_AUDIO),
        ]
    )

    source_metadata = inspect_audio(INPUT_AUDIO)
    converted_metadata = inspect_audio(OUTPUT_AUDIO)

    metadata = {
        "source_file": INPUT_AUDIO.name,
        "converted_file": OUTPUT_AUDIO.name,
        "source": source_metadata,
        "converted": converted_metadata,
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print(f"Created: {OUTPUT_AUDIO}")
    print(f"Created: {METADATA_FILE}")
    print("Audio ingestion completed successfully.")


if __name__ == "__main__":
    main()