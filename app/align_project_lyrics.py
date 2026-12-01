from __future__ import annotations

import argparse
import json
import math
import re
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import whisperx
from scipy.signal import resample_poly
from whisperx.audio import SAMPLE_RATE

from app.lyric_text_normalization import (
    display_units,
    matching_spoken_span,
    normalization_record,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_DIRECTORY = PROJECT_ROOT / "data" / "projects"
ALIGNMENT_REVIEW_SCORE_THRESHOLD = 0.50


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


def save_project(metadata_file: Path, metadata: dict[str, Any]) -> None:
    metadata["updated_at_utc"] = utc_now()
    metadata_file.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def resolve_project_path(stored_path: str) -> Path:
    path = Path(stored_path)

    if path.is_absolute():
        return path

    return (PROJECT_ROOT / path).resolve()


def relative_to_project_root(path: Path) -> str:
    resolved = path.resolve()

    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def ensure_stage(metadata: dict[str, Any], stage_name: str) -> dict[str, Any]:
    stages = metadata.setdefault("stages", {})
    return stages.setdefault(
        stage_name,
        {
            "status": "pending",
            "started_at_utc": None,
            "completed_at_utc": None,
            "error": None,
        },
    )


def set_stage_running(metadata: dict[str, Any], stage_name: str) -> None:
    stage = ensure_stage(metadata, stage_name)
    stage["status"] = "running"
    stage["started_at_utc"] = utc_now()
    stage["completed_at_utc"] = None
    stage["error"] = None


def set_stage_completed(metadata: dict[str, Any], stage_name: str) -> None:
    stage = ensure_stage(metadata, stage_name)
    stage["status"] = "completed"
    stage["completed_at_utc"] = utc_now()
    stage["error"] = None


def set_stage_failed(
    metadata: dict[str, Any],
    stage_name: str,
    error_message: str,
) -> None:
    stage = ensure_stage(metadata, stage_name)
    stage["status"] = "failed"
    stage["completed_at_utc"] = utc_now()
    stage["error"] = error_message


def json_converter(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Cannot serialize object of type {type(value).__name__}"
    )


def load_alignment_audio(audio_file: Path) -> np.ndarray:
    """Load canonical PCM WAV without requiring an ffmpeg subprocess."""

    if audio_file.suffix.lower() != ".wav":
        return whisperx.load_audio(str(audio_file))

    with wave.open(str(audio_file), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        source_sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        raw_audio = wav_file.readframes(frame_count)

    dtype_and_scale = {
        1: (np.uint8, 128.0),
        2: (np.int16, 32768.0),
        4: (np.int32, 2147483648.0),
    }

    if sample_width not in dtype_and_scale:
        raise ValueError(
            "Unsupported WAV sample width for direct loading: "
            f"{sample_width} bytes"
        )

    dtype, scale = dtype_and_scale[sample_width]
    audio = np.frombuffer(raw_audio, dtype=dtype).astype(np.float32)

    if sample_width == 1:
        audio = (audio - 128.0) / scale
    else:
        audio /= scale

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if source_sample_rate != SAMPLE_RATE:
        divisor = math.gcd(source_sample_rate, SAMPLE_RATE)
        audio = resample_poly(
            audio,
            SAMPLE_RATE // divisor,
            source_sample_rate // divisor,
        ).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


def extract_words(line: str) -> list[str]:
    return display_units(line)


def normalize_word(value: str) -> str:
    value = value.lower().replace("’", "'")
    return "".join(
        character
        for character in value
        if character.isalnum() or character == "'"
    )


def load_corrected_lyrics(lyrics_file: Path) -> list[str]:
    lines = [
        line.strip()
        for line in lyrics_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not lines:
        raise ValueError(
            f"No corrected lyrics were found in: {lyrics_file}"
        )

    return lines


def collect_aligned_words(aligned_result: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []

    for segment in aligned_result.get("segments", []):
        for word in segment.get("words", []):
            words.append(
                {
                    "word": str(word.get("word", "")).strip(),
                    "start": word.get("start"),
                    "end": word.get("end"),
                    "score": word.get("score"),
                }
            )

    return words


def extract_alignment_words(line: str) -> list[str]:
    """Extract display units while keeping numeric expressions intact."""

    return display_units(line)


def normalize_alignment_word(value: str) -> str:
    value = value.lower().replace("’", "'")
    return "".join(
        character
        for character in value
        if character.isalnum() or character == "'"
    )


def match_alignment_span(
    expected_word: str,
    aligned_words: list[dict[str, Any]],
    start_index: int,
    maximum_span: int = 5,
) -> tuple[dict[str, Any] | None, int]:
    """Match one display lyric unit to one or more spoken alignment words."""

    candidate_words = [
        str(item.get("word", "")).strip() for item in aligned_words
    ]
    span = matching_spoken_span(
        expected_word,
        candidate_words,
        start_index,
        maximum_span,
    )
    if span:
        end_index = start_index + span
        selected = aligned_words[start_index:end_index]
        spoken_text = " ".join(candidate_words[start_index:end_index]).strip()
        scores = [
            float(item["score"])
            for item in selected
            if item.get("score") is not None
        ]
        return (
            {
                "word": spoken_text,
                "start": selected[0].get("start"),
                "end": selected[-1].get("end"),
                "score": sum(scores) / len(scores) if scores else None,
                "matched_word_count": span,
            },
            end_index,
        )
    return None, start_index


def build_structured_alignment(
    lyrics_lines: list[str],
    aligned_words: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    aligned_index = 0
    structured_lines: list[dict[str, Any]] = []
    aligned_count = 0
    unaligned_count = 0
    global_word_number = 1

    for line_number, line_text in enumerate(lyrics_lines, start=1):
        structured_words: list[dict[str, Any]] = []

        for expected_word in extract_alignment_words(line_text):
            matched_word: dict[str, Any] | None = None

            for candidate_index in range(
                aligned_index,
                min(aligned_index + 4, len(aligned_words)),
            ):
                candidate, next_index = match_alignment_span(
                    expected_word,
                    aligned_words,
                    candidate_index,
                )
                if candidate is not None:
                    matched_word = candidate
                    aligned_index = next_index
                    break

            start = matched_word.get("start") if matched_word else None
            end = matched_word.get("end") if matched_word else None
            score = matched_word.get("score") if matched_word else None
            matched_text = (
                str(matched_word.get("word", "")).strip()
                if matched_word
                else None
            )

            if start is not None and end is not None:
                aligned_count += 1
                if (
                    score is not None
                    and float(score) < ALIGNMENT_REVIEW_SCORE_THRESHOLD
                ):
                    match_status = "low_confidence"
                else:
                    match_status = "aligned"
            else:
                unaligned_count += 1
                match_status = "unaligned"

            structured_words.append(
                {
                    "word_id": f"word_{global_word_number:03d}",
                    "text": expected_word,
                    "matched_text": matched_text,
                    "start_s": start,
                    "end_s": end,
                    "score": score,
                    "match_status": match_status,
                    "review_required": match_status != "aligned",
                    "normalization": normalization_record(expected_word),
                }
            )

            global_word_number += 1

        timed_words = [
            word
            for word in structured_words
            if word["start_s"] is not None and word["end_s"] is not None
        ]

        line_start = timed_words[0]["start_s"] if timed_words else None
        line_end = timed_words[-1]["end_s"] if timed_words else None

        structured_lines.append(
            {
                "line_id": f"line_{line_number:02d}",
                "text": line_text,
                "start_s": line_start,
                "end_s": line_end,
                "words": structured_words,
            }
        )

    return structured_lines, aligned_count, unaligned_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Align manually corrected lyrics to a project's separated vocals."
        )
    )

    parser.add_argument(
        "project_id",
        type=str,
        help="ID of the project under data/projects.",
    )

    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="WhisperX language code, such as en or zh.",
    )

    arguments = parser.parse_args()

    project_directory, metadata_file, metadata = load_project(
        arguments.project_id
    )

    alignment_stage = "lyrics_alignment"
    set_stage_running(metadata, alignment_stage)
    save_project(metadata_file, metadata)

    try:
        vocals_path_value = metadata.get("outputs", {}).get("vocals")

        if not vocals_path_value:
            raise RuntimeError(
                "Separated vocals are missing. Run vocal separation first."
            )

        vocals_file = resolve_project_path(vocals_path_value)
        lyrics_file = (
            project_directory
            / "working"
            / "lyrics"
            / "corrected_lyrics.txt"
        )

        if not vocals_file.exists():
            raise FileNotFoundError(f"Vocals file not found: {vocals_file}")

        if not lyrics_file.exists():
            raise FileNotFoundError(
                f"Corrected lyrics file not found: {lyrics_file}"
            )

        lyrics_lines = load_corrected_lyrics(lyrics_file)
        complete_transcript = " ".join(lyrics_lines)

        language = (
            arguments.language
            or metadata.get("settings", {}).get("lyrics_language")
            or "en"
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Project: {metadata['title']}")
        print(f"Vocals: {vocals_file}")
        print(f"Corrected lyric lines: {len(lyrics_lines)}")
        print(f"Language: {language}")
        print(f"Device: {device}")
        print("Loading audio...")

        audio = load_alignment_audio(vocals_file)
        audio_duration = len(audio) / SAMPLE_RATE

        transcript_segments = [
            {
                "start": 0.0,
                "end": audio_duration,
                "text": complete_transcript,
            }
        ]

        print("Loading alignment model...")
        alignment_model, alignment_metadata = whisperx.load_align_model(
            language_code=language,
            device=device,
        )

        print("Aligning corrected lyrics...")
        aligned_result = whisperx.align(
            transcript=transcript_segments,
            model=alignment_model,
            align_model_metadata=alignment_metadata,
            audio=audio,
            device=device,
            interpolate_method="nearest",
            return_char_alignments=True,
            print_progress=True,
        )

        aligned_words = collect_aligned_words(aligned_result)
        structured_lines, aligned_count, unaligned_count = (
            build_structured_alignment(
                lyrics_lines=lyrics_lines,
                aligned_words=aligned_words,
            )
        )
        review_count = sum(
            1
            for line in structured_lines
            for word in line["words"]
            if word["review_required"]
        )
        low_confidence_count = sum(
            1
            for line in structured_lines
            for word in line["words"]
            if word["match_status"] == "low_confidence"
        )
        total_word_count = aligned_count + unaligned_count
        alignment_coverage = (
            aligned_count / total_word_count
            if total_word_count
            else 0.0
        )

        lyrics_directory = project_directory / "working" / "lyrics"
        lyrics_directory.mkdir(parents=True, exist_ok=True)

        output_file = lyrics_directory / "word_alignment.json"

        output_data = {
            "schema_version": 1,
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "audio_file": relative_to_project_root(vocals_file),
            "lyrics_file": relative_to_project_root(lyrics_file),
            "language": language,
            "device": device,
            "audio_duration_s": round(audio_duration, 6),
            "line_count": len(structured_lines),
            "word_count": total_word_count,
            "aligned_word_count": aligned_count,
            "unaligned_word_count": unaligned_count,
            "low_confidence_word_count": low_confidence_count,
            "review_word_count": review_count,
            "alignment_coverage": round(alignment_coverage, 6),
            "review_score_threshold": ALIGNMENT_REVIEW_SCORE_THRESHOLD,
            "lines": structured_lines,
            "raw_whisperx_segments": aligned_result.get("segments", []),
        }

        output_file.write_text(
            json.dumps(
                output_data,
                indent=2,
                ensure_ascii=False,
                default=json_converter,
            ),
            encoding="utf-8",
        )

        outputs = metadata.setdefault("outputs", {})
        outputs["corrected_lyrics"] = relative_to_project_root(lyrics_file)
        outputs["word_alignment"] = relative_to_project_root(output_file)

        metadata.setdefault("settings", {})["lyrics_language"] = language

        set_stage_completed(metadata, "lyrics_correction")
        set_stage_completed(metadata, alignment_stage)
        save_project(metadata_file, metadata)

        print("\nLyrics alignment completed.")
        print(f"Audio duration: {audio_duration:.3f}s")
        print(f"Aligned words: {aligned_count}")
        print(f"Unaligned words: {unaligned_count}")
        print(f"Words requiring review: {review_count}")
        print(f"Alignment coverage: {alignment_coverage:.1%}")
        print(f"Output: {output_file}")

        print("\nAligned lyric lines:")

        for line in structured_lines:
            start = line["start_s"]
            end = line["end_s"]

            if start is None or end is None:
                timing = "unaligned"
            else:
                timing = f"{float(start):.3f}s-{float(end):.3f}s"

            print(f"{line['line_id']} | {timing} | {line['text']}")

    except Exception as error:
        error_message = f"{type(error).__name__}: {error}"
        set_stage_failed(metadata, alignment_stage, error_message)
        save_project(metadata_file, metadata)

        print("\nLyrics alignment failed.")
        print(error_message)
        raise


if __name__ == "__main__":
    main()
