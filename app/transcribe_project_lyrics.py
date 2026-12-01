from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.lyric_text_normalization import (
    analysis_tokens,
    comparison_variants,
)
from app.lyric_hallucination_filter import (
    build_acoustic_context,
    filter_primary_candidate,
    load_filter_config,
)
from faster_whisper import WhisperModel

from app.align_project_lyrics import (
    load_alignment_audio,
    load_project,
    relative_to_project_root,
    resolve_project_path,
    save_project,
    set_stage_completed,
    set_stage_failed,
    set_stage_running,
    utc_now,
)


os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_MODEL = "medium.en"
LOW_CONFIDENCE_WORD_THRESHOLD = 0.70
ACTIVITY_GAP_SECONDS = 1.0
ACTIVITY_MARGIN_SECONDS = 0.4
DEFAULT_PROMPT = (
    "Song lyrics. Preserve repeated lines, contractions, names, "
    "and vocal interjections exactly as sung."
)


def normalize_tokens(text: str) -> list[str]:
    return analysis_tokens(text)


def _token_sequence_agreement(first: list[str], second: list[str]) -> float:
    if not first and not second:
        return 1.0

    if not first or not second:
        return 0.0

    lengths = [[0] * (len(second) + 1) for _ in range(len(first) + 1)]

    for first_index in range(len(first) - 1, -1, -1):
        for second_index in range(len(second) - 1, -1, -1):
            if first[first_index] == second[second_index]:
                lengths[first_index][second_index] = (
                    1 + lengths[first_index + 1][second_index + 1]
                )
            else:
                lengths[first_index][second_index] = max(
                    lengths[first_index + 1][second_index],
                    lengths[first_index][second_index + 1],
                )

    common_count = lengths[0][0]
    return 2.0 * common_count / (len(first) + len(second))


def token_agreement(first_text: str, second_text: str) -> float:
    first_variants = comparison_variants(first_text) or [""]
    second_variants = comparison_variants(second_text) or [""]
    return max(
        _token_sequence_agreement(
            first_variant.split(),
            second_variant.split(),
        )
        for first_variant in first_variants
        for second_variant in second_variants
    )


def calculate_word_error_rate(
    reference_text: str,
    hypothesis_text: str,
) -> dict[str, Any]:
    """Calculate an optional post-hoc WER without changing the draft."""

    reference = normalize_tokens(reference_text)
    hypothesis = normalize_tokens(hypothesis_text)
    distances = [
        list(range(len(hypothesis) + 1))
    ] + [
        [reference_index] + [0] * len(hypothesis)
        for reference_index in range(1, len(reference) + 1)
    ]

    for reference_index in range(1, len(reference) + 1):
        for hypothesis_index in range(1, len(hypothesis) + 1):
            substitution_cost = (
                0
                if reference[reference_index - 1]
                == hypothesis[hypothesis_index - 1]
                else 1
            )
            distances[reference_index][hypothesis_index] = min(
                distances[reference_index - 1][hypothesis_index] + 1,
                distances[reference_index][hypothesis_index - 1] + 1,
                distances[reference_index - 1][hypothesis_index - 1]
                + substitution_cost,
            )

    edit_distance = distances[-1][-1]
    wer = (
        edit_distance / len(reference)
        if reference
        else None
    )
    return {
        "reference_word_count": len(reference),
        "hypothesis_word_count": len(hypothesis),
        "edit_distance": edit_distance,
        "word_error_rate": wer,
    }


def load_note_activity_intervals(
    metadata: dict[str, Any],
    audio_duration_s: float,
) -> list[tuple[float, float]]:
    """Build phrase-like activity regions from detected vocal notes."""

    notes_value = metadata.get("outputs", {}).get("detected_notes")

    if not notes_value:
        return [(0.0, audio_duration_s)]

    notes_file = resolve_project_path(notes_value)

    if not notes_file.exists():
        return [(0.0, audio_duration_s)]

    note_intervals: list[tuple[float, float]] = []

    with notes_file.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            start = float(row["start_time_s"])
            end = float(row["end_time_s"])

            if end > start:
                note_intervals.append((start, end))

    if not note_intervals:
        return [(0.0, audio_duration_s)]

    grouped: list[tuple[float, float]] = []
    group_start, group_end = note_intervals[0]

    for start, end in note_intervals[1:]:
        if start - group_end > ACTIVITY_GAP_SECONDS:
            grouped.append((group_start, group_end))
            group_start, group_end = start, end
        else:
            group_end = max(group_end, end)

    grouped.append((group_start, group_end))

    expanded = [
        (
            max(0.0, start - ACTIVITY_MARGIN_SECONDS),
            min(audio_duration_s, end + ACTIVITY_MARGIN_SECONDS),
        )
        for start, end in grouped
    ]
    return expanded


def load_note_intervals(metadata: dict[str, Any]) -> list[tuple[float, float]]:
    """Load unexpanded vocal-note intervals for acoustic support checks."""

    notes_value = metadata.get("outputs", {}).get("detected_notes")
    if not notes_value:
        return []
    notes_file = resolve_project_path(notes_value)
    if not notes_file.exists():
        return []
    intervals: list[tuple[float, float]] = []
    with notes_file.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            start = float(row["start_time_s"])
            end = float(row["end_time_s"])
            if end > start:
                intervals.append((start, end))
    return intervals


def candidate_quality(candidate: dict[str, Any]) -> float:
    segments = candidate["segments"]

    if not segments:
        return float("-inf")

    weights = [
        max(1.0, float(segment["end_s"]) - float(segment["start_s"]))
        for segment in segments
    ]
    total_weight = sum(weights)
    average_log_probability = sum(
        float(segment["average_log_probability"]) * weight
        for segment, weight in zip(segments, weights)
    ) / total_weight
    average_no_speech = sum(
        float(segment["no_speech_probability"]) * weight
        for segment, weight in zip(segments, weights)
    ) / total_weight
    compression_penalty = sum(
        max(0.0, float(segment["compression_ratio"]) - 2.4) * weight
        for segment, weight in zip(segments, weights)
    ) / total_weight

    return average_log_probability - 0.5 * average_no_speech - compression_penalty


def transcribe_candidate(
    model: WhisperModel,
    audio: np.ndarray,
    source_name: str,
    source_path: Path,
    language: str | None,
    initial_prompt: str,
    beam_size: int,
    activity_intervals: list[tuple[float, float]],
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    transcript_parts: list[str] = []
    clip_timestamps = [
        timestamp
        for start, end in activity_intervals
        if end - start >= 0.1
        for timestamp in (start, end)
    ]
    segment_iterator, information = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=beam_size,
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        without_timestamps=False,
        word_timestamps=True,
        vad_filter=False,
        clip_timestamps=clip_timestamps,
        chunk_length=30,
        log_prob_threshold=-2.0,
        no_speech_threshold=0.85,
        hallucination_silence_threshold=2.0,
    )

    for segment_index, segment in enumerate(segment_iterator, start=1):
        text = segment.text.strip()

        if not text:
            continue

        transcript_parts.append(text)
        words = []

        for word in segment.words or []:
            words.append(
                {
                    "text": word.word.strip(),
                    "start_s": float(word.start),
                    "end_s": float(word.end),
                    "probability": float(word.probability),
                }
            )

        activity_interval = next(
            (
                (start, end)
                for start, end in activity_intervals
                if start - 0.01 <= float(segment.start) <= end + 0.01
            ),
            (None, None),
        )
        segments.append(
            {
                "segment_id": f"raw_{source_name}_{segment_index:04d}",
                "activity_start_s": activity_interval[0],
                "activity_end_s": activity_interval[1],
                "start_s": float(segment.start),
                "end_s": float(segment.end),
                "text": text,
                "average_log_probability": float(segment.avg_logprob),
                "no_speech_probability": float(segment.no_speech_prob),
                "compression_ratio": float(segment.compression_ratio),
                "words": words,
            }
        )

    transcript = "\n".join(transcript_parts).strip()
    low_confidence_words = [
        word
        for segment in segments
        for word in segment["words"]
        if float(word["probability"]) < LOW_CONFIDENCE_WORD_THRESHOLD
    ]
    candidate = {
        "source": source_name,
        "audio_file": relative_to_project_root(source_path),
        "detected_language": information.language,
        "language_probability": float(information.language_probability),
        "duration_s": len(audio) / 16000.0,
        "activity_intervals": [
            {"start_s": start, "end_s": end}
            for start, end in activity_intervals
        ],
        "transcript": transcript,
        "word_count": len(normalize_tokens(transcript)),
        "low_confidence_word_count": len(low_confidence_words),
        "low_confidence_words": low_confidence_words,
        "word_review_threshold": LOW_CONFIDENCE_WORD_THRESHOLD,
        "segments": segments,
    }
    candidate["quality_score"] = candidate_quality(candidate)
    return candidate


def select_primary_candidate(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    usable = [candidate for candidate in candidates if candidate["transcript"]]

    if not usable:
        raise RuntimeError("No lyric candidate contained transcribed text.")

    return max(usable, key=candidate_quality)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create uncertainty-aware automatic lyric drafts from both "
            "the isolated vocal and original mix."
        )
    )
    parser.add_argument("project_id")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language", default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="Faster-Whisper compute type; defaults to float16 on CUDA.",
    )
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--initial-prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--sources",
        choices=("both", "vocals", "mix"),
        default="both",
    )
    arguments = parser.parse_args()

    project_directory, metadata_file, metadata = load_project(
        arguments.project_id
    )
    stage_name = "automatic_lyrics"
    set_stage_running(metadata, stage_name)
    save_project(metadata_file, metadata)

    try:
        outputs = metadata.setdefault("outputs", {})
        source_paths: list[tuple[str, Path]] = []

        if arguments.sources in ("both", "vocals"):
            vocals_value = outputs.get("vocals")

            if not vocals_value:
                raise RuntimeError(
                    "Separated vocals are missing. Run vocal separation first."
                )

            source_paths.append(("vocals", resolve_project_path(vocals_value)))

        if arguments.sources in ("both", "mix"):
            mix_value = outputs.get("canonical_audio")

            if not mix_value:
                raise RuntimeError(
                    "Canonical mix is missing. Run project ingestion first."
                )

            source_paths.append(("mix", resolve_project_path(mix_value)))

        if arguments.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = arguments.device
        compute_type = arguments.compute_type or (
            "float16" if device == "cuda" else "int8"
        )

        print(f"Project: {metadata['title']}")
        print(f"Model: {arguments.model}")
        print(f"Device: {device} ({compute_type})")
        print("Voice-activity filter: disabled for singing")
        print("Loading transcription model...")

        model = WhisperModel(
            arguments.model,
            device=device,
            compute_type=compute_type,
        )

        candidates: list[dict[str, Any]] = []

        reference_audio = load_alignment_audio(source_paths[0][1])
        audio_duration_s = len(reference_audio) / 16000.0
        activity_intervals = load_note_activity_intervals(
            metadata,
            audio_duration_s,
        )
        print(f"Vocal-active regions: {len(activity_intervals)}")

        for source_name, source_path in source_paths:
            if not source_path.exists():
                raise FileNotFoundError(f"Audio file not found: {source_path}")

            print(f"Transcribing {source_name}: {source_path.name}")
            audio = load_alignment_audio(source_path)
            candidate = transcribe_candidate(
                model=model,
                audio=audio,
                source_name=source_name,
                source_path=source_path,
                language=arguments.language,
                initial_prompt=arguments.initial_prompt,
                beam_size=arguments.beam_size,
                activity_intervals=activity_intervals,
            )
            candidates.append(candidate)
            print(
                f"  Words: {candidate['word_count']} | "
                f"Quality: {candidate['quality_score']:.3f}"
            )

        primary = select_primary_candidate(candidates)
        agreement = (
            token_agreement(
                candidates[0]["transcript"],
                candidates[1]["transcript"],
            )
            if len(candidates) == 2
            else None
        )

        corrected_lyrics_file = (
            project_directory
            / "working"
            / "lyrics"
            / "corrected_lyrics.txt"
        )
        corrected_lyrics = (
            corrected_lyrics_file.read_text(encoding="utf-8").strip()
            if corrected_lyrics_file.exists()
            else ""
        )
        lyrics_directory = project_directory / "working" / "lyrics"
        lyrics_directory.mkdir(parents=True, exist_ok=True)
        draft_file = lyrics_directory / "automatic_lyrics_draft.txt"
        output_file = lyrics_directory / "automatic_lyrics.json"

        raw_file = lyrics_directory / "automatic_lyrics_raw.json"
        filter_file = lyrics_directory / "lyric_hallucination_filter_v1.json"
        filter_config = load_filter_config()
        raw_result = {
            "schema_version": 1,
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "model": arguments.model,
            "device": device,
            "compute_type": compute_type,
            "beam_size": arguments.beam_size,
            "primary_source": primary["source"],
            "primary_transcript": primary["transcript"],
            "candidates": candidates,
        }
        raw_file.write_text(
            json.dumps(raw_result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        vocal_path = next(
            (path for source, path in source_paths if source == "vocals"),
            source_paths[0][1],
        )
        vocal_audio = load_alignment_audio(vocal_path)
        acoustic_context = build_acoustic_context(
            vocal_audio,
            16000,
            load_note_intervals(metadata),
            filter_config,
        )
        filtered_candidates: list[dict[str, Any]] = []
        filter_decisions: list[dict[str, Any]] = []
        for candidate in candidates:
            filtered_candidate, decisions = filter_primary_candidate(
                candidate,
                candidates=candidates,
                acoustic_context=acoustic_context,
                config=filter_config,
            )
            filtered_candidates.append(filtered_candidate)
            filter_decisions.extend(
                {"source": candidate["source"], **decision}
                for decision in decisions
            )
        filtered_primary = select_primary_candidate(filtered_candidates)
        state_counts = {
            state: sum(
                decision["state"] == state
                for decision in filter_decisions
            )
            for state in ("accepted", "needs_review", "rejected_non_lyric")
        }
        primary_state_counts = {
            state: sum(
                decision["state"] == state
                and decision["source"] == filtered_primary["source"]
                for decision in filter_decisions
            )
            for state in ("accepted", "needs_review", "rejected_non_lyric")
        }
        reference_evaluation = (
            calculate_word_error_rate(
                corrected_lyrics,
                filtered_primary["transcript"],
            )
            if corrected_lyrics
            else None
        )
        filter_result = {
            "schema_version": 1,
            "filter_version": filter_config["filter_version"],
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "audio_source": relative_to_project_root(vocal_path),
            "raw_transcript": relative_to_project_root(raw_file),
            "reviewable_transcript": relative_to_project_root(output_file),
            "threshold_configuration": relative_to_project_root(
                Path(__file__).resolve().parent
                / "config"
                / "lyric_hallucination_filter_v1.json"
            ),
            "state_counts": state_counts,
            "primary_source": filtered_primary["source"],
            "primary_state_counts": primary_state_counts,
            "segments": filter_decisions,
        }
        filter_file.write_text(
            json.dumps(filter_result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        draft_file.write_text(
            filtered_primary["transcript"] + "\n",
            encoding="utf-8",
        )

        result = {
            "schema_version": 2,
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "model": arguments.model,
            "device": device,
            "compute_type": compute_type,
            "beam_size": arguments.beam_size,
            "initial_prompt": arguments.initial_prompt,
            "vad_filter": False,
            "activity_source": "detected_vocal_notes",
            "activity_gap_seconds": ACTIVITY_GAP_SECONDS,
            "activity_margin_seconds": ACTIVITY_MARGIN_SECONDS,
            "primary_source": filtered_primary["source"],
            "primary_transcript": filtered_primary["transcript"],
            "raw_primary_source": primary["source"],
            "raw_primary_transcript": primary["transcript"],
            "raw_transcript_artifact": relative_to_project_root(raw_file),
            "hallucination_filter_artifact": relative_to_project_root(
                filter_file
            ),
            "hallucination_filter_version": filter_config["filter_version"],
            "segment_state_counts": primary_state_counts,
            "all_candidate_segment_state_counts": state_counts,
            "source_agreement": agreement,
            "review_required": (
                (agreement is not None and agreement < 0.80)
                or filtered_primary["low_confidence_word_count"] > 0
                or primary_state_counts["needs_review"] > 0
            ),
            "review_reasons": {
                "source_disagreement": (
                    agreement is not None and agreement < 0.80
                ),
                "low_confidence_words": filtered_primary[
                    "low_confidence_word_count"
                ],
                "possible_unclear_lyrics": primary_state_counts[
                    "needs_review"
                ],
            },
            "evaluation_against_corrected_lyrics": reference_evaluation,
            "candidates": filtered_candidates,
        }
        output_file.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        outputs["automatic_transcript"] = relative_to_project_root(output_file)
        outputs["automatic_lyrics_draft"] = relative_to_project_root(draft_file)
        outputs["automatic_transcript_raw"] = relative_to_project_root(raw_file)
        outputs["lyric_hallucination_filter"] = relative_to_project_root(
            filter_file
        )
        metadata.setdefault("settings", {})["lyrics_model"] = arguments.model
        metadata["settings"]["lyrics_language"] = (
            arguments.language or primary["detected_language"]
        )

        set_stage_completed(metadata, stage_name)
        save_project(metadata_file, metadata)

        print("\nAutomatic lyric draft completed.")
        print(f"Primary source: {filtered_primary['source']}")

        if agreement is not None:
            print(f"Source agreement: {agreement:.1%}")

        print(
            "Low-confidence words: "
            f"{filtered_primary['low_confidence_word_count']}"
        )

        if reference_evaluation is not None:
            print(
                "WER against corrected lyrics: "
                f"{reference_evaluation['word_error_rate']:.1%}"
            )

        print(f"Review required: {result['review_required']}")
        print(
            "Segment filter: "
            f"{state_counts['accepted']} accepted, "
            f"{state_counts['needs_review']} needs review, "
            f"{state_counts['rejected_non_lyric']} rejected"
        )
        print(f"Raw transcript: {raw_file}")
        print(f"Filter audit: {filter_file}")
        print(f"Draft: {draft_file}")
        print(f"Details: {output_file}")
        print("\nPrimary draft:\n")
        print(filtered_primary["transcript"])

    except Exception as error:
        error_message = f"{type(error).__name__}: {error}"
        set_stage_failed(metadata, stage_name, error_message)
        save_project(metadata_file, metadata)
        print("\nAutomatic lyric transcription failed.")
        print(error_message)
        raise


if __name__ == "__main__":
    main()
