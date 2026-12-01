"""Evaluate note output against an independent YIN vocal-pitch contour.

This is a consistency proxy, not a replacement for evaluation against manually
annotated ground truth. It is useful for detecting regressions between pipeline
versions before a reference MIDI is available.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from app.ingest_project_audio import (
    load_project,
    relative_to_project_root,
    resolve_project_path,
    utc_now,
)


SAMPLE_RATE = 22050
HOP_LENGTH = 512


def read_notes(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    return [
        {
            "start": float(row["start_time_s"]),
            "end": float(row["end_time_s"]),
            "pitch": float(row["pitch_midi"]),
        }
        for row in rows
        if float(row["end_time_s"]) > float(row["start_time_s"])
    ]


def evaluate(
    notes: list[dict[str, float]],
    frame_times: np.ndarray,
    reference_midi: np.ndarray,
) -> dict[str, Any]:
    voiced_frames = np.isfinite(reference_midi)
    covered = 0
    within_50_cents = 0
    within_100_cents = 0

    for time_value, pitch_value, voiced in zip(
        frame_times,
        reference_midi,
        voiced_frames,
    ):
        if not voiced:
            continue
        active = [
            note
            for note in notes
            if note["start"] <= time_value < note["end"]
        ]
        if not active:
            continue
        covered += 1
        error = min(abs(note["pitch"] - pitch_value) for note in active)
        within_50_cents += error <= 0.5
        within_100_cents += error <= 1.0

    total_voiced = int(np.count_nonzero(voiced_frames))
    ordered = sorted(notes, key=lambda item: (item["start"], item["end"]))
    overlaps = sum(
        current["start"] < previous["end"]
        for previous, current in zip(ordered, ordered[1:])
    )
    durations = [note["end"] - note["start"] for note in notes]

    return {
        "note_count": len(notes),
        "adjacent_overlap_count": overlaps,
        "median_note_duration_s": (
            round(float(np.median(durations)), 4) if durations else None
        ),
        "voiced_frame_coverage": (
            round(covered / total_voiced, 4) if total_voiced else 0.0
        ),
        "pitch_agreement_50_cents_on_covered_frames": (
            round(within_50_cents / covered, 4) if covered else 0.0
        ),
        "pitch_agreement_100_cents_on_covered_frames": (
            round(within_100_cents / covered, 4) if covered else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare project note output with an independent pYIN contour."
    )
    parser.add_argument("project_id")
    arguments = parser.parse_args()

    project_directory, _, metadata = load_project(arguments.project_id)
    vocals_path = resolve_project_path(metadata["outputs"]["vocals"])
    note_directory = project_directory / "working" / "analysis" / "notes"
    original_path = note_directory / "original_notes.csv"
    processed_path = note_directory / "quantized_notes.csv"

    audio, sample_rate = librosa.load(
        vocals_path,
        sr=SAMPLE_RATE,
        mono=True,
    )
    # Full-song pYIN can use excessive memory on Windows. Evaluate independent
    # short chunks and keep their absolute frame times.
    chunk_samples = int(8.0 * sample_rate)
    f0_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    for start_sample in range(0, len(audio), chunk_samples):
        chunk = audio[start_sample : start_sample + chunk_samples]
        chunk_f0 = librosa.yin(
            chunk,
            fmin=65.41,
            fmax=1046.5,
            sr=sample_rate,
            hop_length=HOP_LENGTH,
        )
        frame_rms = librosa.feature.rms(
            y=chunk,
            frame_length=2048,
            hop_length=HOP_LENGTH,
        )[0]
        shared_length = min(len(chunk_f0), len(frame_rms))
        chunk_f0 = chunk_f0[:shared_length]
        frame_rms = frame_rms[:shared_length]
        chunk_f0[frame_rms < 0.004] = np.nan
        chunk_times = librosa.times_like(
            chunk_f0,
            sr=sample_rate,
            hop_length=HOP_LENGTH,
        ) + start_sample / sample_rate
        f0_parts.append(chunk_f0)
        time_parts.append(chunk_times)

    f0 = np.concatenate(f0_parts)
    frame_times = np.concatenate(time_parts)
    reference_midi = np.where(
        np.isfinite(f0),
        librosa.hz_to_midi(f0),
        np.nan,
    )

    result = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "project_id": metadata["project_id"],
        "claim": (
            "Independent pitch-contour consistency proxy; not ground-truth "
            "note-transcription accuracy."
        ),
        "reference": {
            "method": "librosa.yin_with_rms_voicing_gate",
            "sample_rate": sample_rate,
            "hop_length": HOP_LENGTH,
        },
        "original_basic_pitch": evaluate(
            read_notes(original_path), frame_times, reference_midi
        ),
        "processed": evaluate(
            read_notes(processed_path), frame_times, reference_midi
        ),
    }

    output_path = note_directory / "transcription_proxy_evaluation.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["output"] = relative_to_project_root(output_path)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
