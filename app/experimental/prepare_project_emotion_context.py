"""Prepare contextual English lyric phrases for later emotion inference.

This stage deliberately does not predict an emotion.  It joins the aligned lyric
context with musical and vocal evidence so a subsequent, evaluated emotion model
can operate on more than an isolated line of text.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from app.ingest_project_audio import load_project, resolve_project_path
from app.lyric_text_normalization import normalization_record


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _metadata_output(metadata: dict[str, Any], name: str) -> Path | None:
    value = metadata.get("outputs", {}).get(name)
    return resolve_project_path(value) if value else None


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _notes_for_phrase(notes: list[dict[str, str]], start: float, end: float) -> dict[str, Any]:
    selected = [
        note for note in notes
        if _overlap(start, end, float(note["start_time_s"]), float(note["end_time_s"])) > 0
    ]
    pitches = [int(float(note["pitch_midi"])) for note in selected]
    if not pitches:
        return {
            "note_count": 0,
            "minimum_pitch_midi": None,
            "maximum_pitch_midi": None,
            "mean_pitch_midi": None,
            "pitch_range_semitones": None,
        }
    return {
        "note_count": len(pitches),
        "minimum_pitch_midi": min(pitches),
        "maximum_pitch_midi": max(pitches),
        "mean_pitch_midi": round(sum(pitches) / len(pitches), 3),
        "pitch_range_semitones": max(pitches) - min(pitches),
    }


def _best_overlapping_phrase(
    phrases: list[dict[str, Any]], start: float, end: float
) -> dict[str, Any] | None:
    candidates = [
        (
            _overlap(start, end, float(item["start_time_s"]), float(item["end_time_s"])),
            item,
        )
        for item in phrases
    ]
    candidates = [candidate for candidate in candidates if candidate[0] > 0]
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def build_context_records(
    lines: list[dict[str, Any]],
    notes: list[dict[str, str]],
    technique_phrases: list[dict[str, Any]],
    register_phrases: list[dict[str, Any]],
    audio_duration: float,
) -> list[dict[str, Any]]:
    records = []
    for index, line in enumerate(lines):
        start = float(line["start_s"])
        end = float(line["end_s"])
        display_lyric = line.get("text", "")
        lyric_normalization = normalization_record(display_lyric)
        previous_lyric = lines[index - 1].get("text", "") if index else None
        next_lyric = (
            lines[index + 1].get("text", "")
            if index + 1 < len(lines)
            else None
        )
        technique = _best_overlapping_phrase(technique_phrases, start, end)
        register = _best_overlapping_phrase(register_phrases, start, end)
        records.append(
            {
                "phrase_id": line["line_id"],
                "start_time_s": start,
                "end_time_s": end,
                "phrase_duration_s": round(end - start, 4),
                "lyrics": display_lyric,
                "analysis_lyrics": lyric_normalization["analysis_text"],
                "lyric_normalization": lyric_normalization,
                "aligned_words": [
                    {
                        "word": word.get("text", ""),
                        "analysis_word": normalization_record(
                            word.get("text", "")
                        )["analysis_text"],
                        "word_index": word_index,
                        "start_time_s": word.get("start_s"),
                        "end_time_s": word.get("end_s"),
                        "alignment_score": word.get("score"),
                        "alignment_status": word.get("match_status"),
                    }
                    for word_index, word in enumerate(line.get("words", []))
                ],
                "text_context": {
                    "previous_phrase": previous_lyric,
                    "current_phrase": display_lyric,
                    "next_phrase": next_lyric,
                },
                "analysis_text_context": {
                    "previous_phrase": (
                        normalization_record(previous_lyric)["analysis_text"]
                        if previous_lyric
                        else None
                    ),
                    "current_phrase": lyric_normalization["analysis_text"],
                    "next_phrase": (
                        normalization_record(next_lyric)["analysis_text"]
                        if next_lyric
                        else None
                    ),
                },
                "song_context": {
                    "phrase_index": index + 1,
                    "phrase_count": len(lines),
                    "normalized_song_position": round(((start + end) / 2) / audio_duration, 4)
                    if audio_duration > 0 else None,
                },
                "musical_context": _notes_for_phrase(notes, start, end),
                "technique_context": {
                    "probabilities": technique.get("probabilities", {}) if technique else {},
                    "status": technique.get("status") if technique else "unavailable",
                    "source_phrase_id": technique.get("phrase_id") if technique else None,
                },
                "register_context": {
                    "predicted_register": register.get("predicted_register") if register else "unavailable",
                    "confidence": register.get("confidence") if register else None,
                    "manual_review_recommended": register.get("manual_review_recommended") if register else True,
                    "source_phrase_id": register.get("phrase_id") if register else None,
                },
                "emotion_annotation": {
                    "primary_emotion": None,
                    "secondary_emotion": None,
                    "valence": None,
                    "arousal": None,
                    "intensity": None,
                    "confidence": None,
                    "manual_review_recommended": True,
                },
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    args = parser.parse_args()
    project_directory, _, metadata = load_project(args.project_id)

    alignment_path = _metadata_output(metadata, "word_alignment")
    if alignment_path is None:
        alignment_path = project_directory / "working" / "lyrics" / "word_alignment.json"
    alignment = _load_json(alignment_path)
    if alignment is None:
        raise FileNotFoundError("English word alignment is required before emotion context preparation.")
    if str(alignment.get("language", "")).lower() not in {"en", "english"}:
        raise ValueError("This initial contextual emotion stage supports English lyrics only.")

    note_path = _metadata_output(metadata, "quantized_notes")
    if note_path is None:
        note_path = project_directory / "working" / "analysis" / "notes" / "quantized_notes.csv"
    notes: list[dict[str, str]] = []
    if note_path.exists():
        with note_path.open("r", encoding="utf-8-sig", newline="") as handle:
            notes = list(csv.DictReader(handle))

    technique = _load_json(_metadata_output(metadata, "technique_analysis")) or {}
    register = _load_json(
        project_directory / "working" / "analysis" / "registers" / "register_analysis_experimental.json"
    ) or {}
    audio_duration = float(alignment.get("audio_duration_s", 0.0))
    records = build_context_records(
        alignment.get("lines", []),
        notes,
        technique.get("phrase_mappings", []),
        register.get("phrases", []),
        audio_duration,
    )

    output_directory = project_directory / "working" / "analysis" / "emotion"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "contextual_english_phrase_inputs.json"
    output = {
        "schema_version": 1,
        "status": "context_preparation_only_no_emotion_prediction",
        "project_id": args.project_id,
        "language": "en",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "context_policy": "Each lyric phrase includes the previous/current/next phrase, song position, note statistics, and available technique/register evidence.",
        "ground_truth_policy": "Empty emotion fields are intentional; model outputs must not be treated as expert ground truth.",
        "phrases": records,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Contextual English phrases: {len(records)}")
    print("Emotion predictions created: 0 (intentional baseline boundary)")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
