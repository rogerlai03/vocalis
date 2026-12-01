"""Evidence-based finalisation of GAME note boundaries after lyric alignment."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from app.experimental.game_adapter import (
    GameNote,
    read_music_context,
    write_csv,
    write_midi,
    write_musicxml,
)
from app.ingest_project_audio import load_project, relative_to_project_root, resolve_project_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOP_LENGTH = 256
FRAME_LENGTH = 2048


def load_notes(path: Path) -> list[GameNote]:
    result: list[GameNote] = []
    with path.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            start = float(row["start_time_s"])
            end = float(row["end_time_s"])
            pitch_float = float(row.get("pitch_midi_float", row["pitch_midi"]))
            result.append(
                GameNote(
                    start_time_s=start,
                    end_time_s=end,
                    pitch_midi_float=pitch_float,
                    pitch_midi=int(row["pitch_midi"]),
                    duration_s=float(row.get("duration_s", end - start)),
                    chunk_index=int(row.get("chunk_index", 0)),
                )
            )
    return sorted(result, key=lambda item: (item.start_time_s, item.end_time_s))


def flatten_intervals(data: dict[str, Any], child_key: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for line in data.get("lines", []):
        for item in line.get(child_key, []):
            if item.get("start_s") is not None and item.get("end_s") is not None:
                result.append(item)
    return result


def optional_intervals(project: dict[str, Any], output_name: str) -> list[dict[str, Any]]:
    value = project.get("outputs", {}).get(output_name)
    if not value:
        return []
    path = resolve_project_path(value)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    for key in ("syllables", "phonemes", "phones"):
        if isinstance(data.get(key), list):
            return data[key]
    return flatten_intervals(data, "syllables")


def nearest_boundary(time_s: float, intervals: list[dict[str, Any]]) -> tuple[float | None, str | None]:
    candidates: list[tuple[float, str]] = []
    for item in intervals:
        label = str(item.get("text", item.get("syllable", item.get("phoneme", ""))))
        for key in ("start_s", "end_s"):
            value = item.get(key)
            if value is not None:
                candidates.append((abs(float(value) - time_s), label))
    return min(candidates, default=(None, None), key=lambda item: item[0] if item[0] is not None else math.inf)


def containing_interval(time_s: float, intervals: list[dict[str, Any]]) -> dict[str, Any] | None:
    matches = [
        item
        for item in intervals
        if float(item.get("start_s", math.inf)) <= time_s <= float(item.get("end_s", -math.inf))
    ]
    return min(matches, key=lambda item: float(item["end_s"]) - float(item["start_s"])) if matches else None


def frame_slice(times: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    return np.flatnonzero((times >= start_s) & (times <= end_s))


def finite_median(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def finite_std(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.std(values)) if values.size else None


def ratio(value: float, reference: float, default: float = 1.0) -> float:
    return value / reference if reference > 1e-9 else default


def extract_tracks(audio_path: Path) -> dict[str, Any]:
    audio, sample_rate = librosa.load(audio_path, sr=22050, mono=True)
    f0, voiced_flag, voiced_probability = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sample_rate,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    midi_f0 = np.full_like(f0, np.nan, dtype=float)
    valid = np.isfinite(f0) & (f0 > 0)
    midi_f0[valid] = librosa.hz_to_midi(f0[valid])
    rms = librosa.feature.rms(y=audio, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    onset = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=HOP_LENGTH)
    magnitude = np.abs(librosa.stft(audio, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH))
    normalized = magnitude / np.maximum(np.sum(magnitude, axis=0, keepdims=True), 1e-9)
    flux = np.concatenate([[0.0], np.sqrt(np.sum(np.maximum(np.diff(normalized, axis=1), 0.0) ** 2, axis=0))])
    length = min(len(midi_f0), len(rms), len(onset), len(flux))
    times = librosa.frames_to_time(np.arange(length), sr=sample_rate, hop_length=HOP_LENGTH)
    return {
        "times": times,
        "f0": midi_f0[:length],
        "voiced_probability": voiced_probability[:length],
        "voiced_flag": voiced_flag[:length],
        "rms": rms[:length],
        "onset": onset[:length],
        "flux": flux[:length],
        "onset_p90": float(np.percentile(onset[:length], 90)) or 1.0,
        "flux_p90": float(np.percentile(flux[:length], 90)) or 1.0,
    }


def boundary_features(
    first: GameNote,
    second: GameNote,
    tracks: dict[str, Any],
    beat_duration_s: float,
    words: list[dict[str, Any]],
    syllables: list[dict[str, Any]],
    phonemes: list[dict[str, Any]],
) -> dict[str, Any]:
    boundary = second.start_time_s
    times = tracks["times"]
    pre = frame_slice(times, max(first.start_time_s, boundary - 0.14), boundary - 0.015)
    post = frame_slice(times, boundary + 0.015, min(second.end_time_s, boundary + 0.14))
    centre = frame_slice(times, boundary - 0.045, boundary + 0.045)
    wide = frame_slice(times, boundary - 0.09, boundary + 0.09)
    pre_f0 = finite_median(tracks["f0"][pre])
    post_f0 = finite_median(tracks["f0"][post])
    f0_jump = abs(post_f0 - pre_f0) if pre_f0 is not None and post_f0 is not None else None
    f0_deviation = finite_std(tracks["f0"][wide])
    pre_rms = float(np.mean(tracks["rms"][pre])) if pre.size else 0.0
    post_rms = float(np.mean(tracks["rms"][post])) if post.size else 0.0
    centre_rms = float(np.min(tracks["rms"][centre])) if centre.size else 0.0
    context_rms = max((pre_rms + post_rms) / 2.0, 1e-9)
    rms_dip_ratio = ratio(centre_rms, context_rms)
    unvoiced_probability = (
        float(np.mean(1.0 - tracks["voiced_probability"][centre])) if centre.size else 1.0
    )
    onset_strength = float(np.max(tracks["onset"][centre])) if centre.size else 0.0
    flux_strength = float(np.max(tracks["flux"][centre])) if centre.size else 0.0
    word_distance, word_label = nearest_boundary(boundary, words)
    syllable_distance, syllable_label = nearest_boundary(boundary, syllables)
    phoneme_distance, phoneme_label = nearest_boundary(boundary, phonemes)
    first_mid = (first.start_time_s + first.end_time_s) / 2
    second_mid = (second.start_time_s + second.end_time_s) / 2
    first_word = containing_interval(first_mid, words)
    second_word = containing_interval(second_mid, words)
    first_syllable = containing_interval(first_mid, syllables)
    second_syllable = containing_interval(second_mid, syllables)
    same_word = bool(first_word and second_word and first_word.get("word_id") == second_word.get("word_id"))
    same_syllable = (
        bool(first_syllable is second_syllable)
        if first_syllable is not None and second_syllable is not None
        else None
    )
    return {
        "boundary_time_s": boundary,
        "temporal_gap_s": second.start_time_s - first.end_time_s,
        "gap_relative_to_beat": (second.start_time_s - first.end_time_s) / beat_duration_s,
        "game_pitch_change_semitones": abs(second.pitch_midi_float - first.pitch_midi_float),
        "f0_before_midi": pre_f0,
        "f0_after_midi": post_f0,
        "f0_continuity_jump_semitones": f0_jump,
        "pitch_deviation_around_boundary_semitones": f0_deviation,
        "rms_before": pre_rms,
        "rms_after": post_rms,
        "rms_min_at_boundary": centre_rms,
        "rms_energy_dip_ratio": rms_dip_ratio,
        "energy_reset_ratio": ratio(post_rms, pre_rms),
        "unvoiced_probability": unvoiced_probability,
        "onset_strength": onset_strength,
        "onset_prominence": onset_strength / tracks["onset_p90"],
        "spectral_flux_change": flux_strength,
        "spectral_flux_prominence": flux_strength / tracks["flux_p90"],
        "word_boundary_proximity_s": word_distance,
        "nearest_word_boundary_label": word_label,
        "syllable_boundary_proximity_s": syllable_distance,
        "nearest_syllable_boundary_label": syllable_label,
        "phoneme_boundary_proximity_s": phoneme_distance,
        "nearest_phoneme_boundary_label": phoneme_label,
        "same_lyric_word": same_word,
        "same_lyric_syllable": same_syllable,
        "syllable_evidence_available": bool(syllables),
        "phoneme_evidence_available": bool(phonemes),
    }


def decide(features: dict[str, Any]) -> tuple[str, float, list[str], float]:
    continuity = 0.0
    preserve = 0.0
    reasons: list[str] = []
    gap_ratio = abs(features["gap_relative_to_beat"])
    f0_jump = features["f0_continuity_jump_semitones"]
    if gap_ratio <= 0.08:
        continuity += 0.8
    elif gap_ratio >= 0.18:
        preserve += 0.8; reasons.append("audible temporal separation")
    if features["game_pitch_change_semitones"] <= 0.18:
        continuity += 0.8
    else:
        preserve += 0.7; reasons.append("intentional pitch re-articulation")
    if f0_jump is not None and f0_jump <= 0.22:
        continuity += 1.0
    elif f0_jump is None:
        preserve += 0.6; reasons.append("F0 becomes unavailable at boundary")
    else:
        preserve += 1.0; reasons.append("F0 discontinuity")
    if features["rms_energy_dip_ratio"] >= 0.55:
        continuity += 0.8
    elif features["rms_energy_dip_ratio"] <= 0.35:
        preserve += 1.2; reasons.append("energy reset or breath-like dip")
    if features["unvoiced_probability"] <= 0.25:
        continuity += 0.8
    elif features["unvoiced_probability"] >= 0.55:
        preserve += 1.4; reasons.append("unvoiced or consonant interval")
    if features["onset_prominence"] <= 0.45:
        continuity += 0.6
    elif features["onset_prominence"] >= 0.85:
        preserve += 1.3; reasons.append("strong vocal onset")
    if features["spectral_flux_prominence"] <= 0.50:
        continuity += 0.4
    elif features["spectral_flux_prominence"] >= 0.90:
        preserve += 0.9; reasons.append("spectral articulation change")
    if features["same_lyric_syllable"] is True:
        continuity += 1.5
    elif features["same_lyric_syllable"] is False:
        preserve += 2.0; reasons.append("new aligned syllable")
    elif features["word_boundary_proximity_s"] is not None and features["word_boundary_proximity_s"] <= 0.075:
        preserve += 1.6; reasons.append("aligned word boundary")
    elif features["same_lyric_word"]:
        continuity += 0.35
    if features["phoneme_boundary_proximity_s"] is not None and features["phoneme_boundary_proximity_s"] <= 0.045:
        preserve += 1.3; reasons.append("aligned phoneme boundary")
    total = continuity + preserve
    continuity_probability = continuity / total if total else 0.0
    hard_preserve = any(
        text in reasons
        for text in (
            "new aligned syllable",
            "unvoiced or consonant interval",
            "strong vocal onset",
            "energy reset or breath-like dip",
        )
    )
    decision = "merge" if continuity_probability >= 0.72 and not hard_preserve else "preserve"
    confidence = abs(continuity_probability - 0.5) * 2.0
    if decision == "merge":
        reasons = ["combined pitch, voicing, energy, onset and lyric evidence indicates continuity"]
    elif not reasons:
        reasons = ["GAME boundary retained because continuity evidence was insufficient"]
    return decision, confidence, reasons, continuity_probability


def is_candidate(first: GameNote, second: GameNote) -> bool:
    gap = second.start_time_s - first.end_time_s
    pitch_change = abs(second.pitch_midi_float - first.pitch_midi_float)
    return -0.04 <= gap <= 0.25 and (first.pitch_midi == second.pitch_midi or pitch_change <= 0.45)


def finalize(
    notes: list[GameNote], tracks: dict[str, Any], beat_duration_s: float,
    words: list[dict[str, Any]], syllables: list[dict[str, Any]], phonemes: list[dict[str, Any]],
) -> tuple[list[GameNote], list[dict[str, Any]]]:
    decisions: list[dict[str, Any]] = []
    merge_after: set[int] = set()
    for index, (first, second) in enumerate(zip(notes, notes[1:])):
        if not is_candidate(first, second):
            continue
        features = boundary_features(first, second, tracks, beat_duration_s, words, syllables, phonemes)
        decision, confidence, reasons, probability = decide(features)
        if decision == "merge":
            merge_after.add(index)
        decisions.append(
            {
                "candidate_id": f"boundary_{index + 1:04d}",
                "first_note": asdict(first),
                "second_note": asdict(second),
                "features": features,
                "decision": decision,
                "confidence": confidence,
                "continuity_probability": probability,
                "decision_reason": reasons,
                "game_boundary_conditioned_prior": True,
            }
        )
    result: list[GameNote] = []
    index = 0
    while index < len(notes):
        group = [notes[index]]
        while index < len(notes) - 1 and index in merge_after:
            index += 1
            group.append(notes[index])
        weights = np.asarray([item.duration_s for item in group])
        pitches = np.asarray([item.pitch_midi_float for item in group])
        pitch = float(np.average(pitches, weights=weights))
        result.append(
            GameNote(
                start_time_s=group[0].start_time_s,
                end_time_s=group[-1].end_time_s,
                pitch_midi_float=pitch,
                pitch_midi=int(round(pitch)),
                duration_s=group[-1].end_time_s - group[0].start_time_s,
                chunk_index=group[0].chunk_index,
            )
        )
        index += 1
    return result, decisions


def proxy_metrics(before: list[GameNote], after: list[GameNote], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "reference_note_metrics": {
            "available": False,
            "note_onset_precision_recall_f1": None,
            "note_offset_precision_recall_f1": None,
            "boundary_precision_recall_f1": None,
            "reason": "Requires independently annotated reference notes; proxy outputs are not ground truth.",
        },
        "before": {
            "note_count": len(before),
            "very_short_notes_under_250ms": sum(item.duration_s < 0.25 for item in before),
        },
        "after": {
            "note_count": len(after),
            "very_short_notes_under_250ms": sum(item.duration_s < 0.25 for item in after),
        },
        "candidate_boundaries": len(decisions),
        "sustained_note_fragmentation_removed": sum(item["decision"] == "merge" for item in decisions),
        "repeated_note_boundaries_preserved": sum(item["decision"] == "preserve" for item in decisions),
    }


def prf(matches: int, predicted: int, reference: int) -> dict[str, float | int]:
    precision = matches / predicted if predicted else 0.0
    recall = matches / reference if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"matches": matches, "precision": precision, "recall": recall, "f1": f1}


def greedy_event_matches(
    predicted: list[GameNote], reference: list[GameNote], field: str, tolerance_s: float
) -> int:
    remaining = set(range(len(reference)))
    matches = 0
    for predicted_note in predicted:
        predicted_time = getattr(predicted_note, field)
        candidates = [
            index
            for index in remaining
            if abs(getattr(reference[index], field) - predicted_time) <= tolerance_s
            and abs(reference[index].pitch_midi_float - predicted_note.pitch_midi_float) <= 0.5
        ]
        if candidates:
            best = min(candidates, key=lambda index: abs(getattr(reference[index], field) - predicted_time))
            remaining.remove(best)
            matches += 1
    return matches


def reference_metrics(predicted: list[GameNote], reference: list[GameNote]) -> dict[str, Any]:
    onset_matches = greedy_event_matches(predicted, reference, "start_time_s", 0.05)
    offset_matches = greedy_event_matches(predicted, reference, "end_time_s", 0.10)
    predicted_boundaries = predicted[1:]
    reference_boundaries = reference[1:]
    boundary_matches = greedy_event_matches(predicted_boundaries, reference_boundaries, "start_time_s", 0.05)
    fragmentation = 0
    for reference_note in reference:
        overlaps = sum(
            note.pitch_midi == reference_note.pitch_midi
            and min(note.end_time_s, reference_note.end_time_s)
            > max(note.start_time_s, reference_note.start_time_s)
            for note in predicted
        )
        fragmentation += max(0, overlaps - 1)
    repeated_pairs = [
        (first, second)
        for first, second in zip(reference, reference[1:])
        if first.pitch_midi == second.pitch_midi
    ]
    repeated_preserved = sum(
        any(
            note.pitch_midi == second.pitch_midi
            and abs(note.start_time_s - second.start_time_s) <= 0.05
            for note in predicted
        )
        for _, second in repeated_pairs
    )
    return {
        "available": True,
        "tolerances": {
            "onset_s": 0.05,
            "offset_s": 0.10,
            "pitch_semitones": 0.5,
        },
        "note_onset_precision_recall_f1": prf(onset_matches, len(predicted), len(reference)),
        "note_offset_precision_recall_f1": prf(offset_matches, len(predicted), len(reference)),
        "boundary_precision_recall_f1": prf(
            boundary_matches, len(predicted_boundaries), len(reference_boundaries)
        ),
        "sustained_note_fragmentation": fragmentation,
        "repeated_note_preservation": {
            "preserved": repeated_preserved,
            "reference_repeated_pairs": len(repeated_pairs),
            "rate": repeated_preserved / len(repeated_pairs) if repeated_pairs else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize GAME note boundaries using aligned lyrics and audio evidence.")
    parser.add_argument("project_id")
    parser.add_argument(
        "--reference-notes",
        type=Path,
        help="Optional independently annotated CSV for onset/offset/boundary P/R/F1.",
    )
    arguments = parser.parse_args()
    project_directory, _, project = load_project(arguments.project_id)
    game_dir = project_directory / "working" / "analysis" / "notes" / "game"
    notes = load_notes(game_dir / "game_notes.csv")
    vocals = resolve_project_path(project["outputs"]["vocals"])
    alignment = json.loads(resolve_project_path(project["outputs"]["word_alignment"]).read_text(encoding="utf-8"))
    words = flatten_intervals(alignment, "words")
    syllables = optional_intervals(project, "syllable_alignment")
    phonemes = optional_intervals(project, "phoneme_alignment")
    bpm, tonic, mode = read_music_context(project)
    tracks = extract_tracks(vocals)
    final_notes, decisions = finalize(notes, tracks, 60.0 / bpm, words, syllables, phonemes)

    output_dir = game_dir / "boundary_aware"
    score_dir = project_directory / "output" / "scores" / "game" / "boundary_aware"
    output_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "game_notes_boundary_aware.csv"
    decisions_path = output_dir / "boundary_decisions.json"
    metrics_path = output_dir / "boundary_metrics.json"
    midi_path = score_dir / "game_vocal_boundary_aware.mid"
    xml_path = score_dir / "game_vocal_boundary_aware.musicxml"
    xml_csv = output_dir / "game_musicxml_notes_boundary_aware.csv"
    write_csv(final_notes, csv_path)
    write_midi(final_notes, midi_path, bpm)
    write_musicxml(final_notes, xml_path, xml_csv, bpm, project["title"], tonic, mode)
    decisions_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "project_id": arguments.project_id,
                "production_default_changed": False,
                "game_boundary_model": "GAME boundary-conditioned segmenter retained as prior",
                "syllable_evidence_available": bool(syllables),
                "phoneme_evidence_available": bool(phonemes),
                "decisions": decisions,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    metrics = proxy_metrics(notes, final_notes, decisions)
    if arguments.reference_notes:
        reference_path = arguments.reference_notes.expanduser().resolve()
        metrics["reference_note_metrics"] = reference_metrics(
            final_notes, load_notes(reference_path)
        )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Input GAME notes: {len(notes)}")
    print(f"Candidate boundaries: {len(decisions)}")
    print(f"Merged boundaries: {metrics['sustained_note_fragmentation_removed']}")
    print(f"Preserved boundaries: {metrics['repeated_note_boundaries_preserved']}")
    print(f"Final notes: {len(final_notes)}")
    print(f"MusicXML: {xml_path}")
    print(f"Diagnostics: {decisions_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
