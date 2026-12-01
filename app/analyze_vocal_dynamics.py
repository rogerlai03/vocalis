"""Conservative vocal crescendo/decrescendo evidence from aligned audio.

This module is independent of the technique CNN.  It analyses the separated
vocal loudness contour and emits a result only when the trend is long, voiced,
continuous, smooth, and strong enough to distinguish it from brief emphasis.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from app.project_workflow import (
    PROJECT_ROOT,
    atomic_write_json,
    project_directory,
    utc_now,
)


CONFIG_PATH = Path(__file__).resolve().parent / "config" / "vocal_dynamics_v1.json"
OUTPUT_RELATIVE_PATH = Path(
    "working/analysis/dynamics/vocal_dynamics_v1.json"
)


@dataclass(frozen=True)
class DynamicFeatures:
    times_s: np.ndarray
    rms_db: np.ndarray
    voiced_probability: np.ndarray
    hop_duration_s: float
    global_peak_db: float


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_settings() -> dict[str, Any]:
    return load_json(CONFIG_PATH)


def _moving_average(values: np.ndarray, width: int = 5) -> np.ndarray:
    if values.size < width:
        return values.copy()
    kernel = np.ones(width, dtype=np.float64) / width
    left = width // 2
    right = width - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def extract_features(
    audio_path: Path, settings: dict[str, Any]
) -> tuple[DynamicFeatures, float]:
    sample_rate = int(settings["sample_rate"])
    frame_length = int(settings["frame_length"])
    hop_length = int(settings["hop_length"])
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    if audio.size == 0:
        raise RuntimeError("The separated vocal audio is empty.")
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    rms_db = librosa.amplitude_to_db(
        np.maximum(rms, 1e-8), ref=1.0, top_db=100.0
    )
    flatness = librosa.feature.spectral_flatness(
        y=audio,
        n_fft=frame_length,
        hop_length=hop_length,
    )[0]
    # Fast, conservative voicing proxy: frames must be both sufficiently loud
    # relative to this stem and spectrally non-noisy.  This avoids the large
    # runtime cost of full-song pYIN while retaining interruption protection.
    relative_activity = np.clip(
        (rms_db - (float(np.max(rms_db)) - 48.0)) / 15.0,
        0.0,
        1.0,
    )
    harmonicity_proxy = np.clip((0.42 - flatness) / 0.30, 0.0, 1.0)
    voiced_probability = relative_activity * harmonicity_proxy
    size = min(rms_db.size, voiced_probability.size)
    times = librosa.frames_to_time(
        np.arange(size), sr=sample_rate, hop_length=hop_length
    )
    return (
        DynamicFeatures(
            times_s=times,
            rms_db=rms_db[:size],
            voiced_probability=np.nan_to_num(
                voiced_probability[:size], nan=0.0
            ),
            hop_duration_s=hop_length / sample_rate,
            global_peak_db=float(np.max(rms_db)),
        ),
        len(audio) / sample_rate,
    )


def _longest_false_run(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        if value:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def analyze_interval(
    features: DynamicFeatures,
    start_s: float,
    end_s: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    duration = max(0.0, end_s - start_s)
    boundary_trim = min(
        float(settings["maximum_boundary_trim_s"]),
        duration * float(settings["boundary_trim_ratio"]),
    )
    analysis_start_s = start_s + boundary_trim
    analysis_end_s = end_s - boundary_trim
    indices = np.flatnonzero(
        (features.times_s >= analysis_start_s)
        & (features.times_s <= analysis_end_s)
    )
    rejection_reasons: list[str] = []
    if duration < float(settings["minimum_duration_s"]):
        rejection_reasons.append("segment_too_short")
    if indices.size < int(settings["analysis_bins"]):
        rejection_reasons.append("insufficient_frames")
    if rejection_reasons:
        return {
            "accepted": False,
            "rejection_reasons": rejection_reasons,
            "duration_s": round(duration, 4),
        }

    rms_db = features.rms_db[indices]
    voiced_probability = features.voiced_probability[indices]
    voiced = voiced_probability >= 0.55
    voiced_coverage = float(np.mean(voiced))
    voiced_duration = float(np.sum(voiced) * features.hop_duration_s)
    maximum_unvoiced_gap = (
        _longest_false_run(voiced) * features.hop_duration_s
    )
    relative_level_db = float(np.median(rms_db[voiced])) - features.global_peak_db if np.any(voiced) else -100.0
    if voiced_duration < float(settings["minimum_voiced_duration_s"]):
        rejection_reasons.append("insufficient_voiced_duration")
    if voiced_coverage < float(settings["minimum_voiced_coverage"]):
        rejection_reasons.append("insufficient_voiced_coverage")
    if maximum_unvoiced_gap > float(settings["maximum_unvoiced_gap_s"]):
        rejection_reasons.append("internal_unvoiced_interruption")
    if relative_level_db < float(settings["minimum_relative_level_db"]):
        rejection_reasons.append("segment_too_quiet")

    bin_count = int(settings["analysis_bins"])
    edges = np.linspace(analysis_start_s, analysis_end_s, bin_count + 1)
    levels: list[float] = []
    centres: list[float] = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = indices[
            (features.times_s[indices] >= left)
            & (features.times_s[indices] <= right)
            & voiced
        ]
        if selected.size == 0:
            continue
        levels.append(float(np.median(features.rms_db[selected])))
        centres.append(float((left + right) / 2.0))
    if len(levels) < bin_count - 1:
        rejection_reasons.append("incomplete_voiced_contour")
        return {
            "accepted": False,
            "rejection_reasons": rejection_reasons,
            "duration_s": round(duration, 4),
            "boundary_trim_s": round(boundary_trim, 4),
            "voiced_duration_s": round(voiced_duration, 4),
            "voiced_coverage": round(voiced_coverage, 4),
            "maximum_unvoiced_gap_s": round(maximum_unvoiced_gap, 4),
        }

    level_array = _moving_average(np.asarray(levels, dtype=np.float64), 3)
    centre_array = np.asarray(centres, dtype=np.float64)
    endpoint_change = float(
        np.median(level_array[-2:]) - np.median(level_array[:2])
    )
    direction_sign = 1.0 if endpoint_change >= 0 else -1.0
    direction = "crescendo" if direction_sign > 0 else "decrescendo"
    correlation = float(np.corrcoef(centre_array, level_array)[0, 1])
    if not np.isfinite(correlation):
        correlation = 0.0
    differences = np.diff(level_array)
    directed_differences = differences * direction_sign
    monotonicity = float(
        np.mean(
            directed_differences
            >= -float(settings["trend_tolerance_db"])
        )
    )
    reset_count = int(
        np.sum(
            directed_differences <= -float(settings["strong_reset_db"])
        )
    )
    slope = float(np.polyfit(centre_array, level_array, 1)[0])
    if abs(endpoint_change) < float(settings["minimum_endpoint_change_db"]):
        rejection_reasons.append("dynamic_change_too_small")
    if abs(correlation) < float(settings["minimum_trend_correlation"]):
        rejection_reasons.append("trend_not_smooth")
    if np.sign(correlation) != np.sign(endpoint_change):
        rejection_reasons.append("trend_direction_conflict")
    if monotonicity < float(settings["minimum_monotonicity"]):
        rejection_reasons.append("ordinary_emphasis_or_fluctuation")
    if reset_count > int(settings["maximum_internal_resets"]):
        rejection_reasons.append("strong_internal_energy_reset")

    magnitude_score = min(1.0, abs(endpoint_change) / 8.0)
    continuity_score = max(
        0.0,
        1.0
        - maximum_unvoiced_gap
        / max(float(settings["maximum_unvoiced_gap_s"]), 1e-6),
    )
    confidence = float(
        0.28 * magnitude_score
        + 0.24 * abs(correlation)
        + 0.20 * monotonicity
        + 0.18 * voiced_coverage
        + 0.10 * continuity_score
    )
    if confidence < float(settings["minimum_confidence"]):
        rejection_reasons.append("confidence_below_threshold")
    return {
        "accepted": not rejection_reasons,
        "direction": direction,
        "confidence": round(confidence, 4),
        "start_s": round(start_s, 4),
        "end_s": round(end_s, 4),
        "duration_s": round(duration, 4),
        "evidence": {
            "boundary_trim_s": round(boundary_trim, 4),
            "endpoint_change_db": round(endpoint_change, 4),
            "slope_db_per_s": round(slope, 4),
            "trend_correlation": round(correlation, 4),
            "monotonicity": round(monotonicity, 4),
            "voiced_duration_s": round(voiced_duration, 4),
            "voiced_coverage": round(voiced_coverage, 4),
            "maximum_unvoiced_gap_s": round(maximum_unvoiced_gap, 4),
            "internal_reset_count": reset_count,
            "relative_level_db": round(relative_level_db, 4),
            "rms_contour_db": [round(value, 3) for value in level_array],
        },
        "rejection_reasons": rejection_reasons,
    }


def _timed_words(line: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        word
        for word in line.get("words", [])
        if word.get("start_s") is not None and word.get("end_s") is not None
    ]


def _candidate_intervals(
    line: dict[str, Any], settings: dict[str, Any]
) -> list[dict[str, Any]]:
    candidates = [
        {
            "scope": "phrase",
            "word_ids": [],
            "word_texts": [],
            "start_s": float(line["start_s"]),
            "end_s": float(line["end_s"]),
        }
    ]
    words = _timed_words(line)
    minimum_word = float(settings["minimum_word_duration_s"])
    for word in words:
        start = float(word["start_s"])
        end = float(word["end_s"])
        if end - start >= minimum_word:
            candidates.append(
                {
                    "scope": "word",
                    "word_ids": [str(word["word_id"])],
                    "word_texts": [str(word.get("text", ""))],
                    "start_s": start,
                    "end_s": end,
                }
            )
    maximum_span = int(settings["maximum_span_words"])
    for length in range(2, maximum_span + 1):
        for start_index in range(0, len(words) - length + 1):
            selected = words[start_index : start_index + length]
            candidates.append(
                {
                    "scope": "span",
                    "word_ids": [str(word["word_id"]) for word in selected],
                    "word_texts": [str(word.get("text", "")) for word in selected],
                    "start_s": float(selected[0]["start_s"]),
                    "end_s": float(selected[-1]["end_s"]),
                }
            )
    return candidates


def analyze_phrase(
    line: dict[str, Any],
    features: DynamicFeatures,
    settings: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    reviewed = []
    candidates = _candidate_intervals(line, settings)
    for candidate in candidates:
        result = analyze_interval(
            features,
            candidate["start_s"],
            candidate["end_s"],
            settings,
        )
        reviewed.append({**candidate, **result})
    # Phrase-level evidence is mandatory.  A local word envelope alone is not
    # enough because normal syllable attack/release can resemble a dynamic.
    phrase_result = reviewed[0]
    if not phrase_result["accepted"]:
        return None, {"phrase_id": line.get("line_id"), "candidates": reviewed}
    accepted = [
        candidate
        for candidate in reviewed
        if candidate["accepted"]
        and candidate["direction"] == phrase_result["direction"]
    ]
    if not accepted:
        return None, {"phrase_id": line.get("line_id"), "candidates": reviewed}
    accepted.sort(key=lambda item: item["confidence"], reverse=True)
    best = accepted[0]
    conflicting = [
        item
        for item in accepted[1:]
        if item["direction"] != best["direction"]
        and best["confidence"] - item["confidence"]
        <= float(settings["opposite_direction_conflict_margin"])
    ]
    if conflicting:
        return None, {
            "phrase_id": line.get("line_id"),
            "ambiguous": True,
            "candidates": reviewed,
        }
    near_best = [
        item
        for item in accepted
        if best["confidence"] - item["confidence"]
        <= float(settings["narrow_target_confidence_margin"])
    ]
    scope_rank = {"word": 0, "span": 1, "phrase": 2}
    selected = min(
        near_best,
        key=lambda item: (
            scope_rank[item["scope"]],
            item["end_s"] - item["start_s"],
        ),
    )
    direction = selected["direction"]
    target_text = " ".join(selected["word_texts"]).strip()
    if selected["scope"] == "phrase":
        where = "Across this lyric line"
    elif selected["scope"] == "word":
        where = f"On the word “{target_text}”"
    else:
        where = f"Across “{target_text}”"
    if direction == "crescendo":
        practical = "Begin comfortably, then let the sound grow smoothly without pushing."
        reason = "The reference vocal grows steadily through this connected section."
        definition = "A gradual increase in vocal intensity."
    else:
        practical = "Begin comfortably, then taper the sound while keeping pitch and support steady."
        reason = "The reference vocal eases down steadily through this connected section."
        definition = "A gradual decrease in vocal intensity."
    detection = {
        "phrase_id": str(line.get("line_id")),
        "dynamic": direction,
        "confidence": selected["confidence"],
        "scope": selected["scope"],
        "word_ids": selected["word_ids"],
        "target_text": target_text or str(line.get("text", "")),
        "start_s": selected["start_s"],
        "end_s": selected["end_s"],
        "learner_tooltip": {
            "approach": direction.capitalize(),
            "definition": definition,
            "what_to_do": practical,
            "where_to_apply": where,
            "why_it_fits": reason,
        },
        "evidence": selected["evidence"],
        "decision_reason": (
            "A sustained, voiced, uninterrupted loudness contour met every "
            "conservative trend requirement."
        ),
        "experimental": True,
        "accuracy_validated": False,
    }
    return detection, {"phrase_id": line.get("line_id"), "candidates": reviewed}


def build_document(
    project_id: str, settings: dict[str, Any] | None = None
) -> dict[str, Any]:
    settings = settings or load_settings()
    directory = project_directory(project_id)
    audio_path = directory / "working" / "stems" / "vocals.wav"
    alignment_path = directory / "working" / "lyrics" / "word_alignment.json"
    if not audio_path.exists():
        raise FileNotFoundError(f"Vocal stem not found: {audio_path}")
    alignment = load_json(alignment_path)
    features, duration = extract_features(audio_path, settings)
    detections = []
    diagnostics = []
    for line in alignment.get("lines", []):
        if line.get("start_s") is None or line.get("end_s") is None:
            continue
        detection, diagnostic = analyze_phrase(line, features, settings)
        diagnostics.append(diagnostic)
        if detection:
            detections.append(detection)
    counts = {
        "crescendo": sum(item["dynamic"] == "crescendo" for item in detections),
        "decrescendo": sum(item["dynamic"] == "decrescendo" for item in detections),
    }
    return {
        "schema_version": 1,
        "artifact_version": "vocal_dynamics_v1",
        "configuration_id": settings["configuration_id"],
        "created_at_utc": utc_now(),
        "project_id": project_id,
        "source_audio": "working/stems/vocals.wav",
        "source_alignment": "working/lyrics/word_alignment.json",
        "audio_duration_s": round(duration, 4),
        "model": None,
        "method": "conservative_voiced_loudness_contour",
        "thresholds": settings,
        "summary": {
            "phrase_count": len(alignment.get("lines", [])),
            "detected_count": len(detections),
            "crescendo_count": counts["crescendo"],
            "decrescendo_count": counts["decrescendo"],
            "withheld_count": len(diagnostics) - len(detections),
        },
        "phrases": detections,
        "diagnostics": diagnostics,
        "limitations": [
            "This is acoustic evidence, not a trained crescendo label classifier.",
            "Stem-separation artefacts and recording compression can alter loudness contours.",
            "Only strong, smooth, voiced changes are emitted; subtle dynamics are intentionally withheld."
        ],
        "experimental": True,
        "accuracy_validated": False,
    }


def run(project_id: str) -> Path:
    directory = project_directory(project_id)
    output_path = directory / OUTPUT_RELATIVE_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = build_document(project_id)
    atomic_write_json(output_path, document)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect conservative vocal crescendo and decrescendo evidence."
    )
    parser.add_argument("project_id")
    arguments = parser.parse_args()
    output = run(arguments.project_id)
    document = load_json(output)
    summary = document["summary"]
    print(f"Crescendo: {summary['crescendo_count']}")
    print(f"Decrescendo: {summary['decrescendo_count']}")
    print(f"Withheld: {summary['withheld_count']}")
    print(f"Created: {output}")


if __name__ == "__main__":
    main()
