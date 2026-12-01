"""Evidence-based filtering of unsupported machine-generated lyric segments.

This module is deliberately applied only to raw ASR output. Confirmed or
user-corrected lyrics never pass through it.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from app.lyric_text_normalization import analysis_tokens


CONFIG_PATH = (
    Path(__file__).resolve().parent
    / "config"
    / "lyric_hallucination_filter_v1.json"
)


def load_filter_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def interval_overlap(
    first_start: float,
    first_end: float,
    second_start: float,
    second_end: float,
) -> float:
    return max(0.0, min(first_end, second_end) - max(first_start, second_start))


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-9))


def _frame_rms(audio: np.ndarray, frame_length: int = 400, hop: int = 160) -> np.ndarray:
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if audio.size < frame_length:
        return np.asarray([np.sqrt(np.mean(np.square(audio, dtype=np.float64)))])
    values = [
        np.sqrt(np.mean(np.square(audio[start : start + frame_length], dtype=np.float64)))
        for start in range(0, audio.size - frame_length + 1, hop)
    ]
    return np.asarray(values, dtype=np.float32)


def build_acoustic_context(
    audio: np.ndarray,
    sample_rate: int,
    note_intervals: list[tuple[float, float]],
    config: dict[str, Any],
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    frames = _frame_rms(audio)
    if frames.size:
        noise = float(np.percentile(frames, thresholds["energy_noise_percentile"]))
        reference = float(np.percentile(frames, thresholds["energy_reference_percentile"]))
    else:
        noise = 0.0
        reference = 0.0
    return {
        "audio": audio,
        "sample_rate": sample_rate,
        "note_intervals": note_intervals,
        "noise_rms": noise,
        "reference_rms": max(reference, noise + 1e-7),
        "duration_s": len(audio) / float(sample_rate),
    }


def acoustic_evidence(
    start_s: float,
    end_s: float,
    context: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    audio = context["audio"]
    sample_rate = int(context["sample_rate"])
    duration = max(0.001, end_s - start_s)
    start_sample = max(0, int(start_s * sample_rate))
    end_sample = min(len(audio), max(start_sample + 1, int(end_s * sample_rate)))
    segment = audio[start_sample:end_sample]
    frames = _frame_rms(segment)
    segment_rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64)))) if segment.size else 0.0
    noise = float(context["noise_rms"])
    reference = float(context["reference_rms"])
    active_threshold = noise + float(config["thresholds"]["active_frame_fraction"]) * (reference - noise)
    active_frame_ratio = float(np.mean(frames >= active_threshold)) if frames.size else 0.0
    note_overlap_s = sum(
        interval_overlap(start_s, end_s, note_start, note_end)
        for note_start, note_end in context.get("note_intervals", [])
    )
    note_overlap_ratio = min(1.0, note_overlap_s / duration)
    energy_position = min(1.0, max(0.0, (segment_rms - noise) / max(reference - noise, 1e-7)))
    support_score = min(
        1.0,
        0.45 * note_overlap_ratio
        + 0.4 * active_frame_ratio
        + 0.15 * energy_position,
    )
    neighbour_start = max(0, int((start_s - 1.0) * sample_rate))
    neighbour_end = min(len(audio), int((end_s + 1.0) * sample_rate))
    neighbour = audio[neighbour_start:neighbour_end]
    neighbour_rms = float(np.sqrt(np.mean(np.square(neighbour, dtype=np.float64)))) if neighbour.size else 0.0
    status = "supported" if support_score >= config["thresholds"]["strong_acoustic_support"] else (
        "weak" if support_score >= config["thresholds"]["weak_acoustic_support"] else "unsupported"
    )
    return {
        "status": status,
        "support_score": round(support_score, 4),
        "note_activity_overlap_ratio": round(note_overlap_ratio, 4),
        "active_frame_ratio": round(active_frame_ratio, 4),
        "segment_rms_dbfs": round(_dbfs(segment_rms), 3),
        "reference_rms_dbfs": round(_dbfs(reference), 3),
        "neighbour_rms_dbfs": round(_dbfs(neighbour_rms), 3),
        "relative_to_reference_db": round(_dbfs(segment_rms) - _dbfs(reference), 3),
    }


def suspicious_repetition(text: str) -> bool:
    tokens = analysis_tokens(text)
    if not tokens:
        return False
    if len(tokens) >= 6 and len(set(tokens)) / len(tokens) <= 0.34:
        return True
    return any(tokens[index : index + 3] == [tokens[index]] * 3 for index in range(len(tokens) - 2))


def suspicious_pattern(text: str, config: dict[str, Any]) -> str | None:
    for category, patterns in config.get("pattern_categories", {}).items():
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            return str(category)
    if re.fullmatch(r"[\W_]{3,}", text.strip()):
        return "repeated_punctuation"
    return None


def _word_evidence(segment: dict[str, Any]) -> dict[str, Any]:
    start = float(segment.get("start_s", 0.0))
    end = float(segment.get("end_s", start))
    words = segment.get("words") or []
    valid = [
        word for word in words
        if word.get("start_s") is not None
        and word.get("end_s") is not None
        and float(word["end_s"]) >= float(word["start_s"])
        and float(word["start_s"]) >= start - 0.25
        and float(word["end_s"]) <= end + 0.25
    ]
    probabilities = [
        float(word["probability"])
        for word in words
        if word.get("probability") is not None
    ]
    token_count = len(analysis_tokens(str(segment.get("text", ""))))
    duration = max(0.001, end - start)
    return {
        "word_timestamp_count": len(words),
        "valid_word_timestamp_count": len(valid),
        "word_timing_coverage": round(len(valid) / max(1, len(words) or token_count), 4),
        "mean_word_probability": round(mean(probabilities), 4) if probabilities else None,
        "words_per_second": round(token_count / duration, 4),
        "whisperx_alignment_available": False,
    }


def classify_segment(
    segment: dict[str, Any],
    *,
    acoustic: dict[str, Any],
    source_agreement: float | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    weights = config["risk_weights"]
    word = _word_evidence(segment)
    text = str(segment.get("text", "")).strip()
    pattern = suspicious_pattern(text, config)
    repetition = suspicious_repetition(text)
    reasons: list[str] = []
    risk = 0.0
    families: set[str] = set()

    def add(reason: str, family: str) -> None:
        nonlocal risk
        reasons.append(reason)
        risk += float(weights[reason])
        families.add(family)

    support = float(acoustic["support_score"])
    if support < thresholds["weak_acoustic_support"]:
        add("weak_acoustic_support", "acoustic")
        add("very_weak_acoustic_support", "acoustic")
    elif support < thresholds["strong_acoustic_support"]:
        add("weak_acoustic_support", "acoustic")

    no_speech = float(segment.get("no_speech_probability", 0.0))
    if no_speech >= thresholds["high_no_speech_probability"]:
        add("high_no_speech_probability", "whisper")
    if no_speech >= thresholds["very_high_no_speech_probability"]:
        add("very_high_no_speech_probability", "whisper")

    average_log_probability = float(segment.get("average_log_probability", 0.0))
    if average_log_probability <= thresholds["low_average_log_probability"]:
        add("low_average_log_probability", "whisper")
    if average_log_probability <= thresholds["very_low_average_log_probability"]:
        add("very_low_average_log_probability", "whisper")
    if float(segment.get("compression_ratio", 0.0)) >= thresholds["high_compression_ratio"]:
        add("high_compression_ratio", "whisper")
    if word["word_timing_coverage"] < thresholds["minimum_word_timing_coverage"]:
        add("poor_word_timing_support", "alignment")
    if word["mean_word_probability"] is not None and word["mean_word_probability"] < thresholds["low_mean_word_probability"]:
        add("low_mean_word_probability", "alignment")
    if word["words_per_second"] > thresholds["maximum_words_per_second"]:
        add("implausible_word_rate", "timing")
    if repetition:
        add("suspicious_repetition", "language")
    if pattern:
        add("suspicious_language_pattern", "language")
    if source_agreement is not None and source_agreement < thresholds["minimum_source_agreement"]:
        add("low_source_agreement", "source")

    tokens = analysis_tokens(text)
    protected_vocalisation = bool(tokens) and all(
        token in config.get("protected_vocalisations", []) for token in tokens
    )
    independently_strong_audio = (
        float(acoustic.get("active_frame_ratio", 0.0)) >= 0.45
        or float(acoustic.get("relative_to_reference_db", -100.0)) >= -8.0
    )
    strong_support = (
        support >= thresholds["strong_acoustic_support"]
        and independently_strong_audio
        and word["word_timing_coverage"] >= thresholds["strong_word_timing_coverage"]
        and (word["mean_word_probability"] or 0.0) >= thresholds["low_mean_word_probability"]
    )
    reject = risk >= thresholds["rejected_min_risk_score"] and len(families) >= 2
    if strong_support or (protected_vocalisation and support >= thresholds["weak_acoustic_support"]):
        reject = False
    if reject:
        state = "rejected_non_lyric"
    elif risk > thresholds["accepted_max_risk_score"]:
        state = "needs_review"
    else:
        state = "accepted"
    return {
        "state": state,
        "risk_score": round(risk, 4),
        "reasons": reasons,
        "suspicious_pattern_category": pattern,
        "suspicious_repetition": repetition,
        "protected_vocalisation": protected_vocalisation,
        "strong_support_override": strong_support,
        "vocal_activity": acoustic,
        "whisper_quality": {
            "average_log_probability": average_log_probability,
            "no_speech_probability": no_speech,
            "compression_ratio": float(segment.get("compression_ratio", 0.0)),
        },
        "alignment_status": word,
        "source_agreement": source_agreement,
    }


def filter_primary_candidate(
    primary: dict[str, Any],
    *,
    candidates: list[dict[str, Any]],
    acoustic_context: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    filtered = deepcopy(primary)
    accepted_segments: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    secondary_segments = [
        segment
        for candidate in candidates
        if candidate.get("source") != primary.get("source")
        for segment in candidate.get("segments", [])
    ]
    for index, segment in enumerate(primary.get("segments", []), start=1):
        segment_id = str(segment.get("segment_id") or f"raw_{primary.get('source', 'unknown')}_{index:04d}")
        segment["segment_id"] = segment_id
        start = float(segment.get("start_s", 0.0))
        end = float(segment.get("end_s", start))
        overlapping = [
            other for other in secondary_segments
            if interval_overlap(start, end, float(other.get("start_s", 0.0)), float(other.get("end_s", 0.0))) > 0
        ]
        agreement = None
        if overlapping:
            from app.transcribe_project_lyrics import token_agreement
            agreement = max(token_agreement(segment.get("text", ""), other.get("text", "")) for other in overlapping)
        acoustic = acoustic_evidence(start, end, acoustic_context, config)
        decision = classify_segment(
            segment,
            acoustic=acoustic,
            source_agreement=agreement,
            config=config,
        )
        decisions.append({
            "segment_id": segment_id,
            "start_s": start,
            "end_s": end,
            "raw_text": segment.get("text", ""),
            **decision,
        })
        if decision["state"] != "rejected_non_lyric":
            published = deepcopy(segment)
            published["segment_id"] = segment_id
            published["filter_state"] = decision["state"]
            published["review_notice"] = (
                "Possible unclear lyric — please review"
                if decision["state"] == "needs_review"
                else None
            )
            accepted_segments.append(published)
    filtered["segments"] = accepted_segments
    filtered["transcript"] = "\n".join(str(item.get("text", "")).strip() for item in accepted_segments if str(item.get("text", "")).strip())
    filtered["word_count"] = len(analysis_tokens(filtered["transcript"]))
    threshold = float(filtered.get("word_review_threshold", 0.7))
    low_confidence_words = [
        word
        for item in accepted_segments
        for word in item.get("words", [])
        if word.get("probability") is not None
        and float(word["probability"]) < threshold
    ]
    filtered["low_confidence_words"] = low_confidence_words
    filtered["low_confidence_word_count"] = len(low_confidence_words)
    return filtered, decisions
