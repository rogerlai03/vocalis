"""Derive a bounded, user-facing vocal-setup estimate from existing evidence.

This module does not change the experimental register detector.  It combines
its raw output with existing acoustic probabilities, phrase voicing, and
singer-relative pitch evidence for presentation only.
"""

from __future__ import annotations

from math import isfinite
from statistics import mean
from typing import Any


SETUP_LABELS = (
    "chest_voice",
    "mixed_voice",
    "head_voice",
    "falsetto",
    "head_or_falsetto_dominant",
)

SETUP_NAMES = {
    "chest_voice": "Chest voice",
    "mixed_voice": "Mixed voice",
    "head_voice": "Head voice",
    "falsetto": "Falsetto",
    "head_or_falsetto_dominant": "Head/Falsetto-dominant",
}

MINIMUM_VOICED_COVERAGE = 0.12
MINIMUM_ACOUSTIC_EVIDENCE = 0.12


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) else None


def _overlap(
    first_start: float,
    first_end: float,
    second_start: float,
    second_end: float,
) -> float:
    return max(0.0, min(first_end, second_end) - max(first_start, second_start))


def _timed_phrase_match(
    line: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Match by timing so stale or shifted phrase IDs cannot mislead us."""

    start = _number(line.get("start_s"))
    end = _number(line.get("end_s"))
    if start is None or end is None or end <= start:
        return None
    matches: list[tuple[float, int, dict[str, Any]]] = []
    for candidate in candidates:
        candidate_start = _number(candidate.get("start_time_s"))
        candidate_end = _number(candidate.get("end_time_s"))
        if (
            candidate_start is None
            or candidate_end is None
            or candidate_end <= candidate_start
        ):
            continue
        overlap = _overlap(start, end, candidate_start, candidate_end)
        if overlap <= 0:
            continue
        line_coverage = overlap / (end - start)
        exact_id = int(
            str(candidate.get("phrase_id")) == str(line.get("line_id"))
        )
        matches.append((line_coverage, exact_id, candidate))
    if not matches:
        return None
    return max(matches, key=lambda item: (item[0], item[1]))[2]


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    remainder = position - lower
    return ordered[lower] * (1.0 - remainder) + ordered[upper] * remainder


def song_pitch_range(notes: list[dict[str, Any]]) -> dict[str, Any]:
    pitches = [
        value
        for note in notes
        if (value := _number(note.get("pitch_midi"))) is not None
    ]
    low = _quantile(pitches, 0.10)
    high = _quantile(pitches, 0.90)
    return {
        "method": "10th_to_90th_percentile_of_detected_song_notes",
        "low_midi": round(low, 3) if low is not None else None,
        "high_midi": round(high, 3) if high is not None else None,
        "note_count": len(pitches),
    }


def phrase_note_evidence(
    line: dict[str, Any],
    notes: list[dict[str, Any]],
    observed_range: dict[str, Any],
) -> dict[str, Any]:
    start = _number(line.get("start_s"))
    end = _number(line.get("end_s"))
    if start is None or end is None or end <= start:
        return {
            "note_count": 0,
            "voiced_coverage": 0.0,
            "mean_pitch_midi": None,
            "song_relative_pitch_position": None,
        }

    intervals: list[tuple[float, float]] = []
    weighted_pitches: list[tuple[float, float]] = []
    for note in notes:
        note_start = _number(note.get("start_time_s"))
        note_end = _number(note.get("end_time_s"))
        pitch = _number(note.get("pitch_midi"))
        if note_start is None or note_end is None or pitch is None:
            continue
        overlap = _overlap(start, end, note_start, note_end)
        if overlap <= 0:
            continue
        intervals.append((max(start, note_start), min(end, note_end)))
        weighted_pitches.append((pitch, overlap))

    merged: list[list[float]] = []
    for interval_start, interval_end in sorted(intervals):
        if not merged or interval_start > merged[-1][1]:
            merged.append([interval_start, interval_end])
        else:
            merged[-1][1] = max(merged[-1][1], interval_end)
    voiced_duration = sum(item[1] - item[0] for item in merged)
    coverage = min(1.0, voiced_duration / (end - start))
    weight = sum(item[1] for item in weighted_pitches)
    mean_pitch = (
        sum(pitch * duration for pitch, duration in weighted_pitches) / weight
        if weight > 0
        else None
    )
    low = _number(observed_range.get("low_midi"))
    high = _number(observed_range.get("high_midi"))
    position = None
    if mean_pitch is not None and low is not None and high is not None and high - low >= 2.0:
        position = min(1.0, max(0.0, (mean_pitch - low) / (high - low)))
    return {
        "note_count": len(weighted_pitches),
        "voiced_coverage": round(coverage, 4),
        "mean_pitch_midi": round(mean_pitch, 3) if mean_pitch is not None else None,
        "song_relative_pitch_position": round(position, 4) if position is not None else None,
    }


def _raw_review_status(raw: dict[str, Any] | None) -> str:
    if not raw:
        return "unavailable"
    return (
        "manual_review_recommended"
        if raw.get("manual_review_recommended", True)
        else "accepted_experimental"
    )


def _acoustic_probabilities(
    raw: dict[str, Any] | None,
    technique: dict[str, Any] | None,
) -> dict[str, float | None]:
    raw_probabilities = (raw or {}).get("probabilities") or {}
    technique_probabilities = (technique or {}).get("probabilities") or {}

    def first(*values: Any) -> float | None:
        for value in values:
            parsed = _number(value)
            if parsed is not None:
                return min(1.0, max(0.0, parsed))
        return None

    return {
        # Chest must have positive evidence from the supplementary classifier.
        "chest_voice": first(raw_probabilities.get("chest")),
        "mixed_voice": first(
            technique_probabilities.get("mixed_voice"),
            raw_probabilities.get("mixed"),
        ),
        # A future true head-voice source can populate this explicitly.
        "head_voice": first(technique_probabilities.get("head_voice")),
        "falsetto": first(
            technique_probabilities.get("falsetto"),
            raw_probabilities.get("head_or_falsetto_dominant"),
        ),
    }


def _pitch_support(label: str, position: float | None) -> float:
    if position is None:
        return 0.5
    bands = {
        "chest_voice": (0.0, 0.50),
        "mixed_voice": (0.20, 0.80),
        "head_voice": (0.50, 1.0),
        "falsetto": (0.50, 1.0),
        "head_or_falsetto_dominant": (0.50, 1.0),
    }
    lower, upper = bands[label]
    if lower <= position <= upper:
        return 1.0
    distance = lower - position if position < lower else position - upper
    return max(0.0, 1.0 - distance / 0.50)


def _candidate_label(
    probabilities: dict[str, float | None]
) -> tuple[str | None, float, float, bool, dict[str, float]]:
    supported = {
        label: value
        for label, value in probabilities.items()
        if value is not None
    }
    if not supported:
        return None, 0.0, 0.0, False, {}
    ranked = sorted(supported.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_score - second_score
    conflict = len(ranked) > 1 and second_score >= 0.28 and margin < 0.08

    head = supported.get("head_voice")
    falsetto = supported.get("falsetto")
    if top_label in {"head_voice", "falsetto"}:
        other_upper = falsetto if top_label == "head_voice" else head
        distinction_supported = (
            top_score >= 0.72
            and margin >= 0.15
            and (other_upper is None or top_score - other_upper >= 0.15)
        )
        if not distinction_supported:
            top_label = "head_or_falsetto_dominant"
    return top_label, top_score, margin, conflict, supported


def _explanation(label: str | None) -> str:
    return {
        "chest_voice": (
            "The acoustic evidence leans toward a thicker, speech-like setup in this performance."
        ),
        "mixed_voice": (
            "This phrase appears to use a balanced, connected setup between heavier and lighter register qualities."
        ),
        "head_voice": (
            "The acoustic evidence supports a lighter but connected upper-register setup in this performance."
        ),
        "falsetto": (
            "Explicit falsetto evidence supports a lighter, airier upper-register setup with less complete closure."
        ),
        "head_or_falsetto_dominant": (
            "The sound appears upper-register dominant, but the current model cannot reliably separate connected head voice from falsetto."
        ),
        None: (
            "There is not enough reliable voiced or acoustic evidence to estimate this phrase's vocal setup."
        ),
    }[label]


def estimate_phrase_setup(
    raw: dict[str, Any] | None,
    technique: dict[str, Any] | None,
    note_evidence: dict[str, Any],
    observed_range: dict[str, Any],
    neighbor_labels: list[str] | None = None,
) -> dict[str, Any]:
    probabilities = _acoustic_probabilities(raw, technique)
    label, top_score, margin, acoustic_conflict, supported = _candidate_label(
        probabilities
    )
    raw_label = str((raw or {}).get("predicted_register") or "unavailable")
    raw_conflict = bool((raw or {}).get("conflict_detected", False))
    raw_review = _raw_review_status(raw)
    coverage = float(note_evidence.get("voiced_coverage") or 0.0)
    position = _number(note_evidence.get("song_relative_pitch_position"))
    neighbors = neighbor_labels or []
    neighbor_consistency = (
        mean(1.0 if item == label else 0.0 for item in neighbors)
        if label and neighbors
        else None
    )
    insufficient = (
        label is None
        or top_score < MINIMUM_ACOUSTIC_EVIDENCE
        or coverage < MINIMUM_VOICED_COVERAGE
        or int(note_evidence.get("note_count") or 0) == 0
    )
    conflict = raw_conflict or acoustic_conflict

    confidence_score = None
    confidence = None
    if not insufficient and label is not None:
        pitch_support = _pitch_support(label, position)
        margin_support = min(1.0, max(0.0, margin / 0.30))
        raw_matches = {
            "chest": "chest_voice",
            "mixed": "mixed_voice",
            "head_or_falsetto_dominant": "head_or_falsetto_dominant",
        }.get(raw_label) == label
        score = (
            0.45 * top_score
            + 0.20 * margin_support
            + 0.15 * coverage
            + 0.10 * pitch_support
            + 0.05 * (neighbor_consistency if neighbor_consistency is not None else 0.5)
            + 0.05 * float(raw_matches)
            - 0.15 * float(conflict)
        )
        confidence_score = round(min(1.0, max(0.0, score)), 4)
        high_supported = (
            confidence_score >= 0.75
            and top_score >= 0.72
            and margin >= 0.15
            and coverage >= 0.45
            and not conflict
            and raw_review != "manual_review_recommended"
            and (technique or {}).get("status") != "review_required"
        )
        medium_supported = (
            confidence_score >= 0.52
            and top_score >= 0.42
            and coverage >= 0.28
            and not conflict
        )
        confidence = "high" if high_supported else "medium" if medium_supported else "low"

    display_name = "Vocal setup unavailable"
    if label is not None and not insufficient:
        base_name = SETUP_NAMES[label]
        display_name = base_name if confidence == "high" else f"Likely {base_name.lower()}"

    distinctions = [
        "Register boundaries differ between singers.",
        "No user-specific vocal range has been collected; this estimates the original performance only.",
    ]
    if label == "head_or_falsetto_dominant":
        distinctions.append(
            "The current evidence cannot reliably distinguish connected head voice from falsetto."
        )
    elif label == "falsetto":
        distinctions.append(
            "Falsetto is separated here only because explicit falsetto evidence is substantially stronger than competing register evidence."
        )
    elif label == "head_voice":
        distinctions.append(
            "Head voice is separated here only when an explicit connected head-voice source is available."
        )

    evidence_summary = {
        "acoustic_probabilities": {
            key: round(value, 4) if value is not None else None
            for key, value in probabilities.items()
        },
        "voiced_coverage": round(coverage, 4),
        "phrase_mean_pitch_midi": note_evidence.get("mean_pitch_midi"),
        "song_relative_pitch_position": position,
        "song_observed_range": observed_range,
        "neighbor_consistency": (
            round(neighbor_consistency, 4)
            if neighbor_consistency is not None
            else None
        ),
        "conflicting_evidence": conflict,
        "source_phrase_status": (technique or {}).get("status"),
        "evidence_sources": [
            source
            for source, present in (
                ("register_fusion", raw is not None),
                ("technique_model_register_heads", technique is not None),
                ("song_relative_pitch", position is not None),
                ("neighbor_phrase_continuity", bool(neighbors)),
            )
            if present
        ],
    }
    return {
        "raw_register_label": raw_label,
        "raw_register_confidence": (raw or {}).get("confidence"),
        "raw_register_conflict": raw_conflict,
        "raw_register_review_status": raw_review,
        "estimated_setup": {
            "available": not insufficient,
            "label": label if not insufficient else None,
            "user_facing_name": display_name,
            "confidence": confidence,
            "confidence_score": confidence_score,
            "short_explanation": _explanation(label if not insufficient else None),
            "evidence_summary": evidence_summary,
            "estimation_method": (
                "existing_acoustic_register_evidence_with_song_relative_pitch_"
                "voiced_coverage_and_neighbor_continuity"
            ),
            "distinction_limitations": distinctions,
        },
    }


def build_vocal_setup_estimates(
    lines: list[dict[str, Any]],
    raw_register_phrases: list[dict[str, Any]],
    technique_phrases: list[dict[str, Any]],
    notes: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    observed_range = song_pitch_range(notes)
    prepared: list[dict[str, Any]] = []
    initial_labels: list[str | None] = []
    for line in lines:
        raw = _timed_phrase_match(line, raw_register_phrases)
        technique = _timed_phrase_match(line, technique_phrases)
        note_evidence = phrase_note_evidence(line, notes, observed_range)
        initial = estimate_phrase_setup(
            raw, technique, note_evidence, observed_range
        )
        label = initial["estimated_setup"]["label"]
        initial_labels.append(label)
        prepared.append(
            {
                "line": line,
                "raw": raw,
                "technique": technique,
                "note_evidence": note_evidence,
            }
        )

    output: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(prepared):
        neighbor_labels = [
            value
            for neighbor_index in (index - 1, index + 1)
            if 0 <= neighbor_index < len(initial_labels)
            if (value := initial_labels[neighbor_index]) is not None
        ]
        estimate = estimate_phrase_setup(
            item["raw"],
            item["technique"],
            item["note_evidence"],
            observed_range,
            neighbor_labels,
        )
        output[str(item["line"].get("line_id"))] = estimate
    return output
