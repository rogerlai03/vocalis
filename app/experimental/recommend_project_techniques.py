"""Experimental deterministic Stage 5B emotion-aware technique ranking.

This module reads existing experimental and production artefacts but writes only
an experimental recommendation file.  It never modifies project.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from app.ingest_project_audio import load_project


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAXONOMY_PATH = PROJECT_ROOT / "app" / "config" / "recommendation_techniques.json"
SCORING_PATH = PROJECT_ROOT / "app" / "config" / "recommendation_scoring.json"


def clamp(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def position_bucket(value: float | None) -> str:
    if value is None:
        return "middle"
    if value < 0.33:
        return "early"
    if value < 0.67:
        return "middle"
    return "late"


def authoritative_lyrics(emotion: dict[str, Any], quality: dict[str, Any]) -> tuple[str, str]:
    """Prefer corrected quality-gate text without inventing or re-transcribing lyrics."""
    if quality.get("lyrics_source") == "corrected" and str(quality.get("lyrics", "")).strip():
        return str(quality["lyrics"]).strip(), "corrected"
    return str(emotion.get("lyrics", quality.get("lyrics", ""))).strip(), str(
        quality.get("lyrics_source", emotion.get("lyrics_source", "automatic"))
    )


def phrase_eligibility(emotion: dict[str, Any], quality: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons = []
    if not quality.get("recommendation_allowed"):
        reasons.append("lyric-quality gate set recommendation_allowed=false")
    if emotion.get("emotion_status") == "blocked":
        reasons.append("emotion status is blocked")
    return not reasons, reasons


def load_notes(path: Path, source: str = "basic_pitch_quantized") -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            velocity = int(float(row.get("velocity", 0))) if row.get("velocity") not in {None, ""} else None
            result.append(
                {
                    "note_id": row.get("note_id") or f"{source}_note_{index:04d}",
                    "start_time_s": float(row["start_time_s"]),
                    "end_time_s": float(row["end_time_s"]),
                    "duration_s": float(row.get("duration_s") or float(row["end_time_s"]) - float(row["start_time_s"])),
                    "pitch_midi": int(float(row["pitch_midi"])),
                    "pitch_midi_float": float(row.get("pitch_midi_float") or row["pitch_midi"]),
                    "velocity": velocity,
                    "confidence_proxy": round(velocity / 127.0, 4) if velocity is not None else None,
                    "transcription_source": source,
                }
            )
    return result


def phrase_notes(notes: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    return [note for note in notes if overlap(start, end, note["start_time_s"], note["end_time_s"]) > 0]


def _game_transition_agreement(
    left: dict[str, Any],
    right: dict[str, Any],
    game_notes: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    tolerance = thresholds["transition_game_time_tolerance_s"]
    pitch_tolerance = thresholds["transition_game_pitch_tolerance_semitones"]

    def matches(note: dict[str, Any], target: dict[str, Any]) -> bool:
        time_match = overlap(
            target["start_time_s"] - tolerance,
            target["end_time_s"] + tolerance,
            note["start_time_s"],
            note["end_time_s"],
        ) > 0
        return time_match and abs(note["pitch_midi_float"] - target["pitch_midi"]) <= pitch_tolerance

    left_matches = [note for note in game_notes if matches(note, left)]
    right_matches = [note for note in game_notes if matches(note, right)]
    direction = 1 if right["pitch_midi"] > left["pitch_midi"] else -1
    pairs = []
    for game_left in left_matches:
        for game_right in right_matches:
            game_change = game_right["pitch_midi_float"] - game_left["pitch_midi_float"]
            if game_left["note_id"] != game_right["note_id"] and game_change * direction > 0:
                pairs.append((abs(game_change), game_left, game_right))
    if not pairs:
        return {"available": bool(game_notes), "agrees": False, "matched_notes": [], "pitch_interval_semitones": None}
    interval, game_left, game_right = max(pairs, key=lambda item: item[0])
    agrees = interval >= thresholds["transition_minimum_semitones"] - pitch_tolerance
    return {
        "available": True,
        "agrees": agrees,
        "matched_notes": [game_left["note_id"], game_right["note_id"]],
        "pitch_interval_semitones": round(interval, 4),
    }


def transition_features(
    selected: list[dict[str, Any]],
    game_notes: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    ordered = sorted(selected, key=lambda item: (item["start_time_s"], item["end_time_s"]))
    for index, (left, right) in enumerate(zip(ordered, ordered[1:])):
        semitones = abs(right["pitch_midi"] - left["pitch_midi"])
        gap = right["start_time_s"] - left["end_time_s"]
        if not thresholds["transition_minimum_semitones"] <= semitones <= thresholds["transition_maximum_semitones"]:
            continue
        duration = right["end_time_s"] - left["start_time_s"]
        previous = ordered[index - 1] if index > 0 else None
        following = ordered[index + 2] if index + 2 < len(ordered) else None
        fragmentation_risk = (
            left["duration_s"] < thresholds["transition_minimum_note_duration_s"]
            or right["duration_s"] < thresholds["transition_minimum_note_duration_s"]
            or (
                previous is not None
                and previous["pitch_midi"] == left["pitch_midi"]
                and left["start_time_s"] - previous["end_time_s"] <= thresholds["transition_maximum_unvoiced_gap_s"]
            )
            or (
                following is not None
                and following["pitch_midi"] == right["pitch_midi"]
                and following["start_time_s"] - right["end_time_s"] <= thresholds["transition_maximum_unvoiced_gap_s"]
            )
        )
        confidence_values = [
            value for value in (left.get("confidence_proxy"), right.get("confidence_proxy")) if value is not None
        ]
        confidence = min(confidence_values) if confidence_values else None
        game = _game_transition_agreement(left, right, game_notes, thresholds)
        blocking_reasons = []
        if gap > thresholds["transition_maximum_unvoiced_gap_s"]:
            blocking_reasons.append("unvoiced or silent gap exceeds configured maximum")
        if duration < thresholds["transition_minimum_duration_s"]:
            blocking_reasons.append("transition duration is too short")
        if fragmentation_risk:
            blocking_reasons.append("adjacent short or same-pitch notes indicate possible fragmentation")
        if confidence is not None and confidence < thresholds["transition_minimum_confidence_proxy"]:
            blocking_reasons.append("note-transcription confidence proxy is too low")
        if game["available"] and thresholds["require_game_agreement_when_available"] and not game["agrees"]:
            blocking_reasons.append("GAME does not provide supporting transition agreement")
        reliability = "reliable" if not blocking_reasons else "uncertain"
        transitions.append(
            {
                "from_note_id": left["note_id"],
                "to_note_id": right["note_id"],
                "from_pitch_midi": left["pitch_midi"],
                "to_pitch_midi": right["pitch_midi"],
                "pitch_interval_semitones": semitones,
                "transition_duration_s": round(duration, 4),
                "gap_s": round(gap, 4),
                "continuity_evidence": {
                    "temporally_connected": gap <= thresholds["transition_maximum_gap_s"],
                    "fragmentation_risk": fragmentation_risk,
                    "confidence_proxy": confidence,
                    "game_agreement": game,
                },
                "transcription_source": "basic_pitch_quantized",
                "reliability_status": reliability,
                "blocking_reasons": blocking_reasons,
                "start_time_s": left["start_time_s"],
                "end_time_s": right["end_time_s"],
            }
        )
    return transitions


def musical_evidence(
    all_notes: list[dict[str, Any]],
    game_notes: list[dict[str, Any]],
    phrase: dict[str, Any],
    previous_phrase: dict[str, Any] | None,
    next_phrase: dict[str, Any] | None,
    thresholds: dict[str, Any],
    tempo_bpm: float | None,
) -> dict[str, Any]:
    start = float(phrase["start_time_s"])
    end = float(phrase["end_time_s"])
    duration = max(0.001, end - start)
    selected = phrase_notes(all_notes, start, end)
    clipped_durations = [overlap(start, end, note["start_time_s"], note["end_time_s"]) for note in selected]
    pitches = [note["pitch_midi"] for note in selected]
    pre_gap = max(0.0, start - float(previous_phrase["end_time_s"])) if previous_phrase else None
    post_gap = max(0.0, float(next_phrase["start_time_s"]) - end) if next_phrase else None
    transition_candidates = transition_features(selected, game_notes, thresholds)
    return {
        "tempo_bpm": tempo_bpm,
        "beat_duration_s": round(60.0 / tempo_bpm, 4) if tempo_bpm and tempo_bpm > 0 else None,
        "phrase_duration_s": round(duration, 4),
        "note_count": len(selected),
        "note_coverage_ratio": round(clamp(sum(clipped_durations) / duration), 4),
        "maximum_note_duration_s": round(max(clipped_durations, default=0.0), 4),
        "minimum_pitch_midi": min(pitches) if pitches else None,
        "maximum_pitch_midi": max(pitches) if pitches else None,
        "mean_pitch_midi": round(sum(pitches) / len(pitches), 3) if pitches else None,
        "pitch_range_semitones": max(pitches) - min(pitches) if pitches else None,
        "pre_phrase_breathing_space_s": round(pre_gap, 4) if pre_gap is not None else None,
        "post_phrase_breathing_space_s": round(post_gap, 4) if post_gap is not None else None,
        "notes": selected,
        "pitch_transition_candidates": transition_candidates,
        "meaningful_pitch_transitions": [
            item for item in transition_candidates if item["reliability_status"] == "reliable"
        ],
    }


def alignment_quality(aligned_words: list[dict[str, Any]]) -> float:
    usable = [item for item in aligned_words if item.get("start_time_s") is not None and item.get("end_time_s") is not None]
    if not aligned_words or not usable:
        return 0.0
    scores = [float(item.get("alignment_score") or 0.0) for item in usable]
    return clamp((len(usable) / len(aligned_words)) * (sum(scores) / len(scores)))


def cue_evidence(text: str, semantic_cues: dict[str, list[str]]) -> dict[str, list[str]]:
    tokens = set(words(text))
    result = {
        cue: sorted(tokens.intersection(cue_words))
        for cue, cue_words in semantic_cues.items()
        if tokens.intersection(cue_words)
    }
    if "?" in text:
        result.setdefault("question", []).append("?")
    return result


def emotional_fit(
    emotion: dict[str, Any], profile: dict[str, Any], component_weights: dict[str, float]
) -> tuple[float, dict[str, Any]]:
    normalized = emotion.get("normalized_emotion_scores") or {}
    affinity = profile["emotion_affinity"]
    total_probability = sum(float(value) for value in normalized.values())
    label_fit = (
        sum(float(probability) * float(affinity.get(label, 0.4)) for label, probability in normalized.items())
        / total_probability
        if total_probability > 0
        else 0.0
    )
    valence = emotion.get("valence")
    arousal = emotion.get("arousal")
    target = profile["vad_target"]
    if valence is None or arousal is None:
        vad_fit = 0.0
    else:
        distance = math.sqrt((float(valence) - target["valence"]) ** 2 + (float(arousal) - target["arousal"]) ** 2)
        vad_fit = clamp(1.0 - distance / math.sqrt(2.0))
    score = component_weights["normalized_labels"] * label_fit + component_weights["valence_arousal_similarity"] * vad_fit
    return clamp(score), {
        "primary_emotion": emotion.get("primary_emotion"),
        "secondary_emotions": emotion.get("secondary_emotions", []),
        "normalized_emotion_scores": normalized,
        "valence": valence,
        "arousal": arousal,
        "emotional_intensity": emotion.get("emotional_intensity"),
        "emotion_confidence": emotion.get("confidence", 0.0),
        "label_affinity_fit": round(label_fit, 4),
        "valence_arousal_fit": round(vad_fit, 4),
    }


def semantic_fit(
    lyric_text: str,
    emotion: dict[str, Any],
    profile: dict[str, Any],
    config: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    cues = cue_evidence(lyric_text, config["semantic_cues"])
    affinities = profile["semantic_affinity"]
    matched_affinities = [float(affinities[cue]) for cue in cues if cue in affinities]
    cue_fit = sum(matched_affinities) / len(matched_affinities) if matched_affinities else 0.0
    salient = emotion.get("salient_words", [])
    salient_strength = clamp(
        sum(float(item.get("salience_score", 0.0)) for item in salient)
        / config["thresholds"]["salience_normalization_score"]
    )
    position = position_bucket(
        (emotion.get("contextual_input", {}).get("song_position") or {}).get("normalized_song_position")
    )
    position_fit = float(profile["position_affinity"].get(position, 0.5))
    weights = config["component_weights"]["semantic_fit"]
    score = (
        weights["base_score"]
        + weights["cue_affinity"] * cue_fit
        + weights["salient_word_strength"] * salient_strength
        + weights["song_position_affinity"] * position_fit
    )
    return clamp(score), {
        "lyrics": lyric_text,
        "matched_semantic_cues": cues,
        "cue_affinity_fit": round(cue_fit, 4),
        "salient_words": salient,
        "salient_word_strength": round(salient_strength, 4),
        "song_position_bucket": position,
        "song_position_fit": round(position_fit, 4),
    }


def requirement_score(
    requirement: str,
    minimum_duration: float,
    musical: dict[str, Any],
    aligned_words: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> tuple[float, bool, list[str]]:
    maximum_note = float(musical["maximum_note_duration_s"])
    phrase_duration = float(musical["phrase_duration_s"])
    coverage = float(musical["note_coverage_ratio"])
    note_count = int(musical["note_count"])
    reasons: list[str] = []
    if requirement in {"sustained_note", "long_sustained_note"}:
        required = max(minimum_duration, 0.8 if requirement == "long_sustained_note" else minimum_duration)
        score = clamp(maximum_note / max(required, 0.001))
        feasible = maximum_note >= required
        if not feasible:
            reasons.append(f"maximum note duration {maximum_note:.3f}s is below {required:.3f}s")
        return score, feasible, reasons
    if requirement == "long_phrase":
        required = max(minimum_duration, 1.5)
        duration_fit = clamp(phrase_duration / required)
        score = 0.7 * duration_fit + 0.3 * coverage
        feasible = phrase_duration >= required and coverage >= 0.2
        if phrase_duration < required:
            reasons.append(f"phrase duration {phrase_duration:.3f}s is below {required:.3f}s")
        if coverage < 0.2:
            reasons.append("insufficient voiced-note coverage")
        return clamp(score), feasible, reasons
    if requirement == "pitch_transition":
        count = len(musical["meaningful_pitch_transitions"])
        feasible = count > 0
        if not feasible:
            reasons.append("no meaningful pitch transition satisfies the configured interval and gap limits")
        return (1.0 if feasible else 0.0), feasible, reasons
    if requirement == "aligned_onset":
        reliable_words = [
            item for item in aligned_words
            if item.get("start_time_s") is not None
            and float(item.get("alignment_score") or 0.0) >= thresholds["word_target_alignment_score"]
        ]
        feasible = note_count > 0 and bool(reliable_words)
        if not reliable_words:
            reasons.append("no reliably aligned word onset")
        if note_count == 0:
            reasons.append("no overlapping note onset")
        return clamp(0.5 * coverage + (0.5 if reliable_words else 0.0)), feasible, reasons
    if requirement in {"voiced_phrase", "sustain_or_phrase"}:
        duration_fit = clamp(max(maximum_note, phrase_duration * coverage) / max(minimum_duration, 0.1))
        feasible = note_count > 0 and coverage > 0.1
        if not feasible:
            reasons.append("insufficient voiced-note evidence")
        return clamp(0.6 * duration_fit + 0.4 * coverage), feasible, reasons
    return (0.0, False, [f"unknown musical requirement: {requirement}"])


def word_note_evidence(
    word: dict[str, Any], notes: list[dict[str, Any]], minimum_duration: float
) -> tuple[float, list[dict[str, Any]]]:
    start = float(word["start_time_s"])
    end = float(word["end_time_s"])
    overlapping = phrase_notes(notes, start, end)
    maximum = max((overlap(start, end, item["start_time_s"], item["end_time_s"]) for item in overlapping), default=0.0)
    return clamp(maximum / max(minimum_duration, 0.1)), overlapping


def choose_target(
    technique: dict[str, Any],
    profile: dict[str, Any],
    emotion: dict[str, Any],
    quality: dict[str, Any],
    musical: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any] | None, float, list[str]]:
    thresholds = config["thresholds"]
    targets = set(technique["suitable_targets"])
    aligned = emotion.get("aligned_words", [])
    notes = musical["notes"]
    minimum_duration = float(technique["minimum_useful_note_duration_s"])
    salience_by_index = {
        int(item["word_index"]): item
        for item in emotion.get("salient_words", [])
        if float(item.get("salience_score", 0.0)) >= thresholds["minimum_salience_score"]
    }
    word_weights = config["component_weights"]["word_target"]
    candidates = []
    if "word" in targets:
        for word in aligned:
            index = int(word.get("word_index", -1))
            salience = salience_by_index.get(index)
            if not salience or word.get("start_time_s") is None or word.get("end_time_s") is None:
                continue
            alignment = float(word.get("alignment_score") or 0.0)
            duration = float(word["end_time_s"]) - float(word["start_time_s"])
            if alignment < thresholds["word_target_alignment_score"]:
                continue
            if duration < thresholds["minimum_word_duration_s"]:
                continue
            word_tokens = words(str(word.get("word", "")))
            if not word_tokens or len(word_tokens[0]) < thresholds["minimum_word_characters"]:
                continue
            note_fit, overlapping = word_note_evidence(word, notes, minimum_duration)
            requirement = profile["musical_requirement"]
            if requirement in {"sustained_note", "long_sustained_note"} and note_fit < 1.0:
                continue
            if requirement == "pitch_transition":
                transitions = [
                    item for item in musical["meaningful_pitch_transitions"]
                    if overlap(float(word["start_time_s"]), float(word["end_time_s"]), item["start_time_s"], item["end_time_s"]) > 0
                ]
                if not transitions:
                    continue
            if requirement == "aligned_onset":
                onset_close = any(
                    abs(note["start_time_s"] - float(word["start_time_s"])) <= thresholds["onset_word_tolerance_s"]
                    for note in overlapping
                )
                if not onset_close:
                    continue
            salience_fit = clamp(float(salience["salience_score"]) / thresholds["salience_normalization_score"])
            score = (
                word_weights["alignment_quality"] * alignment
                + word_weights["note_overlap"] * note_fit
                + word_weights["salience_strength"] * salience_fit
            )
            candidates.append(
                (
                    score,
                    {
                        "target_type": "word",
                        "target": str(word.get("word", "")),
                        "target_word_index": index,
                        "target_note_id": None,
                        "target_start_time_s": float(word["start_time_s"]),
                        "target_end_time_s": float(word["end_time_s"]),
                        "alignment_score": alignment,
                        "salience_score": float(salience["salience_score"]),
                    },
                )
            )
    if candidates:
        score, target = max(candidates, key=lambda item: (item[0], -item[1]["target_word_index"]))
        return target, clamp(score), []

    if "phrase" in targets:
        quality_score = float(quality.get("transcript_quality_score", 0.0))
        score = clamp(0.55 + 0.25 * alignment_quality(aligned) + 0.2 * quality_score)
        return {
            "target_type": "phrase",
            "target": str(quality.get("lyrics") or emotion.get("lyrics", "")),
            "target_word_index": None,
            "target_note_id": None,
            "target_start_time_s": float(emotion["start_time_s"]),
            "target_end_time_s": float(emotion["end_time_s"]),
            "alignment_score": round(alignment_quality(aligned), 4),
            "salience_score": None,
        }, score, []

    if "note" in targets and notes and float(quality.get("transcript_quality_score", 0.0)) >= thresholds["note_target_lyric_quality_score"]:
        eligible_notes = [note for note in notes if note["duration_s"] >= minimum_duration]
        if profile["musical_requirement"] == "aligned_onset":
            phrase_start = float(emotion["start_time_s"])
            eligible_notes = sorted(notes, key=lambda note: abs(note["start_time_s"] - phrase_start))[:1]
        if eligible_notes:
            note = max(eligible_notes, key=lambda item: item["duration_s"])
            duration_fit = clamp(note["duration_s"] / max(minimum_duration, 0.1))
            weights = config["component_weights"]["note_target"]
            score = (
                weights["lyric_quality"] * float(quality["transcript_quality_score"])
                + weights["duration_fit"] * duration_fit
                + weights["phrase_note_coverage"] * float(musical["note_coverage_ratio"])
            )
            return {
                "target_type": "note",
                "target": f"MIDI {note['pitch_midi']}",
                "target_word_index": None,
                "target_note_id": note["note_id"],
                "target_start_time_s": note["start_time_s"],
                "target_end_time_s": note["end_time_s"],
                "alignment_score": None,
                "salience_score": None,
            }, clamp(score), []
    return None, 0.0, ["no sufficiently reliable target at an allowed granularity"]


def model_or_rule_evidence(
    technique: dict[str, Any], emotion: dict[str, Any]
) -> tuple[float, dict[str, Any]]:
    support = technique["current_model_support"]
    context = emotion.get("preserved_non_nlp_context", {})
    technique_context = context.get("technique", {})
    register_context = context.get("register", {})
    label = support.get("model_label")
    probability = (technique_context.get("probabilities") or {}).get(label) if label else None
    register_match = None
    if technique["internal_id"] in {"mixed_voice", "head_or_falsetto_dominant"}:
        register_match = register_context.get("predicted_register") == technique["internal_id"]
        if register_match:
            probability = max(float(probability or 0.0), float(register_context.get("confidence") or 0.0))
    if support.get("detectable"):
        score = 0.4 + 0.6 * float(probability or 0.0)
    else:
        score = 0.5
    return clamp(score), {
        "current_model_detectable": bool(support.get("detectable")),
        "model_label": label,
        "observed_probability": round(float(probability), 4) if probability is not None else None,
        "register_prediction_match": register_match,
        "evidence_level": technique["evidence_level"],
    }


def evidence_quality(
    technique: dict[str, Any], emotion: dict[str, Any], quality: dict[str, Any], config: dict[str, Any]
) -> tuple[float, dict[str, Any]]:
    alignment = alignment_quality(emotion.get("aligned_words", []))
    model_score, model_details = model_or_rule_evidence(technique, emotion)
    emotion_confidence = clamp(float(emotion.get("confidence", 0.0)))
    if emotion.get("primary_emotion") == "ambiguous":
        emotion_confidence *= config["thresholds"]["ambiguous_emotion_evidence_multiplier"]
    components = {
        "transcript_quality": clamp(float(quality.get("transcript_quality_score", 0.0))),
        "emotion_confidence": emotion_confidence,
        "word_alignment_quality": alignment,
        "model_or_rule_evidence": model_score,
    }
    weights = config["component_weights"]["evidence_quality"]
    score = sum(weights[name] * value for name, value in components.items())
    return clamp(score), {**{key: round(value, 4) for key, value in components.items()}, **model_details}


def register_technique_gate(
    technique_id: str,
    emotion: dict[str, Any],
    musical: dict[str, Any],
    config: dict[str, Any],
) -> tuple[float, bool, dict[str, Any], list[str]]:
    settings = config["register_evidence_thresholds"]
    register = emotion.get("preserved_non_nlp_context", {}).get("register", {}) or {}
    predicted = register.get("predicted_register", "unavailable")
    probabilities = register.get("probabilities") or {}
    probability_key = "mixed" if technique_id == "mixed_voice" else technique_id
    expected_decision = "mixed" if technique_id == "mixed_voice" else technique_id
    probability = float(probabilities.get(probability_key, 0.0))
    competitors = [
        float(value) for label, value in probabilities.items()
        if label in {"chest", "mixed", "mixed_voice", "head_or_falsetto_dominant"}
        and label != probability_key
    ]
    competing_probability = max(competitors, default=0.0)
    margin = probability - competing_probability
    threshold = float(settings[technique_id])
    reasons = []
    if predicted in {"uncertain", "unavailable", None}:
        reasons.append(f"register result is {predicted}")
    if settings["require_matching_register_decision"] and predicted != expected_decision:
        reasons.append(f"register decision '{predicted}' does not match {technique_id}")
    if settings["block_manual_review"] and bool(register.get("manual_review_recommended", True)):
        reasons.append("register evidence requires manual review")
    if settings["block_conflicting_evidence"] and bool(register.get("conflict_detected", False)):
        reasons.append("register evidence is conflicting")
    if probability < threshold:
        reasons.append(f"register probability {probability:.4f} is below {threshold:.4f}")
    if margin < settings["minimum_probability_margin"]:
        reasons.append(
            f"register probability margin {margin:.4f} is below {settings['minimum_probability_margin']:.4f}"
        )
    if musical["note_coverage_ratio"] < settings["minimum_voiced_coverage"]:
        reasons.append(
            f"voiced coverage {musical['note_coverage_ratio']:.4f} is below {settings['minimum_voiced_coverage']:.4f}"
        )
    evidence = {
        "required_register": technique_id,
        "predicted_register": predicted,
        "probability": round(probability, 4),
        "probability_threshold": threshold,
        "strongest_competing_probability": round(competing_probability, 4),
        "probability_margin": round(margin, 4),
        "minimum_probability_margin": settings["minimum_probability_margin"],
        "manual_review_recommended": register.get("manual_review_recommended", True),
        "conflict_detected": register.get("conflict_detected", False),
        "voiced_coverage": musical["note_coverage_ratio"],
        "minimum_voiced_coverage": settings["minimum_voiced_coverage"],
        "reliability_status": "reliable" if not reasons else "blocked",
        "blocking_reasons": reasons,
    }
    return clamp(probability), not reasons, evidence, reasons


def straight_tone_gate(
    emotion: dict[str, Any],
    semantic_score: float,
    semantic_evidence: dict[str, Any],
    musical: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, dict[str, Any], list[str]]:
    thresholds = config["thresholds"]
    cues = set(semantic_evidence.get("matched_semantic_cues", {}))
    positive_cues = sorted(cues.intersection(config["straight_tone_positive_cues"]))
    primary = emotion.get("primary_emotion")
    sustained_reason = (
        musical["maximum_note_duration_s"] >= thresholds["straight_tone_minimum_sustained_duration_s"]
        or musical["note_coverage_ratio"] >= thresholds["straight_tone_minimum_phrase_note_coverage"]
    )
    expressive_reason = primary in {"sadness", "loneliness", "regret", "confidence"}
    positive_reasons = []
    if positive_cues:
        positive_reasons.append(f"semantic cues support deliberate delivery: {', '.join(positive_cues)}")
    if expressive_reason:
        positive_reasons.append(f"accepted non-ambiguous emotion '{primary}' supports a restrained or direct contrast")
    if sustained_reason:
        positive_reasons.append("phrase contains a musically suitable sustained note or voiced span")
    reasons = []
    if not sustained_reason:
        reasons.append("no sustained note or sufficiently voiced phrase supports straight tone")
    if primary == "ambiguous" and semantic_score < thresholds["straight_tone_minimum_semantic_fit"]:
        reasons.append("ambiguous emotion has weak semantic support for straight tone")
    if primary == "ambiguous" and not positive_cues:
        reasons.append("ambiguous phrase has no positive restraint, distance, clarity, contrast or negation cue")
    if not positive_cues and not expressive_reason:
        reasons.append("no positive expressive reason supports straight tone")
    evidence = {
        "primary_emotion": primary,
        "semantic_fit_score": round(semantic_score, 4),
        "minimum_semantic_fit": thresholds["straight_tone_minimum_semantic_fit"],
        "positive_semantic_cues": positive_cues,
        "sustained_musical_reason": sustained_reason,
        "positive_reasons": positive_reasons,
        "reliability_status": "supported" if not reasons else "blocked",
        "blocking_reasons": reasons,
    }
    return not reasons, evidence, reasons


def candidate_score(
    technique: dict[str, Any],
    profile: dict[str, Any],
    emotion: dict[str, Any],
    quality: dict[str, Any],
    lyric_text: str,
    musical: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    emotional, emotion_evidence = emotional_fit(
        emotion, profile, config["component_weights"]["emotional_fit"]
    )
    semantic, semantic_evidence = semantic_fit(lyric_text, emotion, profile, config)
    musical_score, hard_feasible, musical_rejections = requirement_score(
        profile["musical_requirement"],
        float(technique["minimum_useful_note_duration_s"]),
        musical,
        emotion.get("aligned_words", []),
        thresholds,
    )
    target, target_score, target_rejections = choose_target(
        technique, profile, emotion, quality, musical, config
    )
    evidence, evidence_details = evidence_quality(technique, emotion, quality, config)
    technique_gate_evidence: dict[str, Any] = {"reliability_status": "not_required", "blocking_reasons": []}
    technique_gate_rejections: list[str] = []
    technique_id = technique["internal_id"]
    if technique_id in {"mixed_voice", "head_or_falsetto_dominant"}:
        register_score, register_feasible, technique_gate_evidence, technique_gate_rejections = register_technique_gate(
            technique_id, emotion, musical, config
        )
        musical_score = min(musical_score, register_score)
        hard_feasible = hard_feasible and register_feasible
    elif technique_id == "straight_tone":
        straight_feasible, technique_gate_evidence, technique_gate_rejections = straight_tone_gate(
            emotion, semantic, semantic_evidence, musical, config
        )
        hard_feasible = hard_feasible and straight_feasible
    components = {
        "emotional_fit_score": emotional,
        "semantic_fit_score": semantic,
        "musical_feasibility_score": musical_score,
        "target_feasibility_score": target_score,
        "evidence_quality_score": evidence,
    }
    weight_names = {
        "emotional_fit_score": "emotional_fit",
        "semantic_fit_score": "semantic_fit",
        "musical_feasibility_score": "musical_feasibility",
        "target_feasibility_score": "target_feasibility",
        "evidence_quality_score": "evidence_quality",
    }
    raw = sum(config["score_weights"][weight_names[name]] * value for name, value in components.items())
    penalties: dict[str, float] = {}
    if emotion.get("emotion_status") == "provisional":
        penalties["provisional_emotion"] = thresholds["provisional_emotion_penalty"]
    if emotion.get("primary_emotion") == "ambiguous":
        penalties["ambiguous_emotion"] = thresholds["ambiguous_emotion_penalty"]
        if technique_id == "straight_tone":
            penalties["straight_tone_ambiguity"] = thresholds["straight_tone_ambiguity_penalty"]
    if semantic < thresholds["straight_tone_minimum_semantic_fit"] and technique_id == "straight_tone":
        penalties["weak_semantic_evidence"] = thresholds["weak_semantic_evidence_penalty"]
    if technique["evidence_level"] == "expert-rule only":
        penalties["expert_rule_only"] = thresholds["expert_rule_only_penalty"]
    final = clamp(raw - sum(penalties.values()))
    rejection_reasons = musical_rejections + target_rejections + technique_gate_rejections
    rejection_categories: list[str] = []
    if any("duration" in reason for reason in musical_rejections):
        rejection_categories.append("duration_insufficient")
    if any("duration" not in reason for reason in musical_rejections):
        rejection_categories.append("musical_evidence_insufficient")
    if target_rejections:
        rejection_categories.append("timing_or_target_insufficient")
    if technique_gate_rejections:
        rejection_categories.append(
            "register_evidence_insufficient"
            if technique_id in {"mixed_voice", "head_or_falsetto_dominant"}
            else "straight_tone_positive_reason_insufficient"
        )
    if evidence < thresholds["minimum_component_evidence"]:
        rejection_reasons.append("evidence quality is below the configured component threshold")
        rejection_categories.append("evidence_quality_insufficient")
    if final < thresholds["minimum_recommendation_score"]:
        rejection_reasons.append("final suitability score is below the configured recommendation threshold")
        rejection_categories.append("suitability_below_threshold")
    eligible = hard_feasible and target is not None and evidence >= thresholds["minimum_component_evidence"] and final >= thresholds["minimum_recommendation_score"]
    return {
        "technique_id": technique["internal_id"],
        "user_facing_technique_name": technique["user_facing_name"],
        "eligible": eligible,
        "selected": False,
        "final_suitability_score": round(final, 4),
        **{name: round(value, 4) for name, value in components.items()},
        "weighted_score_before_penalties": round(raw, 4),
        "penalties": {name: round(value, 4) for name, value in penalties.items()},
        "target": target,
        "emotion_evidence": emotion_evidence,
        "salient_word_evidence": emotion.get("salient_words", []),
        "semantic_evidence": semantic_evidence,
        "musical_evidence": {key: value for key, value in musical.items() if key != "notes"},
        "evidence_quality_details": evidence_details,
        "technique_gate_evidence": technique_gate_evidence,
        "decision_reasons": [],
        "rejection_reasons": rejection_reasons,
        "rejection_categories": sorted(set(rejection_categories)),
        "provisional": emotion.get("emotion_status") == "provisional",
        "support_status": "expert-rule-only" if technique["evidence_level"] == "expert-rule only" else "model-supported",
        "alternative_technique_ids": [],
        "compatible_techniques": technique.get("compatible_techniques", []),
    }


def group_for(technique_id: str, groups: list[list[str]]) -> set[str]:
    return next((set(group) for group in groups if technique_id in group), {technique_id})


def same_target(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_target = left.get("target") or {}
    right_target = right.get("target") or {}
    return (
        left_target.get("target_type") == right_target.get("target_type")
        and left_target.get("target") == right_target.get("target")
        and round(float(left_target.get("target_start_time_s") or -1), 3)
        == round(float(right_target.get("target_start_time_s") or -1), 3)
        and round(float(left_target.get("target_end_time_s") or -1), 3)
        == round(float(right_target.get("target_end_time_s") or -1), 3)
    )


def are_alternatives(left_id: str, right_id: str, groups: list[list[str]]) -> bool:
    return any(left_id in group and right_id in group for group in groups)


def rank_candidates(
    candidates: list[dict[str, Any]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    ranked = sorted(candidates, key=lambda item: (-item["final_suitability_score"], item["technique_id"]))
    selected = []
    maximum = int(config["thresholds"]["maximum_recommendation_count"])
    for candidate in ranked:
        if not candidate["eligible"] or len(selected) >= maximum:
            continue
        relationship = "primary"
        alternative_to = None
        can_combine = False
        combination_reason = None
        related = next(
            (
                item for item in selected
                if are_alternatives(
                    item["technique_id"], candidate["technique_id"],
                    config["alternative_technique_groups"],
                )
            ),
            None,
        )
        exact_target = next((item for item in selected if same_target(item, candidate)), None)
        if related is not None:
            relationship = "alternative"
            alternative_to = related["technique_id"]
            combination_reason = "These techniques are configured as alternative interpretations, not simultaneous instructions."
        elif exact_target is not None:
            compatible = (
                candidate["technique_id"] in exact_target.get("compatible_techniques", [])
                or exact_target["technique_id"] in candidate.get("compatible_techniques", [])
            )
            if compatible:
                relationship = "compatible"
                alternative_to = exact_target["technique_id"]
                can_combine = True
                combination_reason = "The Stage 5A taxonomy explicitly allows these techniques to combine on this target."
            else:
                candidate["rejection_reasons"].append(
                    f"same target already has primary technique {exact_target['technique_id']} and no compatibility rule"
                )
                candidate["rejection_categories"].append("same_target_conflict")
                candidate["eligible"] = False
                continue
        candidate["selected"] = True
        candidate["rank"] = len(selected) + 1
        candidate["relationship"] = relationship
        candidate["alternative_to"] = alternative_to
        candidate["can_combine"] = can_combine
        candidate["combination_reason"] = combination_reason
        candidate["decision_reasons"] = [
            "all five score components met the configured deterministic threshold",
            f"musical requirement '{candidate['musical_evidence'].get('requirement', 'configured profile')}' was feasible",
        ]
        alternatives = sorted(
            item["technique_id"]
            for item in ranked
            if item["technique_id"] != candidate["technique_id"]
            and are_alternatives(
                candidate["technique_id"], item["technique_id"],
                config["alternative_technique_groups"],
            )
            and item["final_suitability_score"] >= config["thresholds"]["minimum_recommendation_score"] - 0.08
        )
        candidate["alternative_technique_ids"] = alternatives
        selected.append(candidate)
    return selected


def recommendation_record(
    project_id: str, phrase_id: str, candidate: dict[str, Any]
) -> dict[str, Any]:
    target = candidate["target"] or {}
    return {
        "project_id": project_id,
        "phrase_id": phrase_id,
        "technique_id": candidate["technique_id"],
        "user_facing_technique_name": candidate["user_facing_technique_name"],
        "rank": candidate["rank"],
        "final_suitability_score": candidate["final_suitability_score"],
        "emotional_fit_score": candidate["emotional_fit_score"],
        "semantic_fit_score": candidate["semantic_fit_score"],
        "musical_feasibility_score": candidate["musical_feasibility_score"],
        "target_feasibility_score": candidate["target_feasibility_score"],
        "evidence_quality_score": candidate["evidence_quality_score"],
        "target_type": target.get("target_type"),
        "target": target.get("target"),
        "target_word_index": target.get("target_word_index"),
        "target_note_id": target.get("target_note_id"),
        "target_start_time_s": target.get("target_start_time_s"),
        "target_end_time_s": target.get("target_end_time_s"),
        "emotion_evidence": candidate["emotion_evidence"],
        "salient_word_evidence": candidate["salient_word_evidence"],
        "semantic_evidence": candidate["semantic_evidence"],
        "musical_evidence": candidate["musical_evidence"],
        "evidence_quality_details": candidate["evidence_quality_details"],
        "weighted_score_before_penalties": candidate["weighted_score_before_penalties"],
        "penalties": candidate["penalties"],
        "decision_reasons": candidate["decision_reasons"],
        "provisional": candidate["provisional"],
        "support_status": candidate["support_status"],
        "alternative_technique_ids": candidate["alternative_technique_ids"],
        "relationship": candidate["relationship"],
        "alternative_to": candidate["alternative_to"],
        "can_combine": candidate["can_combine"],
        "combination_reason": candidate["combination_reason"],
        "technique_gate_evidence": candidate["technique_gate_evidence"],
    }


def recommend_project(project_id: str) -> tuple[dict[str, Any], Path]:
    started = time.perf_counter()
    project_directory, _, _ = load_project(project_id)
    project_json = project_directory / "project.json"
    emotion_directory = project_directory / "working" / "analysis" / "emotion"
    emotion_path = emotion_directory / "emotion_analysis_goemotions_experimental.json"
    quality_path = emotion_directory / "lyric_quality_gate.json"
    note_path = project_directory / "working" / "analysis" / "notes" / "quantized_notes.csv"
    tempo_path = project_directory / "working" / "analysis" / "tempo_analysis.json"
    register_path = project_directory / "working" / "analysis" / "registers" / "register_analysis_experimental.json"
    game_path = (
        project_directory / "working" / "analysis" / "notes" / "game" / "boundary_aware"
        / "game_notes_boundary_aware.csv"
    )
    if not game_path.exists():
        game_path = project_directory / "working" / "analysis" / "notes" / "game" / "game_notes.csv"
    baseline_path = (
        project_directory / "working" / "analysis" / "recommendations"
        / "technique_recommendations_stage5b_experimental.json"
    )
    protected_sources = {
        "project_json": project_json,
        "emotion": emotion_path,
        "lyric_quality": quality_path,
        "notes": note_path,
        "tempo": tempo_path,
        "register": register_path,
        "game_notes": game_path,
        "stage5b_baseline": baseline_path,
    }
    source_hashes_before = {
        name: file_sha256(path) for name, path in protected_sources.items() if path.exists()
    }
    emotion_data = load_json(emotion_path)
    quality_data = load_json(quality_path)
    taxonomy = load_json(TAXONOMY_PATH)
    config = load_json(SCORING_PATH)
    notes = load_notes(note_path)
    game_notes = load_notes(game_path, source="game_boundary_aware") if game_path.exists() else []
    tempo_data = load_json(tempo_path) if tempo_path.exists() else {}
    register_data = load_json(register_path) if register_path.exists() else {}
    register_by_phrase = {item["phrase_id"]: item for item in register_data.get("phrases", [])}
    baseline_data = load_json(baseline_path) if baseline_path.exists() else None
    tempo_bpm = tempo_data.get("estimated_bpm")
    quality_by_phrase = {item["phrase_id"]: item for item in quality_data.get("phrases", [])}
    techniques = {item["internal_id"]: item for item in taxonomy["techniques"]}
    active_ids = [
        technique_id for technique_id in config["technique_profiles"]
        if technique_id in techniques and technique_id not in config["inactive_techniques"]
    ]
    emotion_phrases = emotion_data.get("phrases", [])
    phrase_results = []
    rejection_counts: Counter[str] = Counter()
    rejection_category_counts: Counter[str] = Counter()
    for index, emotion in enumerate(emotion_phrases):
        emotion = json.loads(json.dumps(emotion))
        phrase_id = emotion["phrase_id"]
        full_register = register_by_phrase.get(phrase_id)
        if full_register is not None:
            emotion.setdefault("preserved_non_nlp_context", {})["register"] = full_register
        quality = quality_by_phrase.get(phrase_id)
        if quality is None:
            raise RuntimeError(f"Missing lyric-quality result for {phrase_id}")
        lyric_text, lyric_source = authoritative_lyrics(emotion, quality)
        allowed, blocked_reasons = phrase_eligibility(emotion, quality)
        previous_phrase = emotion_phrases[index - 1] if index else None
        next_phrase = emotion_phrases[index + 1] if index + 1 < len(emotion_phrases) else None
        musical = musical_evidence(
            notes, game_notes, emotion, previous_phrase, next_phrase,
            config["thresholds"], tempo_bpm,
        )
        candidates = []
        if allowed:
            for technique_id in active_ids:
                candidate = candidate_score(
                    techniques[technique_id], config["technique_profiles"][technique_id],
                    emotion, quality, lyric_text, musical, config,
                )
                candidate["musical_evidence"]["requirement"] = config["technique_profiles"][technique_id]["musical_requirement"]
                candidates.append(candidate)
                for reason in candidate["rejection_reasons"]:
                    rejection_counts[reason] += 1
                for category in candidate["rejection_categories"]:
                    rejection_category_counts[category] += 1
        selected = rank_candidates(candidates, config) if allowed else []
        recommendations = [recommendation_record(project_id, phrase_id, item) for item in selected]
        phrase_results.append(
            {
                "project_id": project_id,
                "phrase_id": phrase_id,
                "lyrics": lyric_text,
                "lyrics_source": lyric_source,
                "start_time_s": emotion["start_time_s"],
                "end_time_s": emotion["end_time_s"],
                "transcript_quality_status": quality.get("transcript_quality_status"),
                "emotion_status": emotion.get("emotion_status"),
                "recommendation_allowed": allowed,
                "provisional": emotion.get("emotion_status") == "provisional",
                "eligibility_reasons": blocked_reasons,
                "recommendation_count": len(recommendations),
                "recommendations": recommendations,
                "candidate_evaluations": candidates,
            }
        )
    source_hashes_after = {
        name: file_sha256(path) for name, path in protected_sources.items() if path.exists()
    }
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("An existing production or experimental source artefact changed during recommendation inference.")
    recommendation_count_distribution = Counter(item["recommendation_count"] for item in phrase_results)
    technique_distribution = Counter(
        recommendation["technique_id"]
        for phrase in phrase_results for recommendation in phrase["recommendations"]
    )
    target_distribution = Counter(
        recommendation["target_type"]
        for phrase in phrase_results for recommendation in phrase["recommendations"]
    )
    relationship_distribution = Counter(
        recommendation["relationship"]
        for phrase in phrase_results for recommendation in phrase["recommendations"]
    )
    current_total = sum(recommendation_count_distribution[key] * key for key in recommendation_count_distribution)
    baseline_comparison = None
    if baseline_data is not None:
        baseline_summary = baseline_data.get("summary", {})
        baseline_techniques = baseline_summary.get("technique_distribution", {})
        baseline_counts = baseline_summary.get("recommendation_count_distribution", {})
        baseline_total = sum(int(key) * int(value) for key, value in baseline_counts.items())
        baseline_comparison = {
            "baseline_output": str(baseline_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "total_recommendations_before": baseline_total,
            "total_recommendations_after": current_total,
            "register_recommendations_removed": (
                int(baseline_techniques.get("mixed_voice", 0))
                + int(baseline_techniques.get("head_or_falsetto_dominant", 0))
                - technique_distribution.get("mixed_voice", 0)
                - technique_distribution.get("head_or_falsetto_dominant", 0)
            ),
            "glide_recommendations_removed": int(baseline_techniques.get("portamento_glide", 0)) - technique_distribution.get("portamento_glide", 0),
            "straight_tone_recommendations_removed": int(baseline_techniques.get("straight_tone", 0)) - technique_distribution.get("straight_tone", 0),
            "zero_recommendation_phrases_before": int(baseline_counts.get("0", 0)),
            "zero_recommendation_phrases_after": recommendation_count_distribution.get(0, 0),
        }
    elapsed = time.perf_counter() - started
    output = {
        "schema_version": 1,
        "status": "experimental_not_production",
        "project_id": project_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "taxonomy_id": taxonomy["taxonomy_id"],
        "scoring_configuration_id": config["configuration_id"],
        "scoring_configuration_path": str(SCORING_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "active_techniques": active_ids,
        "inactive_techniques": config["inactive_techniques"],
        "summary": {
            "phrase_count": len(phrase_results),
            "eligible_phrase_count": sum(item["recommendation_allowed"] for item in phrase_results),
            "blocked_phrase_count": sum(not item["recommendation_allowed"] for item in phrase_results),
            "recommendation_count_distribution": {str(key): value for key, value in sorted(recommendation_count_distribution.items())},
            "technique_distribution": dict(sorted(technique_distribution.items())),
            "target_distribution": dict(sorted(target_distribution.items())),
            "relationship_distribution": dict(sorted(relationship_distribution.items())),
            "provisional_recommendation_count": sum(
                recommendation["provisional"] for phrase in phrase_results for recommendation in phrase["recommendations"]
            ),
            "candidate_rejection_reasons": dict(rejection_counts.most_common()),
            "candidate_rejection_categories": dict(rejection_category_counts.most_common()),
        },
        "runtime": {"seconds": round(elapsed, 4), "device": "cpu_deterministic_rules"},
        "comparison_to_stage5b": baseline_comparison,
        "source_paths": {
            "emotion": str(emotion_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "lyric_quality": str(quality_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "notes": str(note_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "tempo": str(tempo_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "register": str(register_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if register_path.exists() else None,
            "game_notes": str(game_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if game_path.exists() else None,
            "taxonomy": str(TAXONOMY_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
        "production_integrity": {
            "source_sha256_before": source_hashes_before,
            "source_sha256_after": source_hashes_after,
            "unchanged": source_hashes_before == source_hashes_after,
        },
        "phrases": phrase_results,
        "limitations": config["limitations"] + [
            "Recommendation scores have not been evaluated against expert pedagogical judgements.",
            "No Feeling/Image/Try/Why coaching prose is generated in Stage 5B.",
        ],
    }
    output_directory = project_directory / "working" / "analysis" / "recommendations"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "technique_recommendations_stage5b1_experimental.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return output, output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    args = parser.parse_args()
    output, output_path = recommend_project(args.project_id)
    summary = output["summary"]
    print(f"Project: {args.project_id}")
    print(f"Eligible phrases: {summary['eligible_phrase_count']}/{summary['phrase_count']}")
    print(f"Recommendations per phrase: {summary['recommendation_count_distribution']}")
    print(f"Technique distribution: {summary['technique_distribution']}")
    print(f"Target distribution: {summary['target_distribution']}")
    print(f"Provisional recommendations: {summary['provisional_recommendation_count']}")
    print(f"Runtime: {output['runtime']['seconds']:.4f}s")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
