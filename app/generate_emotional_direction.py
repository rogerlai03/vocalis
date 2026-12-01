"""Compose grounded Stage 6E emotional direction from existing evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import soundfile as sf

from app.project_workflow import (
    PROJECT_ROOT,
    atomic_write_json,
    project_directory,
    utc_now,
)


CONFIG_PATH = PROJECT_ROOT / "app/config/emotional_direction_v2.json"
OUTPUT_RELATIVE_PATH = Path(
    "working/analysis/guidance/emotional_direction_v2/"
    "emotional_direction_v2.json"
)
REPORT_RELATIVE_PATH = Path(
    "working/analysis/guidance/emotional_direction_v2/"
    "emotional_direction_quality_report.json"
)
SOURCE_RELATIVE_PATHS = {
    "alignment": Path("working/lyrics/word_alignment.json"),
    "emotion": Path(
        "working/analysis/emotion/"
        "emotion_analysis_goemotions_experimental.json"
    ),
    "learner_guidance": Path(
        "working/analysis/guidance/learner_v1/learner_guidance_v1.json"
    ),
    "vocal_coaching": Path(
        "working/analysis/guidance/vocal_coaching_v1/vocal_coaching_v1.json"
    ),
    "recommendations": Path(
        "working/analysis/recommendations/"
        "technique_recommendations_stage5b1_experimental.json"
    ),
    "technique": Path(
        "working/analysis/techniques/technique_analysis.json"
    ),
    "melisma": Path("working/analysis/notation/melisma_notation_v1.json"),
    "notes": Path("working/analysis/notes/quantized_notes.csv"),
    "vocals": Path("working/stems/vocals.wav"),
    "music_analysis": Path("working/analysis/music_analysis.json"),
}


def load_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _clamp(value: Any, default: float = 0.0) -> float:
    return max(0.0, min(1.0, _number(value, default)))


def _tokens(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text or "").lower().replace("’", "'"))


def _normalised(text: Any) -> str:
    return " ".join(_tokens(text))


def _limited(text: str, maximum: int) -> str:
    words = text.strip().split()
    if len(words) <= maximum:
        return text.strip()
    return " ".join(words[:maximum]).rstrip(" ,;:-.!?") + "."


def _stable_choice(values: list[str], seed: str) -> str:
    if len(values) == 1:
        return values[0]
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return values[int.from_bytes(digest[:2], "big") % len(values)]


def _phrase_index(
    document: dict[str, Any], key: str = "phrase_id"
) -> dict[str, dict[str, Any]]:
    return {
        str(item.get(key)): item
        for item in document.get("phrases", [])
        if item.get(key) is not None
    }


def _technique_index(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("phrase_id")): item
        for item in document.get("phrase_mappings", [])
        if item.get("phrase_id") is not None
    }


def _technique_labels(technique: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    for item in technique.get("labels", []) or []:
        label = item.get("label") if isinstance(item, dict) else item
        if label:
            labels.add(str(label))
    return labels


def _read_notes(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {
                **row,
                "start": _number(row.get("start_time_s")),
                "end": _number(row.get("end_time_s")),
                "duration": _number(row.get("duration_s")),
                "pitch": _number(row.get("pitch_midi")),
            }
            for row in csv.DictReader(handle)
        ]


def _phrase_notes(
    notes: list[dict[str, Any]], start: float, end: float
) -> list[dict[str, Any]]:
    return [note for note in notes if note["end"] > start and note["start"] < end]


def _musical_features(
    notes: list[dict[str, Any]], start: float, end: float
) -> dict[str, Any]:
    selected = _phrase_notes(notes, start, end)
    if not selected:
        return {
            "note_count": 0,
            "pitch_direction": "unknown",
            "pitch_range_semitones": 0.0,
            "maximum_note_duration_s": 0.0,
            "sustained_note": False,
            "mean_pitch_midi": None,
        }
    pitches = [note["pitch"] for note in selected]
    difference = pitches[-1] - pitches[0]
    direction = "rising" if difference >= 2 else "falling" if difference <= -2 else "steady"
    maximum_duration = max(note["duration"] for note in selected)
    return {
        "note_count": len(selected),
        "pitch_direction": direction,
        "pitch_range_semitones": round(max(pitches) - min(pitches), 3),
        "maximum_note_duration_s": round(maximum_duration, 4),
        "sustained_note": maximum_duration >= 0.75,
        "mean_pitch_midi": round(sum(pitches) / len(pitches), 3),
    }


def _audio_segments(
    path: Path, lines: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    audio, sample_rate = sf.read(path, always_2d=True)
    mono = np.mean(audio.astype(np.float32), axis=1)
    raw: list[tuple[str, float, float, float]] = []
    for line in lines:
        start = max(0, int(_number(line.get("start_s")) * sample_rate))
        end = min(len(mono), int(_number(line.get("end_s")) * sample_rate))
        segment = mono[start:end]
        if not len(segment):
            raw.append((str(line.get("line_id")), 0.0, 0.0, 0.0))
            continue
        midpoint = len(segment) // 2
        rms = float(np.sqrt(np.mean(np.square(segment)) + 1e-12))
        first = float(np.sqrt(np.mean(np.square(segment[:midpoint])) + 1e-12)) if midpoint else rms
        second = float(np.sqrt(np.mean(np.square(segment[midpoint:])) + 1e-12)) if midpoint else rms
        raw.append((str(line.get("line_id")), rms, first, second))
    reference = median([item[1] for item in raw if item[1] > 0]) or 1.0
    output: dict[str, dict[str, Any]] = {}
    for phrase_id, rms, first, second in raw:
        relative = rms / reference if reference else 1.0
        change = (second - first) / max(first, 1e-8)
        output[phrase_id] = {
            "relative_rms": round(relative, 4),
            "half_to_half_energy_change": round(change, 4),
            "intensity_class": "quiet" if relative < 0.78 else "strong" if relative > 1.25 else "moderate",
            "dynamic_direction": "building" if change > 0.18 else "releasing" if change < -0.18 else "steady",
            "method": "phrase_rms_relative_to_song_median",
        }
    return output


def _is_short_vocalisation(text: str, config: dict[str, Any]) -> bool:
    tokens = _tokens(text)
    allowed = set(config["short_vocalisations"])
    return bool(tokens) and len(tokens) <= 4 and all(token in allowed for token in tokens)


def _incomplete_phrase(text: str) -> bool:
    tokens = _tokens(text)
    if len(tokens) <= 2:
        return True
    return bool(tokens and tokens[0] in {"and", "but", "so", "cause", "because"} and len(tokens) <= 5)


def _score_map(emotion: dict[str, Any], config: dict[str, Any]) -> dict[str, float]:
    scores = emotion.get("normalized_emotion_scores") or {}
    return {
        label: _clamp(scores.get(label))
        for label in config["emotion_families"]
    }


def fuse_emotions(
    *,
    current: dict[str, Any],
    previous: dict[str, Any] | None,
    following: dict[str, Any] | None,
    lyrics: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    scores = _score_map(current, config)
    non_neutral = {
        label: value
        for label, value in scores.items()
        if label != "neutral_or_ambiguous"
    }
    primary = max(non_neutral, key=non_neutral.get)
    primary_score = non_neutral[primary]
    context_used = False
    if primary_score < thresholds["specific_emotion_minimum"] or _incomplete_phrase(lyrics):
        weight = thresholds["context_weight_for_incomplete_phrase"]
        context_maps = [
            _score_map(item, config)
            for item in (previous, following)
            if item
        ]
        if context_maps:
            context_used = True
            for label in non_neutral:
                neighbour = sum(item[label] for item in context_maps) / len(context_maps)
                non_neutral[label] = min(1.0, non_neutral[label] + weight * neighbour)
            primary = max(non_neutral, key=non_neutral.get)
            primary_score = non_neutral[primary]

    insufficient = primary_score < thresholds["specific_emotion_minimum"]
    suppressed: list[dict[str, Any]] = []
    secondary: str | None = None
    if not insufficient:
        candidates = sorted(
            (
                (label, value)
                for label, value in non_neutral.items()
                if label != primary
                and value >= thresholds["secondary_absolute_minimum"]
                and value >= primary_score * thresholds["secondary_relative_minimum"]
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        compatible = set(config["compatible_blends"].get(primary, []))
        conflicts = {frozenset(pair) for pair in config["conflicting_pairs"]}
        contrast = bool(set(_tokens(lyrics)).intersection({"but", "yet", "still", "though"}))
        for label, value in candidates:
            pair = frozenset((primary, label))
            if pair in conflicts and not (contrast and value >= primary_score * 0.75):
                suppressed.append({"label": label, "reason": "contradictory_secondary_suppressed"})
                continue
            if label in compatible or (pair in conflicts and contrast):
                secondary = label
                break
            suppressed.append({"label": label, "reason": "incompatible_secondary_suppressed"})
    return {
        "primary": None if insufficient else primary,
        "secondary": secondary,
        "primary_score": round(primary_score, 4),
        "scores_after_context": {key: round(value, 4) for key, value in non_neutral.items()},
        "insufficient": insufficient,
        "context_used": context_used,
        "suppressed_conflicts": suppressed,
    }


def delivery_character(
    emotion: dict[str, Any],
    musical: dict[str, Any],
    audio: dict[str, Any],
    technique: dict[str, Any],
    recommendation: dict[str, Any],
    coaching: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    intensity_value = _clamp(emotion.get("emotional_intensity"), 0.5)
    if audio.get("intensity_class") == "strong":
        intensity_value = min(1.0, intensity_value + 0.12)
    elif audio.get("intensity_class") == "quiet":
        intensity_value = max(0.0, intensity_value - 0.12)
    if audio.get("dynamic_direction") == "building":
        intensity_value = min(1.0, intensity_value + 0.06)
    recommendation_ids = [
        str(item.get("technique_id"))
        for item in recommendation.get("recommendations", []) or []
    ]
    coaching_id = str(
        (coaching.get("suggested_learner_approach") or {}).get(
            "technique_id"
        )
        or ""
    )
    if "belt" in recommendation_ids or coaching_id == "belt":
        intensity_value = min(1.0, intensity_value + 0.08)
    thresholds = config["thresholds"]
    intensity = "restrained" if intensity_value < thresholds["low_intensity"] else "strong" if intensity_value >= thresholds["high_intensity"] else "moderate"
    movement = audio.get("dynamic_direction") or "steady"
    if "crescendo" in recommendation_ids:
        movement = "building"
    elif "decrescendo" in recommendation_ids:
        movement = "releasing"
    if movement == "steady" and musical.get("pitch_direction") == "rising":
        movement = "building"
    elif movement == "steady" and musical.get("pitch_direction") == "falling":
        movement = "releasing"
    urgency = "urgent" if intensity == "strong" and movement == "building" else "controlled" if intensity != "restrained" else "open"
    labels = _technique_labels(technique)
    if coaching_id in {"breathy_tone", "vibrato"}:
        labels.add("breathy" if coaching_id == "breathy_tone" else "vibrato")
    warmth = "high" if labels.intersection({"breathy", "vibrato"}) else "low" if labels.intersection({"belt", "pharyngeal"}) else "medium"
    return (
        {
            "intensity": intensity,
            "movement": movement,
            "warmth": warmth,
            "urgency": urgency,
        },
        {
            "fused_intensity": round(intensity_value, 4),
            "audio": audio,
            "musical": musical,
            "detected_labels": sorted(labels),
            "recommendation_ids": recommendation_ids,
            "stage6d_approach": coaching_id or None,
        },
    )


def compose_direction(
    fusion: dict[str, Any],
    delivery: dict[str, str],
    phrase_id: str,
    config: dict[str, Any],
) -> tuple[str, str]:
    if fusion["insufficient"]:
        core = _stable_choice(config["fallback"]["emotional_cores"], phrase_id + "fallback_core")
        quality = _stable_choice(config["fallback"]["delivery_qualities"], phrase_id + "fallback_delivery")
        return _limited(f"{core} {quality}", 7), "foundational"
    primary = fusion["primary"]
    core = config["emotion_families"][primary]["core"]
    if delivery["intensity"] == "restrained":
        modifier = _stable_choice(config["delivery_modifiers"]["intensity"]["restrained"], phrase_id + "restraint")
    elif delivery["urgency"] == "urgent":
        modifier = _stable_choice(config["delivery_modifiers"]["urgency"]["urgent"], phrase_id + "urgency")
    elif delivery["intensity"] == "strong":
        modifier = _stable_choice(config["delivery_modifiers"]["intensity"]["strong"], phrase_id + "strength")
    else:
        modifier = _stable_choice(config["delivery_modifiers"]["intensity"]["moderate"], phrase_id + "moderate")
    text = f"{modifier} {core}"
    secondary = fusion.get("secondary")
    if secondary:
        text += f" with {config['blend_shades'][secondary]}"
    return _limited(text, config["word_limits"]["emotional_intention_max"]), "specific"


def _grounded_important_words(
    emotion: dict[str, Any], lyrics: str, previous: str | None,
    following: str | None, config: dict[str, Any],
) -> list[str]:
    current_tokens = set(_tokens(lyrics))
    context_tokens = current_tokens | set(_tokens(previous)) | set(_tokens(following))
    output: list[str] = []
    for item in sorted(
        emotion.get("salient_words", []) or [],
        key=lambda value: _number(value.get("salience_score")),
        reverse=True,
    ):
        word = str(item.get("word") or "").strip()
        token = _normalised(word)
        if token and token in context_tokens and token not in output:
            output.append(word)
        if len(output) >= config["word_limits"]["important_words"]:
            break
    return output


def _music_reason(
    delivery: dict[str, str], musical: dict[str, Any],
    technique: dict[str, Any], config: dict[str, Any],
) -> tuple[str, str]:
    components = config["why_components"]["music"]
    if delivery["movement"] == "building":
        return components["building"], "dynamic_build"
    if delivery["movement"] == "releasing":
        return components["releasing"], "dynamic_release"
    if musical.get("pitch_direction") == "rising":
        return components["rising"], "rising_pitch"
    if musical.get("pitch_direction") == "falling":
        return components["falling"], "falling_pitch"
    if _number(musical.get("pitch_range_semitones")) >= config["thresholds"]["wide_pitch_range_semitones"]:
        return components["wide"], "wide_pitch_range"
    if musical.get("sustained_note"):
        return components["sustained"], "sustained_note"
    labels = _technique_labels(technique)
    if "breathy" in labels:
        return components["breathy"], "breathy_detection"
    if "straight_tone" in labels:
        return components["straight"], "straight_tone_detection"
    if delivery["intensity"] == "restrained":
        return components["quiet"], "restrained_delivery"
    if delivery["intensity"] == "strong":
        return components["strong"], "strong_delivery"
    return components["default"], "connected_delivery"


def compose_why(
    *, important_words: list[str], core: str, music_reason: str,
    short_vocalisation: bool, vocalisation_reason: str | None,
    config: dict[str, Any], seed: str,
) -> str:
    if short_vocalisation:
        sentence = f"This vocalisation has no fixed lyric meaning; {vocalisation_reason}."
    elif len(important_words) >= 2:
        frames = [
            f'The words "{important_words[0]}" and "{important_words[1]}" carry {core}, while {music_reason}.',
            f'"{important_words[0]}" and "{important_words[1]}" focus the line on {core}; {music_reason}.',
            f'{core.capitalize()} comes through in "{important_words[0]}" and "{important_words[1]}", while {music_reason}.',
        ]
        sentence = _stable_choice(frames, seed + "|".join(important_words) + core + music_reason)
    elif important_words:
        frames = [
            f'The word "{important_words[0]}" carries {core}, while {music_reason}.',
            f'"{important_words[0]}" anchors the line in {core}; {music_reason}.',
            f'{core.capitalize()} centres on "{important_words[0]}", while {music_reason}.',
        ]
        sentence = _stable_choice(frames, seed + important_words[0] + core + music_reason)
    else:
        frames = [
            f"The lyric carries {core}, while {music_reason}.",
            f"The phrase centres on {core}; {music_reason}.",
            f"The line suggests {core}, and {music_reason}.",
        ]
        sentence = _stable_choice(frames, seed + core + music_reason)
    return _limited(sentence, config["word_limits"]["why_this_fits"])


def build_phrase_direction(
    *, phrase_id: str, lyrics: str, previous_lyrics: str | None,
    next_lyrics: str | None, emotion: dict[str, Any],
    previous_emotion: dict[str, Any] | None,
    next_emotion: dict[str, Any] | None,
    musical: dict[str, Any], audio: dict[str, Any],
    technique: dict[str, Any], melismas: list[dict[str, Any]],
    recommendation: dict[str, Any], coaching: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    short = _is_short_vocalisation(lyrics, config)
    delivery, delivery_evidence = delivery_character(
        emotion, musical, audio, technique, recommendation, coaching, config
    )
    if short:
        role = "melisma" if melismas else "sustained" if musical.get("sustained_note") else delivery["movement"]
        intention = config["vocalisation"]["cores"].get(role, config["vocalisation"]["cores"]["steady"])
        status = "vocalisation_role_only"
        fusion = {"primary": None, "secondary": None, "insufficient": True, "context_used": True, "suppressed_conflicts": []}
        important: list[str] = []
        core = "an expressive continuation"
        vocalisation_reason = config["vocalisation"]["why_components"].get(role, config["vocalisation"]["why_components"]["steady"])
        why = compose_why(important_words=important, core=core, music_reason="", short_vocalisation=True, vocalisation_reason=vocalisation_reason, config=config, seed=phrase_id)
        music_reason_id = f"vocalisation_{role}"
    else:
        fusion = fuse_emotions(current=emotion, previous=previous_emotion, following=next_emotion, lyrics=lyrics, config=config)
        intention, status = compose_direction(fusion, delivery, phrase_id, config)
        important = _grounded_important_words(emotion, lyrics, previous_lyrics, next_lyrics, config)
        primary = fusion.get("primary")
        core = config["emotion_families"][primary]["core"] if primary else "a clear, natural focus"
        music_reason, music_reason_id = _music_reason(delivery, musical, technique, config)
        why = compose_why(important_words=important, core=core, music_reason=music_reason, short_vocalisation=False, vocalisation_reason=None, config=config, seed=phrase_id)
    forbidden = [item for item in config["forbidden_learner_phrases"] if item.lower() in (intention + " " + why).lower()]
    if forbidden:
        raise RuntimeError(f"Forbidden learner wording generated for {phrase_id}: {forbidden}")
    return {
        "phrase_id": phrase_id,
        "lyric_text": lyrics,
        "emotional_intention": intention,
        "important_words": important,
        "why_this_fits": why,
        "emotional_delivery_intensity": delivery["intensity"],
        "delivery_character": delivery,
        "short_vocalisation": short,
        "direction_status": status,
        "internal_confidence": {
            "state": "insufficient_evidence" if fusion.get("insufficient") else "supported",
            "goemotions_confidence": emotion.get("confidence"),
            "lyric_quality": emotion.get("transcript_quality_score"),
        },
        "emotion_evidence": {
            "primary": fusion.get("primary"),
            "secondary": fusion.get("secondary"),
            "context_used": fusion.get("context_used"),
            "suppressed_conflicts": fusion.get("suppressed_conflicts", []),
            "original_primary": emotion.get("primary_emotion"),
        },
        "audio_evidence": delivery_evidence,
        "explanation_evidence": {
            "grounded_words": important,
            "music_reason": music_reason_id,
        },
        "phrase_context": {
            "song_position": emotion.get("contextual_input", {}).get(
                "song_position"
            ),
            "previous_phrase": previous_lyrics,
            "next_phrase": next_lyrics,
        },
        "warnings": ["semantic_detail_withheld_for_vocalisation"] if short else [],
        "goemotions_only_direction": (
            config["emotion_families"].get(str(emotion.get("primary_emotion")), config["emotion_families"]["neutral_or_ambiguous"])["core"]
        ),
        "repeat": {
            "repeated_from_phrase_id": None,
            "central_emotion_preserved": False,
            "intensity_changed_for_music": False,
        },
    }


def apply_repeat_consistency(
    phrases: list[dict[str, Any]], config: dict[str, Any]
) -> None:
    first_by_text: dict[str, dict[str, Any]] = {}
    for phrase in phrases:
        key = _normalised(phrase["lyric_text"])
        source = first_by_text.get(key)
        if not source:
            first_by_text[key] = phrase
            continue
        phrase["repeat"]["repeated_from_phrase_id"] = source["phrase_id"]
        phrase["emotion_evidence"]["primary"] = source["emotion_evidence"]["primary"]
        phrase["emotion_evidence"]["secondary"] = source["emotion_evidence"]["secondary"]
        current_audio = phrase["audio_evidence"]
        source_audio = source["audio_evidence"]
        current_music = current_audio["musical"]
        source_music = source_audio["musical"]
        pitch_change = abs(_number(current_music.get("pitch_range_semitones")) - _number(source_music.get("pitch_range_semitones")))
        energy_change = abs(_number(current_audio["audio"].get("relative_rms"), 1) - _number(source_audio["audio"].get("relative_rms"), 1))
        technique_changed = current_audio.get("detected_labels") != source_audio.get("detected_labels")
        meaningful = (
            pitch_change >= config["thresholds"]["meaningful_repeat_pitch_change_semitones"]
            or energy_change >= config["thresholds"]["meaningful_repeat_energy_change"]
            or technique_changed
            or phrase["delivery_character"]["movement"] != source["delivery_character"]["movement"]
        )
        phrase["repeat"]["central_emotion_preserved"] = True
        phrase["repeat"]["intensity_changed_for_music"] = meaningful
        if not meaningful:
            phrase["emotional_intention"] = source["emotional_intention"]
            phrase["why_this_fits"] = source["why_this_fits"]
            phrase["delivery_character"] = dict(source["delivery_character"])
        else:
            fusion = {
                "primary": source["emotion_evidence"]["primary"],
                "secondary": source["emotion_evidence"]["secondary"],
                "insufficient": source["direction_status"] == "foundational",
            }
            phrase["emotional_intention"], _ = compose_direction(
                fusion, phrase["delivery_character"], phrase["phrase_id"],
                config,
            )


def quality_report(document: dict[str, Any]) -> dict[str, Any]:
    phrases = document["phrases"]
    distribution = Counter(item["emotional_intention"] for item in phrases)
    repeated = [item for item in phrases if item["repeat"]["repeated_from_phrase_id"]]
    why_lengths = [len(item["why_this_fits"].split()) for item in phrases]
    unsupported = sum(
        any(word not in set(_tokens(item["lyric_text"])) for word in map(_normalised, item["important_words"]))
        for item in phrases
    )
    return {
        "schema_version": 1,
        "artifact_version": "emotional_direction_quality_report_v2",
        "project_id": document["project_id"],
        "total_phrases": len(phrases),
        "emotional_intention_distribution": dict(distribution),
        "unique_emotional_directions": len(distribution),
        "most_repeated_directions": [
            {"direction": key, "count": count}
            for key, count in distribution.most_common(10)
        ],
        "goemotions_only_vs_fused_difference_count": sum(
            _normalised(item["emotional_intention"])
            != _normalised(item["goemotions_only_direction"])
            for item in phrases
        ),
        "emotion_family_change_from_context_count": sum(
            bool(item["emotion_evidence"].get("context_used"))
            and item["emotion_evidence"].get("primary")
            != item["emotion_evidence"].get("original_primary")
            for item in phrases
        ),
        "multilabel_blend_count": sum(
            bool(item["emotion_evidence"].get("secondary"))
            for item in phrases
        ),
        "delivery_modified_direction_count": sum(
            _normalised(item["emotional_intention"])
            != _normalised(item["goemotions_only_direction"])
            for item in phrases
        ),
        "weak_evidence_fallback_count": sum(item["direction_status"] == "foundational" for item in phrases),
        "short_vocalisation_count": sum(item["short_vocalisation"] for item in phrases),
        "repeated_phrase_count": len(repeated),
        "repeated_central_emotion_preserved_count": sum(item["repeat"]["central_emotion_preserved"] for item in repeated),
        "repeat_intensity_change_count": sum(item["repeat"]["intensity_changed_for_music"] for item in repeated),
        "unsupported_lyric_claim_count": unsupported,
        "average_why_this_fits_word_count": round(sum(why_lengths) / len(why_lengths), 2) if why_lengths else 0.0,
        "repeated_why_wording": [
            {"text": text, "count": count}
            for text, count in Counter(item["why_this_fits"] for item in phrases).most_common(10)
            if count > 1
        ],
        "previous_five_project_comparison": {
            "available": False,
            "reason": "Only the current complete project is available for this Stage 6E run; the earlier five-project phrase artifacts are unavailable.",
            "historical_reference": {"calm and open": 91, "warm and sincere": 40},
            "improvement_claimed": False
        },
        "representative_examples": [
            {key: item[key] for key in ("phrase_id", "lyric_text", "emotional_intention", "important_words", "why_this_fits", "delivery_character")}
            for item in phrases[:10]
        ],
    }


def generate_project_emotional_direction(project_id: str) -> dict[str, Any]:
    directory = project_directory(project_id)
    config = load_json(CONFIG_PATH)
    sources = {name: directory / relative for name, relative in SOURCE_RELATIVE_PATHS.items()}
    alignment = load_json(sources["alignment"])
    emotion_document = load_json(sources["emotion"])
    learner_document = load_json(sources["learner_guidance"])
    coaching_path = sources["vocal_coaching"]
    load_json(coaching_path)
    technique_document = load_json(sources["technique"], required=False)
    recommendation_document = load_json(
        sources["recommendations"], required=False
    )
    coaching_document = load_json(sources["vocal_coaching"])
    melisma_document = load_json(sources["melisma"], required=False)
    notes = _read_notes(sources["notes"])
    music_document = load_json(sources["music_analysis"], required=False)
    tempo_bpm = _number(
        music_document.get("tempo", {}).get("estimated_bpm"),
        _number(music_document.get("estimated_bpm")),
    )
    lines = alignment.get("lines", [])
    emotion_by_id = _phrase_index(emotion_document)
    learner_by_id = _phrase_index(learner_document)
    technique_by_id = _technique_index(technique_document)
    recommendation_by_id = _phrase_index(recommendation_document)
    coaching_by_id = _phrase_index(coaching_document)
    melisma_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in melisma_document.get("candidates", []):
        if not item.get("rejection_reason"):
            melisma_by_id[str(item.get("phrase_id"))].append(item)
    audio_by_id = _audio_segments(sources["vocals"], lines)
    coaching_hash_before = hashlib.sha256(coaching_path.read_bytes()).hexdigest()
    score_hashes_before = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in {
            "musicxml": directory / "output/scores/lead_vocal_annotated.musicxml",
            "midi": directory / "output/scores/lead_vocal_annotated.mid",
        }.items()
        if path.exists()
    }
    phrases: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        phrase_id = str(line.get("line_id"))
        emotion = emotion_by_id.get(phrase_id)
        learner = learner_by_id.get(phrase_id)
        if not emotion or not learner:
            raise RuntimeError(f"Required Stage 5F evidence is missing for {phrase_id}.")
        previous_id = str(lines[index - 1].get("line_id")) if index else None
        next_id = str(lines[index + 1].get("line_id")) if index + 1 < len(lines) else None
        start = _number(line.get("start_s"))
        end = _number(line.get("end_s"))
        musical = _musical_features(notes, start, end)
        musical["tempo_bpm"] = round(tempo_bpm, 3) if tempo_bpm else None
        musical["note_density_per_second"] = round(
            musical["note_count"] / max(0.001, end - start), 3
        )
        phrases.append(
            build_phrase_direction(
                phrase_id=phrase_id,
                lyrics=str(line.get("text") or ""),
                previous_lyrics=str(lines[index - 1].get("text") or "") if index else None,
                next_lyrics=str(lines[index + 1].get("text") or "") if index + 1 < len(lines) else None,
                emotion=emotion,
                previous_emotion=emotion_by_id.get(previous_id) if previous_id else None,
                next_emotion=emotion_by_id.get(next_id) if next_id else None,
                musical=musical,
                audio=audio_by_id.get(phrase_id, {}),
                technique=technique_by_id.get(phrase_id, {}),
                melismas=melisma_by_id.get(phrase_id, []),
                recommendation=recommendation_by_id.get(phrase_id, {}),
                coaching=coaching_by_id.get(phrase_id, {}),
                config=config,
            )
        )
    apply_repeat_consistency(phrases, config)
    document = {
        "schema_version": 2,
        "artifact_version": "emotional_direction_v2",
        "status": "production_presentation",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "configuration_id": config["configuration_id"],
        "configuration_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "generation": {
            "method": "grounded_compositional_multi_emotion_fusion",
            "goemotions_retrained": False,
            "generative_model_used": False,
            "stage5e_annotations_used": False,
            "stage6d_coaching_modified": False,
        },
        "source_paths": {name: relative.as_posix() for name, relative in SOURCE_RELATIVE_PATHS.items()},
        "phrases": phrases,
    }
    output = directory / OUTPUT_RELATIVE_PATH
    report_path = directory / REPORT_RELATIVE_PATH
    atomic_write_json(output, document)
    atomic_write_json(report_path, quality_report(document))
    if coaching_hash_before != hashlib.sha256(coaching_path.read_bytes()).hexdigest():
        raise RuntimeError("Stage 6D coaching changed during Stage 6E generation.")
    for name, expected in score_hashes_before.items():
        path = directory / f"output/scores/lead_vocal_annotated.{ 'musicxml' if name == 'musicxml' else 'mid' }"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{name} changed during Stage 6E generation.")
    print(f"Created: {output}")
    print(f"Created: {report_path}")
    print(f"Phrases: {len(phrases)}")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    args = parser.parse_args()
    generate_project_emotional_direction(args.project_id)


if __name__ == "__main__":
    main()
