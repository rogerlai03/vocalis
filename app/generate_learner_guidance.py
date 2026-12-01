"""Generate concise, grounded learner guidance for confirmed lyric phrases.

This production presentation layer consumes existing analysis artifacts.  It
does not perform literary interpretation, change model outputs, or write
``project.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from app.project_workflow import (
    PROJECT_ROOT,
    atomic_write_json,
    project_directory,
    utc_now,
)


CONFIG_PATH = PROJECT_ROOT / "app/config/learner_guidance_v1.json"
OUTPUT_RELATIVE_PATH = Path(
    "working/analysis/guidance/learner_v1/learner_guidance_v1.json"
)
REPORT_RELATIVE_PATH = Path(
    "working/analysis/guidance/learner_v1/"
    "learner_guidance_quality_report.json"
)

SOURCE_RELATIVE_PATHS = {
    "alignment": Path("working/lyrics/word_alignment.json"),
    "quality": Path("working/analysis/emotion/lyric_quality_gate.json"),
    "emotion": Path(
        "working/analysis/emotion/"
        "emotion_analysis_goemotions_experimental.json"
    ),
    "recommendations": Path(
        "working/analysis/recommendations/"
        "technique_recommendations_stage5b1_experimental.json"
    ),
    "presentation": Path(
        "working/analysis/recommendations/coaching/stage5c1/"
        "coaching_cards_stage5c1_presentation.json"
    ),
    "technique": Path(
        "working/analysis/techniques/technique_analysis.json"
    ),
    "register": Path(
        "working/analysis/registers/register_analysis_experimental.json"
    ),
}


def load_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def clamp(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def normalized_text(text: Any) -> str:
    return " ".join(
        re.findall(
            r"[a-z0-9']+",
            str(text or "").lower().replace("’", "'"),
        )
    )


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text, re.UNICODE))


def limited(text: str, maximum: int) -> str:
    words = text.strip().split()
    if len(words) <= maximum:
        return text.strip()
    return " ".join(words[:maximum]).rstrip(" ,;:-.!?") + "."


def phrase_index(
    document: dict[str, Any], key: str = "phrase_id"
) -> dict[str, dict[str, Any]]:
    return {
        str(item.get(key)): item
        for item in document.get("phrases", [])
        if item.get(key) is not None
    }


def is_short_vocalisation(text: str, config: dict[str, Any]) -> bool:
    tokens = normalized_text(text).split()
    allowed = set(config["short_vocalisations"])
    return bool(tokens) and len(tokens) <= 4 and all(
        token in allowed for token in tokens
    )


def arousal_bucket(value: Any) -> str:
    arousal = clamp(value, 0.5)
    if arousal < 0.34:
        return "low"
    if arousal < 0.67:
        return "medium"
    return "high"


def normalized_emotion(
    emotion: dict[str, Any], config: dict[str, Any]
) -> str:
    label = str(
        emotion.get("primary_emotion") or "neutral_or_ambiguous"
    )
    label = config["emotion_aliases"].get(label, label)
    if label == "neutral_or_ambiguous":
        alternatives: list[tuple[float, str]] = []
        for item in emotion.get("secondary_emotions", []) or []:
            if not isinstance(item, dict):
                continue
            candidate = config["emotion_aliases"].get(
                str(item.get("emotion") or ""),
                str(item.get("emotion") or ""),
            )
            if candidate in config["emotion_arousal_rules"] and candidate != label:
                alternatives.append((clamp(item.get("score")), candidate))
        for candidate, raw_score in (
            emotion.get("normalized_emotion_scores", {}) or {}
        ).items():
            mapped = config["emotion_aliases"].get(candidate, candidate)
            if mapped in config["emotion_arousal_rules"] and mapped != label:
                alternatives.append((clamp(raw_score), mapped))
        if alternatives:
            score, candidate = max(alternatives)
            if score >= 0.2:
                label = candidate
    if label in config["emotion_arousal_rules"]:
        return label
    return "neutral_or_ambiguous"


def confidence_state(score: float, config: dict[str, Any]) -> str:
    thresholds = config["confidence_thresholds"]
    if score >= thresholds["high"]:
        return "high"
    if score >= thresholds["medium"]:
        return "medium"
    if score >= thresholds["low"]:
        return "low"
    return "insufficient_evidence"


def _timing_distance(item: dict[str, Any], start: float | None) -> float:
    if start is None:
        return 0.0
    candidate = item.get("start_time_s")
    try:
        return abs(float(candidate) - start)
    except (TypeError, ValueError):
        return 10_000.0


def match_phrase_record(
    phrase_id: str,
    lyrics: str,
    start_time_s: float | None,
    items: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Match by grounded lyric text first, avoiding shifted phrase IDs."""

    candidates = list(items)
    target = normalized_text(lyrics)
    exact = [
        item
        for item in candidates
        if normalized_text(item.get("text") or item.get("lyrics"))
        == target
    ]
    if exact:
        return min(exact, key=lambda item: _timing_distance(item, start_time_s))

    same_id = [
        item for item in candidates if str(item.get("phrase_id")) == phrase_id
    ]
    if same_id:
        candidate_text = normalized_text(
            same_id[0].get("text") or same_id[0].get("lyrics")
        )
        if SequenceMatcher(None, target, candidate_text).ratio() >= 0.82:
            return same_id[0]

    scored = [
        (
            SequenceMatcher(
                None,
                target,
                normalized_text(item.get("text") or item.get("lyrics")),
            ).ratio(),
            item,
        )
        for item in candidates
    ]
    if scored:
        score, item = max(scored, key=lambda pair: pair[0])
        if score >= 0.92:
            return item
    return {}


def important_words(
    emotion: dict[str, Any], context_text: str
) -> list[str]:
    context_tokens = set(normalized_text(context_text).split())
    accepted: list[tuple[float, str]] = []
    seen: set[str] = set()
    for item in emotion.get("salient_words", []) or []:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word") or "").strip()
        normalized = normalized_text(word)
        if not normalized or normalized in seen:
            continue
        if not all(token in context_tokens for token in normalized.split()):
            continue
        seen.add(normalized)
        accepted.append((clamp(item.get("salience_score")), word))
    accepted.sort(key=lambda pair: pair[0], reverse=True)
    return [word for _, word in accepted[:3]]


def _adjusted_detection_confidence(
    probability: float, threshold: float
) -> float:
    if threshold >= 1.0:
        return probability
    if probability < threshold:
        return probability * 0.5
    return min(
        1.0,
        0.5 + 0.5 * ((probability - threshold) / (1.0 - threshold)),
    )


def detected_vocal_approach(
    phrase_id: str,
    lyrics: str,
    start_time_s: float | None,
    technique_document: dict[str, Any],
    register_document: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    technique = match_phrase_record(
        phrase_id,
        lyrics,
        start_time_s,
        technique_document.get("phrase_mappings", []),
    )
    labels = [
        label
        for label in technique.get("labels", []) or []
        if isinstance(label, dict) and label.get("label")
    ]
    display = technique.get("display_technique") or {}
    preferred = str(display.get("label") or "")
    selected = next(
        (item for item in labels if item.get("label") == preferred),
        max(
            labels,
            key=lambda item: clamp(item.get("confidence")),
            default={},
        ),
    )
    if technique.get("status") == "confident" and selected:
        model_label = str(selected["label"])
        raw_score = clamp(selected.get("confidence"))
        threshold = clamp(
            technique_document.get("thresholds", {}).get(model_label),
            0.5,
        )
        score = _adjusted_detection_confidence(raw_score, threshold)
        state = confidence_state(score, config)
        readable = config["technique_display"].get(
            model_label, model_label.replace("_", " ")
        )
        qualifier = "detected" if state in {"high", "medium"} else "possible"
        return (
            {
                "label": f"{readable} {qualifier}",
                "confidence": state,
                "confidence_score": round(score, 4),
                "source": "vocal_technique_cnn",
                "model_label": model_label,
                "raw_probability": raw_score,
                "calibrated_threshold": threshold,
            },
            technique,
            {},
        )

    register = match_phrase_record(
        phrase_id,
        lyrics,
        start_time_s,
        register_document.get("phrases", []),
    )
    register_label = str(register.get("predicted_register") or "uncertain")
    register_score = clamp(register.get("confidence"))
    if (
        register_label in {"mixed", "head_or_falsetto_dominant"}
        and not register.get("manual_review_recommended", True)
        and confidence_state(register_score, config) in {"high", "medium"}
    ):
        readable = (
            "mixed voice"
            if register_label == "mixed"
            else "head/falsetto-dominant setup"
        )
        return (
            {
                "label": f"{readable} likely",
                "confidence": confidence_state(register_score, config),
                "confidence_score": round(register_score, 4),
                "source": "experimental_register_audio_model",
                "model_label": register_label,
            },
            technique,
            register,
        )

    return (
        {
            "label": "no reliable technique detected",
            "confidence": "insufficient_evidence",
            "confidence_score": None,
            "source": "vocal_technique_cnn",
            "model_label": None,
        },
        technique,
        register,
    )


def select_safe_recommendation(
    recommendation_phrase: dict[str, Any],
    detected: dict[str, Any],
    register: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    rules = config["recommendation_safeguards"]
    withheld: list[str] = []
    recommendations = sorted(
        recommendation_phrase.get("recommendations", []) or [],
        key=lambda item: int(item.get("rank") or 999),
    )
    for recommendation in recommendations:
        technique_id = str(recommendation.get("technique_id") or "")
        if technique_id in rules["disabled_techniques"]:
            withheld.append(f"{technique_id}_disabled")
            continue
        if technique_id in rules["glide_techniques"]:
            if detected.get("model_label") != rules[
                "glide_required_detected_label"
            ]:
                withheld.append("glide_without_audio_support")
                continue
        if technique_id in rules["register_techniques"]:
            expected = (
                "mixed"
                if technique_id == "mixed_voice"
                else "head_or_falsetto_dominant"
            )
            if (
                register.get("predicted_register") != expected
                or register.get("manual_review_recommended", True)
            ):
                withheld.append("register_recommendation_without_evidence")
                continue
        if technique_id not in config["recommendation_instructions"]:
            withheld.append("unsupported_instruction_template")
            continue
        return recommendation, withheld
    return None, withheld


def guidance_confidence(
    quality: dict[str, Any],
    emotion: dict[str, Any],
    detected: dict[str, Any],
    recommendation: dict[str, Any] | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    components = {
        "lyric_quality": clamp(quality.get("transcript_quality_score")),
        "emotion": clamp(emotion.get("confidence")),
    }
    if normalized_emotion(emotion, config) == "neutral_or_ambiguous":
        components["emotion"] = min(components["emotion"], 0.49)
    if detected.get("confidence_score") is not None:
        components["detected_vocal_approach"] = clamp(
            detected.get("confidence_score")
        )
    if recommendation:
        components["recommendation"] = clamp(
            recommendation.get("final_suitability_score")
        )
        components["musical_feasibility"] = clamp(
            recommendation.get("musical_feasibility_score")
        )
    weakest = min(components, key=components.get)
    score = components[weakest]
    state = confidence_state(score, config)
    if (
        quality.get("transcript_quality_status") == "unusable"
        or emotion.get("emotion_status") == "blocked"
    ):
        state = "insufficient_evidence"
        score = min(score, 0.2)
        weakest = "lyric_quality"
    return {
        "state": state,
        "score": round(score, 4),
        "weakest_component": weakest,
        "components": {
            key: round(value, 4) for key, value in components.items()
        },
    }


def _why_sentence(
    intention: str,
    words: list[str],
    recommendation: dict[str, Any] | None,
    short_vocalisation: bool,
    blocked: bool,
    config: dict[str, Any],
) -> str:
    if blocked:
        return config["fallback"]["why"]
    if short_vocalisation:
        return (
            "The surrounding emotion and phrase timing support this simple, "
            "connected execution."
        )
    evidence = " and ".join(f"“{word}”" for word in words[:2])
    if recommendation and evidence:
        name = str(
            recommendation.get("user_facing_technique_name")
            or recommendation.get("technique_id", "technique")
        )
        return (
            f"The words {evidence} support {intention}, and the phrase timing "
            f"makes {name.lower()} feasible."
        )
    if evidence:
        return (
            f"The words {evidence} support {intention}, while the musical "
            "evidence supports this controlled delivery."
        )
    return (
        f"The NLP result suggests {intention}, while the phrase timing "
        "supports this practical delivery."
    )


def build_phrase_guidance(
    *,
    phrase_id: str,
    lyrics: str,
    previous_lyrics: str | None,
    next_lyrics: str | None,
    start_time_s: float | None,
    end_time_s: float | None,
    quality: dict[str, Any],
    emotion: dict[str, Any],
    recommendation_phrase: dict[str, Any],
    presentation_phrase: dict[str, Any],
    technique_document: dict[str, Any],
    register_document: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    short = is_short_vocalisation(lyrics, config)
    context_text = " ".join(
        value for value in (previous_lyrics, lyrics, next_lyrics) if value
    )
    words = [] if short else important_words(emotion, context_text)
    emotion_label = normalized_emotion(emotion, config)
    bucket = arousal_bucket(emotion.get("arousal"))
    rule = config["emotion_arousal_rules"][emotion_label][bucket]
    blocked = (
        quality.get("transcript_quality_status") == "unusable"
        or emotion.get("emotion_status") == "blocked"
        or quality.get("recommendation_allowed") is False
    )
    intention = (
        config["fallback"]["intention"] if blocked else rule["intention"]
    )
    detected, technique_record, register_record = detected_vocal_approach(
        phrase_id,
        lyrics,
        start_time_s,
        technique_document,
        register_document,
        config,
    )
    recommendation, withheld = (None, [])
    if not blocked:
        recommendation, withheld = select_safe_recommendation(
            recommendation_phrase, detected, register_record, config
        )

    instructions = [
        config["fallback"]["instruction"] if blocked else rule["instruction"]
    ]
    if recommendation:
        technique_instruction = config["recommendation_instructions"][
            recommendation["technique_id"]
        ]
        if normalized_text(technique_instruction) != normalized_text(
            instructions[0]
        ):
            instructions.append(technique_instruction)
    limits = config["word_limits"]
    instructions = [
        limited(item, limits["suggested_instruction"])
        for item in instructions[:2]
    ]
    why = limited(
        _why_sentence(
            intention,
            words,
            recommendation,
            short,
            blocked,
            config,
        ),
        limits["why_this_fits"],
    )
    confidence = guidance_confidence(
        quality, emotion, detected, recommendation, config
    )
    if confidence["state"] == "insufficient_evidence" and not blocked:
        intention = config["fallback"]["intention"]
        recommendation = None
        instructions = [config["fallback"]["instruction"]]
        why = config["fallback"]["why"]
        withheld.append("recommendation_withheld_for_overall_confidence")
    warnings = list(quality.get("review_reasons", []) or [])
    warnings.extend(withheld)
    if detected["confidence"] in {"low", "insufficient_evidence"}:
        warnings.append("detected_vocal_approach_uncertain")
    if short:
        warnings.append("short_vocalisation_no_semantic_interpretation")
    if blocked:
        warnings.append("specific_guidance_withheld_for_lyric_quality")
    warnings = list(dict.fromkeys(str(item) for item in warnings))

    evidence_ids = [f"emotion:{phrase_id}", f"lyric_quality:{phrase_id}"]
    if technique_record:
        evidence_ids.append(
            f"vocal_technique:{technique_record.get('phrase_id')}"
        )
    if register_record:
        evidence_ids.append(f"register:{register_record.get('phrase_id')}")
    if recommendation:
        evidence_ids.append(f"recommendation:{phrase_id}")

    recommendation_summary = None
    if recommendation:
        recommendation_summary = {
            "technique_id": recommendation.get("technique_id"),
            "technique_name": recommendation.get(
                "user_facing_technique_name"
            ),
            "target": recommendation.get("target"),
            "target_type": recommendation.get("target_type"),
            "suitability_score": recommendation.get(
                "final_suitability_score"
            ),
            "musical_feasibility_score": recommendation.get(
                "musical_feasibility_score"
            ),
            "source": "stage5b1",
        }

    return {
        "phrase_id": phrase_id,
        "lyric_text": lyrics,
        "previous_phrase": previous_lyrics,
        "next_phrase": next_lyrics,
        "start_time_s": start_time_s,
        "end_time_s": end_time_s,
        "lyrics_source": quality.get("lyrics_source"),
        "transcript_quality_status": quality.get(
            "transcript_quality_status"
        ),
        "emotion_status": emotion.get("emotion_status"),
        "emotional_intention": limited(
            intention, limits["emotional_intention"]
        ).rstrip("."),
        "important_words": words,
        "detected_vocal_approach": detected,
        "suggested_approach": instructions,
        "why_this_fits": why,
        "overall_confidence": confidence["state"],
        "confidence": confidence,
        "recommendation": recommendation_summary,
        "evidence_ids": evidence_ids,
        "warnings": warnings,
        "short_vocalisation": short,
        "repeat": {
            "repeated_from_phrase_id": presentation_phrase.get(
                "repeated_from_phrase_id"
            ),
            "same_core_guidance": bool(
                presentation_phrase.get("same_core_guidance")
            ),
            "changed_musical_context": presentation_phrase.get(
                "changed_musical_context"
            ),
        },
        "generation_basis": {
            "emotion": emotion_label,
            "arousal_bucket": bucket,
            "literary_interpretation_used": False,
            "manual_annotation_used": False,
        },
    }


def _same_material_guidance(
    current: dict[str, Any], source: dict[str, Any]
) -> bool:
    return (
        current["generation_basis"]["emotion"]
        == source["generation_basis"]["emotion"]
        and current["generation_basis"]["arousal_bucket"]
        == source["generation_basis"]["arousal_bucket"]
        and current["detected_vocal_approach"].get("model_label")
        == source["detected_vocal_approach"].get("model_label")
        and (current.get("recommendation") or {}).get("technique_id")
        == (source.get("recommendation") or {}).get("technique_id")
    )


def apply_repeat_consistency(phrases: list[dict[str, Any]]) -> None:
    by_id = {phrase["phrase_id"]: phrase for phrase in phrases}
    prior_by_text: dict[str, dict[str, Any]] = {}
    for phrase in phrases:
        repeated_from = phrase["repeat"].get("repeated_from_phrase_id")
        source = by_id.get(str(repeated_from)) if repeated_from else None
        key = normalized_text(phrase["lyric_text"])
        if source is None and key in prior_by_text:
            possible = prior_by_text[key]
            same_neighbours = (
                normalized_text(phrase.get("previous_phrase"))
                == normalized_text(possible.get("previous_phrase"))
                and normalized_text(phrase.get("next_phrase"))
                == normalized_text(possible.get("next_phrase"))
            )
            if same_neighbours:
                source = possible
                phrase["repeat"]["repeated_from_phrase_id"] = source[
                    "phrase_id"
                ]
        declared_same = bool(
            phrase["repeat"].get("same_core_guidance")
            and not phrase["repeat"].get("changed_musical_context")
        )
        if source and (
            declared_same or _same_material_guidance(phrase, source)
        ):
            phrase["emotional_intention"] = source["emotional_intention"]
            phrase["important_words"] = list(source["important_words"])
            phrase["suggested_approach"] = list(
                source["suggested_approach"]
            )
            phrase["why_this_fits"] = source["why_this_fits"]
            phrase["repeat"]["same_core_guidance"] = True
        elif source:
            phrase["repeat"]["same_core_guidance"] = False
            phrase["repeat"]["changed_musical_context"] = True
        if key and key not in prior_by_text:
            prior_by_text[key] = phrase


def quality_report(document: dict[str, Any]) -> dict[str, Any]:
    phrases = document["phrases"]
    detected = [
        phrase
        for phrase in phrases
        if phrase["detected_vocal_approach"]["model_label"]
    ]
    recommended = [
        phrase for phrase in phrases if phrase.get("recommendation")
    ]
    fallback = [
        phrase
        for phrase in phrases
        if phrase["overall_confidence"] == "insufficient_evidence"
    ]
    repeated = [
        phrase
        for phrase in phrases
        if phrase["repeat"].get("repeated_from_phrase_id")
    ]
    consistent = [
        phrase
        for phrase in repeated
        if phrase["repeat"].get("same_core_guidance")
    ]
    forbidden = {
        "imagined_situation", "simple_lyric_meaning", "song_story",
        "literary_interpretation", "poetic_device",
    }
    unsupported_claims = sum(
        any(key in phrase for key in forbidden) for phrase in phrases
    )
    guidance_lengths = [
        sum(word_count(item) for item in phrase["suggested_approach"])
        + word_count(phrase["why_this_fits"])
        for phrase in phrases
    ]
    wording = Counter(
        instruction
        for phrase in phrases
        for instruction in phrase["suggested_approach"]
    )
    return {
        "schema_version": 1,
        "artifact_version": "learner_guidance_quality_report_v1",
        "project_id": document["project_id"],
        "phrase_count": len(phrases),
        "emotional_intention_distribution": dict(
            Counter(phrase["emotional_intention"] for phrase in phrases)
        ),
        "phrases_with_detected_technique": len(detected),
        "phrases_with_optional_recommendation": len(recommended),
        "insufficient_evidence_fallback_count": len(fallback),
        "repeated_phrase_count": len(repeated),
        "consistent_repeated_phrase_count": len(consistent),
        "repeated_phrase_consistency_rate": round(
            len(consistent) / len(repeated), 4
        ) if repeated else 1.0,
        "unsupported_claim_count": unsupported_claims,
        "average_guidance_word_count": round(
            sum(guidance_lengths) / len(guidance_lengths), 2
        ) if guidance_lengths else 0.0,
        "repeated_wording": [
            {"text": text, "count": count}
            for text, count in wording.most_common(8)
            if count > 1
        ],
        "representative_examples": [
            {
                "phrase_id": phrase["phrase_id"],
                "lyric_text": phrase["lyric_text"],
                "emotional_intention": phrase["emotional_intention"],
                "detected_vocal_approach": phrase[
                    "detected_vocal_approach"
                ]["label"],
                "suggested_approach": phrase["suggested_approach"],
                "why_this_fits": phrase["why_this_fits"],
                "overall_confidence": phrase["overall_confidence"],
            }
            for phrase in phrases[:10]
        ],
    }


def generate_project_guidance(project_id: str) -> dict[str, Any]:
    directory = project_directory(project_id)
    config = load_json(CONFIG_PATH)
    sources = {
        name: directory / relative
        for name, relative in SOURCE_RELATIVE_PATHS.items()
    }
    documents = {
        "alignment": load_json(sources["alignment"]),
        "quality": load_json(sources["quality"]),
        "emotion": load_json(sources["emotion"]),
        "recommendations": load_json(sources["recommendations"]),
        "presentation": load_json(sources["presentation"], required=False),
        "technique": load_json(sources["technique"], required=False),
        "register": load_json(sources["register"], required=False),
    }
    quality_by_id = phrase_index(documents["quality"])
    emotion_by_id = phrase_index(documents["emotion"])
    recommendation_by_id = phrase_index(documents["recommendations"])
    presentation_by_id = phrase_index(documents["presentation"])

    lines = documents["alignment"].get("lines", [])
    phrases: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        phrase_id = str(line.get("line_id") or f"line_{index + 1:03d}")
        lyrics = str(line.get("text") or "").strip()
        previous = (
            str(lines[index - 1].get("text") or "").strip()
            if index > 0
            else None
        )
        following = (
            str(lines[index + 1].get("text") or "").strip()
            if index + 1 < len(lines)
            else None
        )
        quality = quality_by_id.get(phrase_id, {})
        emotion = emotion_by_id.get(phrase_id, {})
        if not quality or not emotion:
            raise RuntimeError(
                f"Required current analysis is missing for {phrase_id}."
            )
        phrases.append(
            build_phrase_guidance(
                phrase_id=phrase_id,
                lyrics=lyrics,
                previous_lyrics=previous,
                next_lyrics=following,
                start_time_s=line.get("start_s"),
                end_time_s=line.get("end_s"),
                quality=quality,
                emotion=emotion,
                recommendation_phrase=recommendation_by_id.get(
                    phrase_id, {}
                ),
                presentation_phrase=presentation_by_id.get(phrase_id, {}),
                technique_document=documents["technique"],
                register_document=documents["register"],
                config=config,
            )
        )

    apply_repeat_consistency(phrases)
    document = {
        "schema_version": 1,
        "artifact_version": "learner_guidance_v1",
        "status": "production",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "configuration_id": config["configuration_id"],
        "configuration_sha256": hashlib.sha256(
            CONFIG_PATH.read_bytes()
        ).hexdigest(),
        "generation": {
            "method": config["generation_method"],
            "uses_confirmed_lyrics": True,
            "uses_goemotions": True,
            "uses_audio_technique_evidence": True,
            "uses_stage5b1_recommendations": True,
            "uses_manual_annotation_database": False,
            "generates_literary_interpretation": False,
        },
        "source_paths": {
            name: relative.as_posix() if path.exists() else None
            for (name, relative), path in zip(
                SOURCE_RELATIVE_PATHS.items(), sources.values()
            )
        },
        "phrases": phrases,
        "summary": {},
        "limitations": [
            "Emotion labels are model-assisted coaching context, not definitive songwriter intent.",
            "Detected techniques describe model evidence and do not prove healthy vocal production.",
            "Register evidence remains optional and conservative; head voice and falsetto are not treated as identical.",
            "Belt recommendations remain disabled.",
        ],
    }
    report = quality_report(document)
    document["summary"] = {
        key: value
        for key, value in report.items()
        if key
        in {
            "phrase_count",
            "emotional_intention_distribution",
            "phrases_with_detected_technique",
            "phrases_with_optional_recommendation",
            "insufficient_evidence_fallback_count",
            "repeated_phrase_count",
            "consistent_repeated_phrase_count",
            "unsupported_claim_count",
            "average_guidance_word_count",
        }
    }
    output_path = directory / OUTPUT_RELATIVE_PATH
    report_path = directory / REPORT_RELATIVE_PATH
    atomic_write_json(output_path, document)
    atomic_write_json(report_path, report)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    arguments = parser.parse_args()
    document = generate_project_guidance(arguments.project_id)
    summary = document["summary"]
    print(f"Project: {arguments.project_id}")
    print(f"Learner guidance phrases: {summary['phrase_count']}")
    print(
        "Detected approaches: "
        f"{summary['phrases_with_detected_technique']}"
    )
    print(
        "Optional recommendations: "
        f"{summary['phrases_with_optional_recommendation']}"
    )
    print(
        "Insufficient-evidence fallbacks: "
        f"{summary['insufficient_evidence_fallback_count']}"
    )
    print(f"Created: {OUTPUT_RELATIVE_PATH.as_posix()}")


if __name__ == "__main__":
    main()
