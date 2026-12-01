"""Generate grounded learner coaching from existing production evidence.

This Stage 6D layer is deliberately presentational.  It does not run a model,
alter upstream artifacts, or change Stage 5B recommendation scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.project_workflow import (
    PROJECT_ROOT,
    atomic_write_json,
    project_directory,
    utc_now,
)


CONFIG_PATH = PROJECT_ROOT / "app/config/vocal_coaching_v1.json"
OUTPUT_RELATIVE_PATH = Path(
    "working/analysis/guidance/vocal_coaching_v1/vocal_coaching_v1.json"
)
REPORT_RELATIVE_PATH = Path(
    "working/analysis/guidance/vocal_coaching_v1/"
    "vocal_coaching_quality_report.json"
)
SOURCE_RELATIVE_PATHS = {
    "alignment": Path("working/lyrics/word_alignment.json"),
    "learner_guidance": Path(
        "working/analysis/guidance/learner_v1/learner_guidance_v1.json"
    ),
    "recommendations": Path(
        "working/analysis/recommendations/"
        "technique_recommendations_stage5b1_experimental.json"
    ),
    "technique": Path(
        "working/analysis/techniques/technique_analysis.json"
    ),
    "register": Path(
        "working/analysis/registers/register_analysis_experimental.json"
    ),
    "melisma": Path(
        "working/analysis/notation/melisma_notation_v1.json"
    ),
}


def load_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _clamp(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _words(text: str) -> list[str]:
    return re.findall(r"\b[\w'-]+\b", text, re.UNICODE)


def _limited(text: str, maximum: int) -> str:
    words = text.strip().split()
    if len(words) <= maximum:
        return text.strip()
    return " ".join(words[:maximum]).rstrip(" ,;:-.!?") + "."


def _stable_index(seed: str, length: int) -> int:
    if length <= 1:
        return 0
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:2], "big") % length


def _choice(values: list[str], seed: str) -> str:
    return values[_stable_index(seed, len(values))]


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


def _melisma_index(document: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for candidate in document.get("candidates", []):
        if candidate.get("rejection_reason"):
            continue
        output.setdefault(str(candidate.get("phrase_id")), []).append(candidate)
    return output


def _register_decision(record: dict[str, Any]) -> str | None:
    for key in ("predicted_register", "register", "decision", "label"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, dict):
            nested = value.get("label") or value.get("decision")
            if nested:
                return str(nested)
    return None


def _normalise_detected_label(value: Any) -> tuple[str | None, float | None]:
    if isinstance(value, str):
        return value, None
    if isinstance(value, dict):
        label = value.get("label")
        confidence = value.get("confidence")
        return (str(label) if label else None, _number(confidence, -1.0))
    return None, None


def detected_reference(
    technique_phrase: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    detection_config = config["detection"]
    labels: list[tuple[str, float | None]] = []
    for item in technique_phrase.get("labels", []) or []:
        label, confidence = _normalise_detected_label(item)
        if label in detection_config["label_names"]:
            labels.append((label, confidence))
    if not labels or technique_phrase.get("status") not in {
        "confident", "accepted", "available"
    }:
        return (
            {
                "summary": detection_config["weak_evidence_text"],
                "techniques": [],
            },
            {
                "status": technique_phrase.get("status"),
                "labels": labels,
                "probabilities": technique_phrase.get("probabilities", {}),
                "withheld_as_weak": True,
            },
        )

    probabilities = technique_phrase.get("probabilities", {})
    labels.sort(
        key=lambda item: _number(
            probabilities.get(item[0]), item[1] if item[1] is not None else 0
        ),
        reverse=True,
    )
    selected = labels[:1]
    compatible_pairs = {
        frozenset(pair) for pair in detection_config["compatible_pairs"]
    }
    if len(labels) > 1 and frozenset((labels[0][0], labels[1][0])) in compatible_pairs:
        selected.append(labels[1])
    names = [detection_config["label_names"][label] for label, _ in selected]
    summary = names[0] if len(names) == 1 else f"{names[0]} with {names[1].lower()}"
    return (
        {"summary": summary, "techniques": names},
        {
            "status": technique_phrase.get("status"),
            "labels": [label for label, _ in labels],
            "selected_labels": [label for label, _ in selected],
            "probabilities": probabilities,
            "withheld_as_weak": False,
        },
    )


def _musical(recommendation: dict[str, Any], phrase: dict[str, Any]) -> dict[str, Any]:
    evidence = dict(recommendation.get("musical_evidence") or {})
    duration = _number(evidence.get("phrase_duration_s"), 0.0)
    if duration <= 0:
        duration = max(
            0.0,
            _number(phrase.get("end_time_s")) - _number(phrase.get("start_time_s")),
        )
    evidence["phrase_duration_s"] = duration
    evidence.setdefault("maximum_note_duration_s", 0.0)
    evidence.setdefault("pitch_range_semitones", 0.0)
    evidence.setdefault("meaningful_pitch_transitions", [])
    return evidence


def _target_duration(recommendation: dict[str, Any]) -> float:
    start = recommendation.get("target_start_time_s")
    end = recommendation.get("target_end_time_s")
    if start is None or end is None:
        return 0.0
    return max(0.0, _number(end) - _number(start))


def recommendation_gate(
    recommendation: dict[str, Any],
    technique_phrase: dict[str, Any],
    register_phrase: dict[str, Any],
    phrase: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, list[str]]:
    technique_id = str(recommendation.get("technique_id") or "")
    if technique_id not in config["techniques"]:
        return False, ["technique_not_in_coaching_knowledge_base"]
    rule = config["techniques"][technique_id]
    musical = _musical(recommendation, phrase)
    reasons: list[str] = []
    maximum_duration = _number(musical.get("maximum_note_duration_s"))
    phrase_duration = _number(musical.get("phrase_duration_s"))
    minimum_duration = _number(rule.get("minimum_duration_s"))
    duration_for_rule = phrase_duration if rule["family"] == "dynamic_shaping" else maximum_duration
    if duration_for_rule and duration_for_rule < minimum_duration:
        reasons.append("insufficient_duration_for_technique")

    if technique_id in {"portamento_glide", "glissando"} and not musical.get(
        "meaningful_pitch_transitions"
    ):
        reasons.append("reliable_pitch_transition_unavailable")

    register = _register_decision(register_phrase)
    feasibility = _clamp(recommendation.get("musical_feasibility_score"))
    emotion_evidence = recommendation.get("emotion_evidence") or {}
    intensity = _clamp(emotion_evidence.get("emotional_intensity"))
    detected_labels = {
        str(item.get("label")) if isinstance(item, dict) else str(item)
        for item in technique_phrase.get("labels", []) or []
    }
    warnings = set(str(item) for item in phrase.get("warnings", []) or [])

    if technique_id == "belt":
        gate = config["advanced_safeguards"]["belt"]
        if intensity < gate["minimum_intensity"]:
            reasons.append("belt_intensity_insufficient")
        if feasibility < gate["minimum_feasibility"]:
            reasons.append("belt_feasibility_insufficient")
        if maximum_duration < gate["minimum_stable_duration_s"]:
            reasons.append("belt_duration_not_stable")
        if register in gate["blocked_registers"]:
            reasons.append("belt_register_evidence_conflicts")
        gate_evidence = recommendation.get("technique_gate_evidence") or {}
        if gate_evidence.get("pitch_region_appropriate") is not True:
            reasons.append("belt_pitch_region_not_verified")
        if gate_evidence.get("user_range_known") is not True:
            reasons.append("belt_user_range_not_verified")
        if recommendation.get("source") not in {None, "stage5b1", "approved_evidence"}:
            reasons.append("belt_source_not_approved")
    elif technique_id == "vocal_fry":
        gate = config["advanced_safeguards"]["vocal_fry"]
        detected = "vocal_fry" in detected_labels
        selected = recommendation.get("support_status") in {
            "supported", "approved", "selected"
        }
        location = recommendation.get("coaching_location") or recommendation.get("location")
        if not (detected or selected):
            reasons.append("fry_not_reliably_detected_or_selected")
        if _target_duration(recommendation) > gate["maximum_target_duration_s"]:
            reasons.append("sustained_fry_is_not_allowed")
        if location and location not in gate["allowed_locations"]:
            reasons.append("fry_location_is_not_brief_onset_or_transition")
    elif technique_id == "pharyngeal_tone":
        gate = config["advanced_safeguards"]["pharyngeal_tone"]
        if gate["requires_detected_label"] not in detected_labels:
            reasons.append("pharyngeal_detector_support_missing")
        if feasibility < gate["minimum_feasibility"]:
            reasons.append("pharyngeal_feasibility_insufficient")
        if warnings.intersection(gate["blocked_flags"]):
            reasons.append("constriction_risk")
    elif technique_id in {"mixed_voice", "head_or_falsetto_dominant"}:
        gate = config["advanced_safeguards"][technique_id]
        if register not in gate["required_registers"]:
            reasons.append("register_evidence_does_not_support_approach")
        if feasibility < gate["minimum_feasibility"]:
            reasons.append("register_approach_feasibility_insufficient")

    return not reasons, reasons


def _location(
    recommendation: dict[str, Any],
    technique_id: str,
    musical: dict[str, Any],
    melismas: list[dict[str, Any]],
) -> str:
    target = str(recommendation.get("target") or "").strip()
    target_type = recommendation.get("target_type")
    if target and target_type in {"word", "syllable"}:
        base = f"On the word “{target}”"
    else:
        base = "Across this short phrase" if musical["phrase_duration_s"] < 2.2 else "Across the phrase"
    if technique_id in {"gentle_balanced_onset", "clear_balanced_onset", "vocal_fry"}:
        return f"{base}, at its onset" if target else "At the phrase onset"
    if technique_id in {"vibrato", "delayed_vibrato"}:
        return f"{base}, on its sustained vowel" if target else "On the longest sustained vowel"
    if technique_id in {"portamento_glide", "glissando"}:
        return f"{base}, through the connected pitch change" if target else "Through the clearest transition between pitches"
    if technique_id == "crescendo":
        return f"{base}, building toward the later section"
    if technique_id == "decrescendo":
        return f"{base}, easing through the ending"
    if melismas and technique_id == "natural_delivery":
        word = melismas[0].get("lyric_word")
        return f"On the melodic run through “{word}”" if word else "Through the connected melodic run"
    return base


def _compose_execution(
    technique_id: str,
    rule: dict[str, Any],
    phrase_id: str,
    musical: dict[str, Any],
    melismas: list[dict[str, Any]],
    maximum: int,
    context_label: str | None,
) -> list[str]:
    principles = list(rule["execution_principles"])
    first = _choice(principles, phrase_id + technique_id + "execution")
    if context_label:
        first = f"On “{context_label}”, {first[0].lower() + first[1:]}"
    details: list[str] = []
    if melismas:
        details.append("Keep one vowel shape while the connected notes move")
    elif musical.get("meaningful_pitch_transitions"):
        details.append("Hear each destination pitch before reconnecting the movement")
    elif _number(musical.get("maximum_note_duration_s")) >= 0.8:
        details.append("Use the long note to check steady breath and pitch")
    elif _number(musical.get("pitch_range_semitones")) >= 7:
        details.append("Let the tone lighten slightly as the melody rises")
    if len(principles) > 1:
        second = _choice(principles, phrase_id + technique_id + "detail")
        if second != first:
            details.append(second)
    instructions = [first.rstrip(".") + "."]
    if details:
        instructions.append(details[0].rstrip(".") + ".")
    joined = " ".join(instructions)
    if len(_words(joined)) > maximum:
        return [_limited(joined, maximum)]
    return instructions


def _practice(
    rule: dict[str, Any], phrase_id: str, target: str | None,
    maximum: int, technique_id: str, context_label: str | None,
) -> str:
    practice = _choice(
        list(rule["practice_components"]), phrase_id + "practice"
    )
    if target and "target" in practice.lower():
        practice = practice.replace("target", f"word “{target}”", 1)
    if target and "target" not in practice.lower():
        practice = f"Use “{target}”: {practice[0].lower() + practice[1:]}"
    elif context_label:
        practice = f"Use “{context_label}”: {practice[0].lower() + practice[1:]}"
    return _limited(practice, maximum)


def _safety(rule: dict[str, Any], technique_id: str, maximum: int) -> str | None:
    level = rule.get("safety_level")
    if not level or level == "standard":
        return None
    if technique_id in {"belt", "mixed_voice", "head_or_falsetto_dominant"}:
        text = "Reduce intensity if the voice feels forced; stop for pain or throat squeezing, and seek qualified guidance for advanced register work."
    elif technique_id == "vocal_fry":
        text = "Keep this effect brief and quiet; stop if it feels pressed, dry, painful, or difficult to release into clear tone."
    elif technique_id == "pharyngeal_tone":
        text = "Brightness should not require throat squeezing; reduce intensity or stop if the sound feels constricted or painful."
    else:
        text = "Reduce the effect if breath or throat effort increases, and stop if there is pain, squeezing, or persistent hoarseness."
    return _limited(text, maximum)


def build_phrase_coaching(
    *,
    phrase: dict[str, Any],
    learner: dict[str, Any],
    recommendation_phrase: dict[str, Any],
    technique_phrase: dict[str, Any],
    register_phrase: dict[str, Any],
    melismas: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    phrase_id = str(phrase.get("line_id") or phrase.get("phrase_id"))
    detected, detection_evidence = detected_reference(technique_phrase, config)
    recommendations = sorted(
        recommendation_phrase.get("recommendations", []) or [],
        key=lambda item: int(item.get("rank") or 999),
    )
    selected: dict[str, Any] | None = None
    secondary: dict[str, Any] | None = None
    blocked: list[dict[str, Any]] = []
    for candidate in recommendations:
        accepted, reasons = recommendation_gate(
            candidate, technique_phrase, register_phrase, learner, config
        )
        if accepted and selected is None:
            selected = candidate
        elif accepted and secondary is None and (
            candidate.get("relationship") == "compatible"
            or candidate.get("can_combine") is True
        ):
            secondary = candidate
        elif accepted:
            blocked.append(
                {
                    "technique_id": candidate.get("technique_id"),
                    "reasons": ["lower_priority_alternative_not_shown"],
                }
            )
        elif not accepted:
            blocked.append(
                {
                    "technique_id": candidate.get("technique_id"),
                    "reasons": reasons,
                }
            )

    technique_id = str(selected.get("technique_id")) if selected else "natural_delivery"
    if selected:
        rule = config["techniques"][technique_id]
        learner_name = rule["learner_name"]
        musical = _musical(selected, learner)
        target = (
            selected.get("target")
            if selected.get("target_type") in {"word", "syllable"}
            else None
        )
    else:
        rule = config["fallback"]
        learner_name = rule["learner_name"]
        musical = {
            "phrase_duration_s": max(
                0.0,
                _number(phrase.get("end_s")) - _number(phrase.get("start_s")),
            ),
            "maximum_note_duration_s": 0.0,
            "pitch_range_semitones": 0.0,
            "meaningful_pitch_transitions": [],
        }
        target = None

    location = _location(selected or {}, technique_id, musical, melismas)
    lyric_words = _words(str(phrase.get("text") or ""))
    context_label = str(target) if target else " ".join(lyric_words[:4]) or None
    limits = config["learner_output_word_limits"]
    execution = _compose_execution(
        technique_id,
        rule,
        phrase_id,
        musical,
        melismas,
        limits["execution_total"],
        context_label,
    )
    if secondary and secondary.get("technique_id") in config["techniques"]:
        secondary_rule = config["techniques"][secondary["technique_id"]]
        detail = _choice(
            list(secondary_rule["execution_principles"]),
            phrase_id + str(secondary["technique_id"]) + "secondary",
        )
        combined = " ".join(execution + [detail.rstrip(".") + "."])
        if len(_words(combined)) <= limits["execution_total"]:
            execution.append(detail.rstrip(".") + ".")
    avoid = _choice(
        list(rule["common_errors"]), phrase_id + technique_id + "avoid"
    )
    if target:
        avoid = f"On “{target}”, {avoid[0].lower() + avoid[1:]}"
    elif melismas:
        avoid = f"Through the run, {avoid[0].lower() + avoid[1:]}"
    elif context_label:
        avoid = f"On “{context_label}”, {avoid[0].lower() + avoid[1:]}"
    avoid = _limited(avoid, limits["avoid"])
    practice = _practice(
        rule, phrase_id, target, limits["practice"], technique_id,
        context_label,
    )
    safety = _safety(rule, technique_id, limits["safety"])
    detected_ids = detection_evidence.get("selected_labels", [])
    differs = bool(selected) and technique_id not in detected_ids and not (
        technique_id == "breathy_tone" and "breathy" in detected_ids
    )
    evidence_refs = list(learner.get("evidence_ids", []) or [])
    evidence_refs.append(f"vocal_coaching:{phrase_id}")
    # Keep references textual and compact; learner-facing API exposes them only
    # through the technical evidence endpoint.
    evidence_refs.extend(
        f"melisma:{item.get('candidate_id')}" for item in melismas
    )
    evidence_refs = list(dict.fromkeys(str(item) for item in evidence_refs))

    return {
        "phrase_id": phrase_id,
        "lyric_text": str(phrase.get("text") or learner.get("lyric_text") or ""),
        "detected_reference": detected,
        "suggested_learner_approach": {
            "technique_id": technique_id,
            "name": learner_name,
            "secondary_detail": (
                config["techniques"][secondary["technique_id"]]["learner_name"]
                if secondary and secondary.get("technique_id") in config["techniques"]
                else detected["techniques"][1]
                if len(detected["techniques"]) > 1 and not differs else None
            ),
            "is_foundational": selected is None,
            "differs_from_reference": differs,
        },
        "where_to_apply": location,
        "how_to_do": execution,
        "what_to_avoid": avoid,
        "quick_practice": practice,
        "safety_note": safety,
        "short_vocalisation": bool(learner.get("short_vocalisation")),
        "melisma_present": bool(melismas),
        "evidence_references": evidence_refs,
        "internal_confidence": {
            "detected": detection_evidence,
            "recommendation_suitability": (
                selected.get("final_suitability_score") if selected else None
            ),
            "musical_feasibility": (
                selected.get("musical_feasibility_score") if selected else None
            ),
            "register_decision": _register_decision(register_phrase),
        },
        "warnings": list(learner.get("warnings", []) or []),
        "blocked_recommendations": blocked,
        "source_recommendation": (
            {
                "technique_id": selected.get("technique_id"),
                "rank": selected.get("rank"),
                "target_type": selected.get("target_type"),
                "source": "stage5b1",
                "secondary_technique_id": (
                    secondary.get("technique_id") if secondary else None
                ),
            }
            if selected
            else None
        ),
    }


def quality_report(document: dict[str, Any]) -> dict[str, Any]:
    phrases = document["phrases"]
    detected = Counter(
        technique
        for phrase in phrases
        for technique in phrase["detected_reference"]["techniques"]
    )
    recommended = Counter(
        phrase["suggested_learner_approach"]["technique_id"]
        for phrase in phrases
        if not phrase["suggested_learner_approach"]["is_foundational"]
    )
    advanced_ids = {
        key
        for key, rule in document["knowledge_base_snapshot"]["techniques"].items()
        if rule.get("advanced")
    }
    blocked_items = [
        item
        for phrase in phrases
        for item in phrase["blocked_recommendations"]
        if item.get("reasons") != ["lower_priority_alternative_not_shown"]
    ]
    blocked = Counter(
        item["technique_id"]
        for item in blocked_items
    )
    combinations = Counter(
        " + ".join(
            filter(
                None,
                (
                    phrase["suggested_learner_approach"]["technique_id"],
                    (phrase.get("source_recommendation") or {}).get(
                        "secondary_technique_id"
                    ),
                ),
            )
        )
        for phrase in phrases
        if (phrase.get("source_recommendation") or {}).get(
            "secondary_technique_id"
        )
    )
    sentence_counts = Counter(
        sentence
        for phrase in phrases
        for sentence in (
            *phrase["how_to_do"],
            phrase["what_to_avoid"],
            phrase["quick_practice"],
        )
        if sentence
    )
    repeated = sum(count - 1 for count in sentence_counts.values() if count > 1)
    total_sentences = sum(sentence_counts.values())
    representatives = []
    seen: set[str] = set()
    for phrase in phrases:
        technique_id = phrase["suggested_learner_approach"]["technique_id"]
        if technique_id in seen and len(representatives) < 8:
            continue
        seen.add(technique_id)
        representatives.append(
            {
                key: phrase[key]
                for key in (
                    "phrase_id", "lyric_text", "detected_reference",
                    "suggested_learner_approach", "where_to_apply",
                    "how_to_do", "what_to_avoid", "quick_practice",
                    "safety_note",
                )
            }
        )
        if len(representatives) == 10:
            break
    if len(representatives) < 10:
        used = {item["phrase_id"] for item in representatives}
        representatives.extend(
            {
                key: phrase[key]
                for key in (
                    "phrase_id", "lyric_text", "detected_reference",
                    "suggested_learner_approach", "where_to_apply",
                    "how_to_do", "what_to_avoid", "quick_practice",
                    "safety_note",
                )
            }
            for phrase in phrases
            if phrase["phrase_id"] not in used
        )
        representatives = representatives[:10]
    return {
        "schema_version": 1,
        "artifact_version": "vocal_coaching_quality_report_v1",
        "project_id": document["project_id"],
        "total_phrases_receiving_detailed_coaching": len(phrases),
        "foundational_guidance_count": sum(
            phrase["suggested_learner_approach"]["is_foundational"]
            for phrase in phrases
        ),
        "detected_technique_distribution": dict(detected),
        "recommended_technique_distribution": dict(recommended),
        "advanced_technique_recommendation_count": sum(
            technique_id in advanced_ids
            for technique_id in (
                phrase["suggested_learner_approach"]["technique_id"]
                for phrase in phrases
            )
        ),
        "advanced_accept_block_counts": {
            technique_id: {
                "accepted": recommended.get(technique_id, 0),
                "blocked": blocked.get(technique_id, 0),
            }
            for technique_id in ("belt", "vocal_fry", "pharyngeal_tone")
        },
        "detection_recommendation_difference_count": sum(
            phrase["suggested_learner_approach"]["differs_from_reference"]
            for phrase in phrases
        ),
        "multiple_detected_technique_count": sum(
            len(phrase["detected_reference"]["techniques"]) > 1
            for phrase in phrases
        ),
        "multiple_technique_combinations": dict(combinations),
        "safety_note_count": sum(bool(phrase["safety_note"]) for phrase in phrases),
        "unsupported_outputs_blocked": sum(blocked.values()),
        "lower_priority_alternatives_not_shown": sum(
            item.get("reasons") == ["lower_priority_alternative_not_shown"]
            for phrase in phrases
            for item in phrase["blocked_recommendations"]
        ),
        "repeated_complete_sentence_rate": round(
            repeated / total_sentences, 4
        ) if total_sentences else 0.0,
        "representative_coaching_cards": representatives,
    }


def generate_project_coaching(project_id: str) -> dict[str, Any]:
    directory = project_directory(project_id)
    config = load_json(CONFIG_PATH)
    sources = {
        name: directory / relative for name, relative in SOURCE_RELATIVE_PATHS.items()
    }
    alignment = load_json(sources["alignment"])
    learner_document = load_json(sources["learner_guidance"])
    recommendation_document = load_json(sources["recommendations"])
    technique_document = load_json(sources["technique"], required=False)
    register_document = load_json(sources["register"], required=False)
    melisma_document = load_json(sources["melisma"], required=False)
    learner_by_id = _phrase_index(learner_document)
    recommendation_by_id = _phrase_index(recommendation_document)
    technique_by_id = _technique_index(technique_document)
    register_by_id = _phrase_index(register_document)
    melisma_by_id = _melisma_index(melisma_document)

    learner_hash_before = hashlib.sha256(sources["learner_guidance"].read_bytes()).hexdigest()
    phrases = []
    for line in alignment.get("lines", []):
        phrase_id = str(line.get("line_id"))
        learner = learner_by_id.get(phrase_id)
        if not learner:
            raise RuntimeError(f"Stage 5F learner guidance is missing for {phrase_id}.")
        if learner.get("transcript_quality_status") == "unusable":
            continue
        phrases.append(
            build_phrase_coaching(
                phrase=line,
                learner=learner,
                recommendation_phrase=recommendation_by_id.get(phrase_id, {}),
                technique_phrase=technique_by_id.get(phrase_id, {}),
                register_phrase=register_by_id.get(phrase_id, {}),
                melismas=melisma_by_id.get(phrase_id, []),
                config=config,
            )
        )
    document = {
        "schema_version": 1,
        "artifact_version": "vocal_coaching_v1",
        "status": "production_presentation",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "configuration_id": config["configuration_id"],
        "configuration_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "generation": {
            "method": "grounded_compositional_coaching",
            "model_inference_performed": False,
            "stage5b_scores_modified": False,
            "stage5f_output_modified": False,
            "stage5e_annotation_database_used": False,
        },
        "source_paths": {
            key: relative.as_posix() for key, relative in SOURCE_RELATIVE_PATHS.items()
        },
        "knowledge_base_snapshot": {
            "configuration_id": config["configuration_id"],
            "techniques": config["techniques"],
        },
        "phrases": phrases,
    }
    output = directory / OUTPUT_RELATIVE_PATH
    report_path = directory / REPORT_RELATIVE_PATH
    atomic_write_json(output, document)
    report = quality_report(document)
    atomic_write_json(report_path, report)
    learner_hash_after = hashlib.sha256(sources["learner_guidance"].read_bytes()).hexdigest()
    if learner_hash_before != learner_hash_after:
        raise RuntimeError("Stage 5F learner guidance changed during Stage 6D generation.")
    print(f"Created: {output}")
    print(f"Created: {report_path}")
    print(f"Detailed coaching phrases: {len(phrases)}")
    print(f"Foundational phrases: {report['foundational_guidance_count']}")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 6D vocal coaching.")
    parser.add_argument("project_id")
    args = parser.parse_args()
    generate_project_coaching(args.project_id)


if __name__ == "__main__":
    main()
