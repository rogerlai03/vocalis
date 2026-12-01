"""Human-annotation validation for the isolated Stage 5E.4 workspace."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from app.experimental.prepare_semantic_phrase_annotations import is_short_vocalisation


CONFIDENCE_VALUES = {"high", "medium", "low", "insufficient_context"}
POETIC_DEVICES = {
    "none",
    "metaphor",
    "imagery",
    "rhetorical_question",
    "repetition",
    "contrast",
    "personification",
    "symbolism",
    "ambiguous",
}
AUTOMATIC_ACTOR_MARKERS = {
    "automatic",
    "bart",
    "bart_fusion",
    "goemotions",
    "model",
    "phi",
    "qwen",
    "stage5d",
}
UNSUPPORTED_EVENT_TERMS = {
    "arrest",
    "birth",
    "born",
    "death",
    "divorce",
    "funeral",
    "hospital",
    "marriage",
    "murder",
    "pregnancy",
    "wedding",
}
WORD_LIMITS = {
    "literal_meaning": 35,
    "implied_meaning": 45,
    "emotional_direction": 10,
    "uncertainty_notes": 40,
}


def word_count(value: str) -> int:
    return len(re.findall(r"\b[\w'’]+\b", value, flags=re.UNICODE))


def list_value(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [item.strip() for item in text.splitlines() if item.strip()]
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [text]


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", value.casefold().replace("’", "'")))


def _context(row: Mapping[str, Any]) -> str:
    return " ".join(
        str(row.get(field) or "")
        for field in ("previous_phrase", "current_phrase", "next_phrase")
    )


def _unsupported_specifics(row: Mapping[str, Any]) -> list[str]:
    context = _context(row)
    normalized_context = set(_normalize(context).split())
    target = " ".join(
        str(row.get(field) or "")
        for field in ("literal_meaning", "implied_meaning")
    )
    issues: list[str] = []

    for number in set(re.findall(r"\b\d{1,4}\b", target)):
        if number not in context:
            issues.append(f"unsupported date or number: {number}")

    for event in sorted(UNSUPPORTED_EVENT_TERMS & set(_normalize(target).split())):
        if event not in normalized_context:
            issues.append(f"unsupported event: {event}")

    # A single capitalised word is not enough evidence of an invented entity.
    # Warn only for multi-token proper-noun patterns that are absent from lyrics.
    for match in re.finditer(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b", target):
        name = match.group(1)
        if not set(_normalize(name).split()).issubset(normalized_context):
            issues.append(f"possible unsupported proper noun: {name}")
    return list(dict.fromkeys(issues))


def validate_annotation(
    row: Mapping[str, Any],
    *,
    for_approval: bool = False,
    solo_mode: bool = False,
) -> dict[str, list[str]]:
    """Return blocking errors and non-blocking warnings for one phrase row."""

    errors: list[str] = []
    warnings: list[str] = []
    current = str(row.get("current_phrase") or "")
    confidence = str(row.get("interpretation_confidence") or "")
    vocalisation = is_short_vocalisation(current)

    required = [
        "implied_meaning",
        "emotional_direction",
        "lyric_evidence",
        "poetic_device",
        "interpretation_confidence",
        "annotator_id",
    ]
    if not (vocalisation and confidence == "insufficient_context"):
        required.insert(0, "literal_meaning")
    for field in required:
        value = list_value(row.get(field)) if field == "lyric_evidence" else str(row.get(field) or "").strip()
        if not value:
            errors.append(f"{field} is required")

    if confidence and confidence not in CONFIDENCE_VALUES:
        errors.append("interpretation_confidence is invalid")
    poetic = str(row.get("poetic_device") or "")
    if poetic and poetic not in POETIC_DEVICES:
        warnings.append("poetic_device is outside the suggested values")

    for field, limit in WORD_LIMITS.items():
        if field == "uncertainty_notes":
            value = " ".join(list_value(row.get(field)))
        else:
            value = str(row.get(field) or "")
        count = word_count(value)
        if count > round(limit * 1.5):
            errors.append(f"{field} severely exceeds the {limit}-word guidance ({count})")
        elif count > limit:
            warnings.append(f"{field} exceeds the suggested {limit}-word limit ({count})")

    normalized_context = _normalize(_context(row))
    for evidence in list_value(row.get("lyric_evidence")):
        normalized_evidence = _normalize(evidence)
        if not normalized_evidence or normalized_evidence not in normalized_context:
            errors.append(f"lyric evidence is not present in displayed context: {evidence}")

    warnings.extend(_unsupported_specifics(row))

    if vocalisation:
        semantic_words = word_count(str(row.get("literal_meaning") or "")) + word_count(
            str(row.get("implied_meaning") or "")
        )
        if semantic_words > 28:
            errors.append("short vocalisation contains an overly elaborate interpretation")
        if word_count(str(row.get("literal_meaning") or "")) > 8:
            errors.append("short vocalisation literal meaning must remain minimal")
        warnings.append("Treat this short vocalisation as a role, transition, emphasis, or release—not a story.")

    if confidence in {"low", "insufficient_context"} and not list_value(row.get("uncertainty_notes")):
        warnings.append("Low-confidence annotations should explain the uncertainty.")

    if for_approval:
        if not solo_mode and str(row.get("annotation_status")) != "annotated":
            errors.append("annotation must be complete before approval")
        annotator = str(row.get("annotator_id") or "").strip().casefold()
        reviewer = str(row.get("reviewer_id") or "").strip().casefold()
        if not reviewer:
            errors.append("reviewer_id is required")
        elif reviewer == annotator and not solo_mode:
            errors.append("reviewer should differ from annotator")
        if reviewer in AUTOMATIC_ACTOR_MARKERS or any(marker in reviewer for marker in AUTOMATIC_ACTOR_MARKERS):
            errors.append("automatic models cannot approve human annotations")

    return {"errors": list(dict.fromkeys(errors)), "warnings": list(dict.fromkeys(warnings))}


SUMMARY_LIMITS = {
    "central_situation": 70,
    "emotional_atmosphere": 45,
    "emotional_progression": 70,
    "uncertainty_notes": 40,
}


def validate_summary(summary: Mapping[str, Any], *, for_approval: bool = False) -> dict[str, list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    required = (
        "central_situation",
        "themes",
        "emotional_atmosphere",
        "emotional_progression",
        "supporting_phrase_ids",
        "annotator_id",
    )
    for field in required:
        value = summary.get(field)
        if field in {"themes", "supporting_phrase_ids"}:
            value = list_value(value)
        if not value:
            errors.append(f"{field} is required")
    for field, limit in SUMMARY_LIMITS.items():
        value = summary.get(field)
        if isinstance(value, list):
            value = " ".join(str(item) for item in value)
        count = word_count(str(value or ""))
        if count > limit:
            errors.append(f"{field} exceeds {limit} words ({count})")
    if for_approval:
        if str(summary.get("annotation_status")) != "annotated":
            errors.append("song summary must be complete before approval")
        annotator = str(summary.get("annotator_id") or "").strip().casefold()
        reviewer = str(summary.get("reviewer_id") or "").strip().casefold()
        if not reviewer:
            errors.append("reviewer_id is required")
        elif reviewer == annotator:
            errors.append("reviewer should differ from annotator")
        if reviewer in AUTOMATIC_ACTOR_MARKERS or any(marker in reviewer for marker in AUTOMATIC_ACTOR_MARKERS):
            errors.append("automatic models cannot approve human summaries")
    return {"errors": errors, "warnings": warnings}


def require_human_actor(payload: Mapping[str, Any]) -> None:
    if str(payload.get("actor_type") or "human").casefold() != "human":
        raise PermissionError("Only a human annotator or reviewer may change approval state.")
