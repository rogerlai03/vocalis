"""Stage 5 recommendation/explanation contract; no recommendation logic lives here."""

from __future__ import annotations

from typing import Any


WORD_LIMITS = {"feeling": 15, "image": 20, "try": 25, "why": 25}
REQUIRED_RECOMMENDATION_FIELDS = {
    "target_phrase", "target_word_or_syllable", "recommended_technique",
    "suitability_score", "confidence", "musical_feasibility",
    "short_lyric_interpretation", "compact_explanation", "alternative_technique",
    "safety_or_range_warning", "selection_evidence",
}


def validate_compact_explanation(explanation: dict[str, str]) -> list[str]:
    errors = []
    for field, limit in WORD_LIMITS.items():
        value = explanation.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field}_missing")
        elif len(value.split()) > limit:
            errors.append(f"{field}_exceeds_{limit}_words")
    return errors


def validate_recommendation_payload(payload: dict[str, Any]) -> list[str]:
    errors = [f"{field}_missing" for field in sorted(REQUIRED_RECOMMENDATION_FIELDS - payload.keys())]
    compact = payload.get("compact_explanation")
    if isinstance(compact, dict):
        errors.extend(validate_compact_explanation(compact))
    else:
        errors.append("compact_explanation_invalid")
    quality = payload.get("lyric_quality", {})
    if quality.get("transcript_quality_status") == "unusable":
        errors.append("recommendation_for_unusable_lyrics_forbidden")
    selected_technique = payload.get("selection_evidence", {}).get("selected_technique")
    if selected_technique != payload.get("recommended_technique"):
        errors.append("recommended_technique_not_supported_by_selection_engine")
    return errors


RECOMMENDATION_ARCHITECTURE = {
    "recommendation_engine": "Selects only supported techniques from emotion, score, range, register and safety evidence.",
    "explanation_generator": "Verbalises the selected technique and may not introduce a technique absent from selection_evidence.",
    "interpretation_policy": "Metaphor, imagery, contrast, repetition, rhetorical questions and turning points are framed as one plausible reading, never definite songwriter intent.",
    "default_display": "compact_explanation",
    "expanded_explanation": "optional",
}
