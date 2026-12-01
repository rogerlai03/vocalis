"""Plain-language WHY explanations for learner-facing vocal guidance.

This module deliberately consumes existing emotion and recommendation labels. It
does not infer emotion, choose a technique, or change a recommendation target.
"""

from __future__ import annotations

import re
from typing import Any


_UNSUPPORTED_EMOTIONS = {
    "",
    "ambiguous",
    "neutral",
    "neutral_or_ambiguous",
    "none",
    "uncertain",
}

_EMOTION_FAMILIES = {
    "sadness": "sadness",
    "sad": "sadness",
    "hope": "hope",
    "hopeful": "hope",
    "tenderness": "tenderness",
    "tender": "tenderness",
    "regret": "regret",
    "regretful": "regret",
    "longing": "longing",
    "loneliness": "longing",
    "lonely": "longing",
    "tension": "tension",
    "fear": "tension",
    "anger": "tension",
    "release": "release",
    "relief": "release",
    "joy": "joy",
    "confidence": "confidence",
}


def _normalise_label(value: Any) -> str:
    return re.sub(r"\s+", "_", str(value or "").strip().casefold())


def _technique_in_sentence(value: Any) -> str:
    """Return a user-facing technique name in normal in-sentence case."""

    technique = str(value or "this approach").strip()
    return technique.casefold() or "this approach"


def _natural_target(value: Any) -> str:
    target = str(value or "").strip().strip("\"'“”‘’")
    if not target:
        return "the lyric"
    return f'“{target}”'


def learner_why_explanation(
    *,
    emotion_label: Any,
    technique_name: Any,
    target_text: Any = None,
    emotion_supported: bool = True,
) -> str:
    """Explain an existing recommendation without exposing internal evidence.

    ``target_text`` should only be supplied when the existing alignment already
    grounds the recommendation to a word or short span. Broad phrase and note
    targets intentionally fall back to ``the lyric``.
    """

    emotion = _normalise_label(emotion_label)
    family = _EMOTION_FAMILIES.get(emotion)
    if not emotion_supported or emotion in _UNSUPPORTED_EMOTIONS or not family:
        return (
            "This approach keeps the lyric clear and expressive without adding "
            "unnecessary vocal intensity."
        )

    technique = _technique_in_sentence(technique_name)
    target = _natural_target(target_text)
    templates = {
        "sadness": (
            f"The lyric suggests sadness, so {technique} can help {target} "
            "feel softer and more sincere."
        ),
        "hope": (
            f"The phrase still carries hope, so {technique} can help {target} "
            "feel gently expressive."
        ),
        "tenderness": (
            f"The lyric feels tender and vulnerable, so {technique} can help "
            f"{target} sound more intimate."
        ),
        "regret": (
            f"The lyric suggests regret, so {technique} can help {target} "
            "feel restrained and sincere."
        ),
        "longing": (
            f"The lyric conveys longing, so {technique} can help {target} "
            "sustain that feeling naturally."
        ),
        "tension": (
            f"The lyric carries tension, so {technique} can help {target} "
            "sound focused and unsettled."
        ),
        "release": (
            f"The phrase feels like a release, so {technique} can help {target} "
            "settle naturally."
        ),
        "joy": (
            f"The lyric feels joyful, so {technique} can help {target} "
            "sound open and lively."
        ),
        "confidence": (
            f"The lyric feels assured, so {technique} can help {target} "
            "sound clear and direct."
        ),
    }
    return templates[family]


def grounded_target_text(target: dict[str, Any] | None) -> str | None:
    """Expose a target only when existing lyric alignment grounds it."""

    if not target:
        return None
    if target.get("source") in {
        "aligned_word",
        "aligned_syllable",
        "overlapping_aligned_word",
    }:
        return str(target.get("label") or "").strip() or None
    return None
