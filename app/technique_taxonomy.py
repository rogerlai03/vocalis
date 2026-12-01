"""Shared vocal-technique taxonomy for VocalSet and GTSinger.

The datasets do not annotate the same label set.  Training code must therefore
carry both a positive-label vector and a known-label mask so that an annotation
which is absent from one dataset is not treated as a negative example.
"""

from __future__ import annotations

from collections.abc import Iterable


TECHNIQUE_LABELS = (
    "belt",
    "breathy",
    "straight_tone",
    "vibrato",
    "vocal_fry",
    "mixed_voice",
    "falsetto",
    "pharyngeal",
    "glissando",
)

LABEL_TO_INDEX = {
    label: index
    for index, label in enumerate(TECHNIQUE_LABELS)
}

INDEX_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_INDEX.items()
}

# These categories keep vocal register and vocal effects distinguishable in
# the UI even though the model predicts them jointly.
LABEL_CATEGORIES = {
    "belt": "technique",
    "breathy": "tone_quality",
    "straight_tone": "delivery",
    "vibrato": "technique",
    "vocal_fry": "technique",
    "mixed_voice": "register",
    "falsetto": "register",
    "pharyngeal": "tone_quality",
    "glissando": "technique",
}

VOCALSET_LABELS = (
    "belt",
    "breathy",
    "straight_tone",
    "vibrato",
    "vocal_fry",
)

GTSINGER_LABELS = (
    "mixed_voice",
    "falsetto",
    "breathy",
    "pharyngeal",
    "vibrato",
    "glissando",
)

VOCALSET_LABEL_ALIASES = {
    "straight": "straight_tone",
    "vibrado": "vibrato",
}

GTSINGER_FIELD_TO_LABEL = {
    "mix_tech": "mixed_voice",
    "falsetto_tech": "falsetto",
    "breathy_tech": "breathy",
    "pharyngeal_tech": "pharyngeal",
    "vibrato_tech": "vibrato",
    "glissando_tech": "glissando",
}


def normalize_label(label: str) -> str:
    """Normalize dataset-specific spellings to the shared taxonomy."""

    normalized = label.strip().lower().replace(" ", "_")
    normalized = VOCALSET_LABEL_ALIASES.get(normalized, normalized)

    if normalized not in LABEL_TO_INDEX:
        raise ValueError(f"Unsupported vocal-technique label: {label}")

    return normalized


def ordered_labels(labels: Iterable[str]) -> list[str]:
    """Return unique normalized labels in stable model-output order."""

    normalized = {normalize_label(label) for label in labels}
    return [label for label in TECHNIQUE_LABELS if label in normalized]


def encode_partial_labels(
    positive_labels: Iterable[str],
    known_labels: Iterable[str],
) -> tuple[list[float], list[float]]:
    """Encode multi-label targets and their partial-annotation mask."""

    positives = set(ordered_labels(positive_labels))
    known = set(ordered_labels(known_labels))

    unknown_positives = positives - known
    if unknown_positives:
        raise ValueError(
            "Positive labels must also be marked as known: "
            + ", ".join(sorted(unknown_positives))
        )

    targets = [
        1.0 if label in positives else 0.0
        for label in TECHNIQUE_LABELS
    ]
    mask = [
        1.0 if label in known else 0.0
        for label in TECHNIQUE_LABELS
    ]
    return targets, mask

