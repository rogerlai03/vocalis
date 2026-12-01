"""Build Stage 5D layered, human-centred phrase guidance.

This presentation-only layer preserves the existing emotion, register and
Stage 5B.1 technique decisions. It generates grounded interpretation wording
with a controlled local method and never writes project.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import tracemalloc
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.experimental.estimate_vocal_setup import (
    build_vocal_setup_estimates,
    estimate_phrase_setup,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "app/config/layered_guidance.json"
OUTPUT_RELATIVE_PATH = Path(
    "working/analysis/guidance/stage5d/layered_guidance_experimental.json"
)
REPORT_RELATIVE_PATH = Path(
    "working/analysis/guidance/stage5d/layered_guidance_quality_report.json"
)

EMOTIONAL_DIRECTIONS = {
    "sadness": ("restrained sadness", "unresolved sadness"),
    "joy": ("warm contentment", "open joy"),
    "anger": ("contained frustration", "growing urgency"),
    "fear": ("quiet apprehension", "exposed fear"),
    "tenderness": ("intimate tenderness", "open affection"),
    "hope": ("cautious hope", "rising hope"),
    "loneliness": ("restrained longing", "isolated longing"),
    "regret": ("quiet regret", "unresolved regret"),
    "confidence": ("calm assurance", "clear resolve"),
    "neutral_or_ambiguous": ("quiet reflection", "unresolved feeling"),
    "ambiguous": ("quiet uncertainty", "unresolved feeling"),
}

THEME_WORDS = {
    "distance": {
        "afar", "away", "distance", "far", "gone", "moon", "somewhere",
        "apart", "leave", "leaving", "left",
    },
    "connection": {
        "together", "love", "you", "we", "us", "heart", "hold", "close",
    },
    "uncertainty": {
        "if", "maybe", "why", "wonder", "alone", "wrong", "should", "could",
        "would", "question",
    },
    "memory": {
        "again", "remember", "memory", "used", "before", "still", "night",
    },
    "loss": {
        "lost", "gone", "alone", "without", "can't", "cannot", "never", "end",
    },
    "hope": {
        "hope", "wish", "try", "trying", "reach", "return", "forever",
    },
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def word_count(text: str | None) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text or "", re.UNICODE))


def enforce_limit(text: str, maximum_words: int) -> str:
    tokens = text.strip().split()
    if len(tokens) <= maximum_words:
        return text.strip()
    shortened = " ".join(tokens[:maximum_words]).rstrip(" ,;:-")
    return shortened.rstrip(".!?") + "…"


def normalized_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def lyric_excerpt(text: str, maximum_words: int = 7) -> str:
    words = text.strip().split()
    excerpt = " ".join(words[:maximum_words]).strip(" ,;:-")
    return excerpt or "this line"


def phrase_index(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("phrase_id")): item
        for item in document.get("phrases", [])
        if item.get("phrase_id")
    }


def alignment_index(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("line_id")): item
        for item in document.get("lines", [])
        if item.get("line_id")
    }


def is_short_vocalisation(text: str, config: dict[str, Any]) -> bool:
    tokens = normalized_tokens(text)
    allowed = set(config["short_vocalisations"])
    return bool(tokens) and len(tokens) <= 4 and all(token in allowed for token in tokens)


def detect_themes(text: str) -> list[str]:
    tokens = set(normalized_tokens(text))
    found = [
        theme for theme, words in THEME_WORDS.items()
        if tokens.intersection(words)
    ]
    if "?" in text and "uncertainty" not in found:
        found.append("uncertainty")
    return found


def song_context(
    lyrics: list[str], emotion_phrases: list[dict[str, Any]]
) -> dict[str, Any]:
    all_text = " ".join(lyrics)
    counts = Counter(
        theme for phrase in lyrics for theme in detect_themes(phrase)
    )
    themes = [name for name, _ in counts.most_common(4)]
    emotions = [
        str(item.get("primary_emotion") or "ambiguous")
        for item in emotion_phrases
        if item.get("emotion_status") != "blocked"
    ]
    emotion_counts = Counter(emotions)
    dominant = [
        name.replace("_", " ")
        for name, _ in emotion_counts.most_common(3)
    ]
    if "distance" in themes and "connection" in themes:
        situation = (
            "One possible central situation is trying to preserve emotional "
            "connection while distance or separation remains."
        )
    elif "connection" in themes and "uncertainty" in themes:
        situation = (
            "One possible central situation is caring deeply while remaining "
            "unsure how secure or mutual the connection is."
        )
    elif "loss" in themes:
        situation = (
            "One possible central situation is processing a connection that "
            "feels absent, changed, or difficult to recover."
        )
    else:
        situation = (
            "One possible central situation is expressing a personal thought "
            "whose emotional meaning develops across the repeated lyrics."
        )
    journey = (
        f"The lyric moves from {dominant[0]} toward {dominant[-1]}."
        if len(dominant) >= 2
        else "The emotional journey remains subtle or ambiguous in the current model output."
    )
    return {
        "possible_central_situation": situation,
        "emotional_atmosphere": dominant or ["ambiguous"],
        "emotional_journey": journey,
        "recurring_imagery_or_themes": themes,
        "uncertainty_notes": (
            "This context is a grounded coaching interpretation, not a claim "
            "about the songwriter's biography or definite intention."
        ),
        "confirmed_lyric_word_count": word_count(all_text),
    }


def emotional_direction(emotion: dict[str, Any]) -> str:
    primary = str(emotion.get("primary_emotion") or "ambiguous")
    low, high = EMOTIONAL_DIRECTIONS.get(
        primary, EMOTIONAL_DIRECTIONS["ambiguous"]
    )
    intensity = float(emotion.get("emotional_intensity") or 0.0)
    arousal = float(emotion.get("arousal") or 0.0)
    return high if max(intensity, arousal) >= 0.58 else low


def simple_meaning(
    lyric: str,
    previous: str | None,
    next_phrase: str | None,
    themes: list[str],
) -> str:
    lower = lyric.lower()
    excerpt = lyric_excerpt(lyric)
    if "?" in lyric:
        text = (
            f'The question "{excerpt}" may ask for reassurance because the '
            "singer does not yet have a clear emotional answer."
        )
    elif any(word in lower for word in ("but ", "although", "yet ")):
        text = (
            f'One reading of "{excerpt}" is that two conflicting feelings '
            "are being held together rather than fully resolved."
        )
    elif "distance" in themes and "connection" in themes:
        text = (
            f'The words "{excerpt}" may express a wish for emotional '
            "closeness even though distance or separation remains."
        )
    elif "distance" in themes:
        text = (
            f'The words "{excerpt}" may describe someone who feels '
            "emotionally far away or difficult to reach."
        )
    elif "connection" in themes and "loss" in themes:
        text = (
            f'The words "{excerpt}" could suggest that connection still '
            "matters even while the singer fears losing it."
        )
    elif "connection" in themes:
        text = (
            f'The words "{excerpt}" may express closeness, attachment, or '
            "the importance of remaining connected."
        )
    elif "uncertainty" in themes:
        text = (
            f'The words "{excerpt}" may express uncertainty and a need to '
            "understand what the situation means."
        )
    elif "memory" in themes:
        text = (
            f'The words "{excerpt}" may return to a memory or repeated '
            "thought that still has emotional weight."
        )
    elif previous and next_phrase:
        text = (
            f'One reading is that "{excerpt}" develops the thought between '
            "the surrounding phrases without stating everything directly."
        )
    else:
        text = (
            f'One reading is that "{excerpt}" states the thought directly '
            "while leaving some emotional detail unstated."
        )
    return text


def imagined_situation(
    lyric: str,
    previous: str | None,
    next_phrase: str | None,
    themes: list[str],
) -> str:
    excerpt = lyric_excerpt(lyric)
    if "?" in lyric:
        text = (
            f'Imagine asking "{excerpt}" aloud, then waiting without knowing '
            "whether the answer will bring comfort or confirm the doubt."
        )
    elif "distance" in themes and "connection" in themes:
        text = (
            f'As you sing "{excerpt}", imagine trying to keep a bond alive '
            "while the other person still feels beyond your reach."
        )
    elif "distance" in themes:
        text = (
            f'While singing "{excerpt}", picture reaching toward someone who '
            "remains emotionally far away even though the need to connect remains."
        )
    elif "connection" in themes and "loss" in themes:
        text = (
            f'With "{excerpt}", imagine admitting how much the connection '
            "matters while sensing that it may be changing or slipping away."
        )
    elif "connection" in themes:
        text = (
            f'Enter "{excerpt}" as if you are finally saying how much this '
            "connection matters to you."
        )
    elif "uncertainty" in themes:
        text = (
            f'While singing "{excerpt}", imagine replaying the situation and '
            "trying to decide what the words or silence actually mean."
        )
    elif "memory" in themes:
        text = (
            f'With "{excerpt}", picture the same memory returning unexpectedly '
            "and changing the weight of what you are about to say."
        )
    elif previous or next_phrase:
        text = (
            f'Imagine speaking "{excerpt}" as one step in a longer thought, '
            "letting the surrounding phrases supply what remains unsaid."
        )
    else:
        text = (
            f'Imagine saying "{excerpt}" directly to the person it concerns '
            "without deciding in advance how they will respond."
        )
    return text


def register_output(
    register: dict[str, Any] | None,
    practical_estimate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep raw detector evidence separate from the practical estimate."""

    if practical_estimate is not None:
        return practical_estimate
    return estimate_phrase_setup(
        register,
        None,
        {
            "note_count": 0,
            "voiced_coverage": 0.0,
            "mean_pitch_midi": None,
            "song_relative_pitch_position": None,
        },
        {
            "method": "unavailable",
            "low_midi": None,
            "high_midi": None,
            "note_count": 0,
        },
    )


def timing_status(
    quality: dict[str, Any], alignment: dict[str, Any]
) -> str:
    evidence = quality.get("evidence") or {}
    coverage = float(evidence.get("alignment_coverage") or 0.0)
    confidence = float(evidence.get("mean_alignment_confidence") or 0.0)
    unaligned = int(evidence.get("unaligned_word_count") or 0)
    low_words = sum(
        str(word.get("match_status")) != "aligned"
        for word in alignment.get("words", [])
    )
    if coverage < 0.85 or unaligned > 0 or confidence < 0.5 or low_words >= 2:
        return "timing_uncertain"
    return "aligned"


def lyric_status(quality: dict[str, Any]) -> str:
    status = str(quality.get("transcript_quality_status") or "needs_review")
    source = str(quality.get("lyrics_source") or "automatic")
    if status == "unusable":
        return "blocked_non_lyric"
    if source == "corrected" and status in {"verified", "likely_correct", "needs_review"}:
        return "confirmed"
    return status


def optional_technique(
    card_phrase: dict[str, Any],
    direction: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    display = card_phrase.get("display_card")
    if not display:
        return {
            "available": False,
            "technique_id": None,
            "technique_name": None,
            "target": None,
            "how_to_use": None,
            "why_it_works": None,
            "alternative": None,
            "compatible_addition": None,
            "unavailable_reason": "No special technique suggested for this phrase.",
        }
    primary = card_phrase.get("displayed_primary") or {}
    technique_id = str(primary.get("technique_id") or "")
    target = str(display.get("target") or "this phrase")
    quoted_target = f"“{target}”"
    how_template = config["technique_how_to_use"].get(technique_id)
    why_template = config["technique_emotional_effect"].get(technique_id)
    if not how_template or not why_template:
        return {
            "available": False,
            "technique_id": None,
            "technique_name": None,
            "target": None,
            "how_to_use": None,
            "why_it_works": None,
            "alternative": None,
            "compatible_addition": None,
            "unavailable_reason": "The selected technique lacks an approved Stage 5D teaching template.",
        }
    return {
        "available": True,
        "technique_id": technique_id,
        "technique_name": display.get("technique"),
        "target": target,
        "how_to_use": enforce_limit(
            how_template.format(target=quoted_target),
            int(config["word_limits"]["how_to_use"]),
        ),
        "why_it_works": enforce_limit(
            why_template.format(target=quoted_target, direction=direction),
            int(config["word_limits"]["why_it_works"]),
        ),
        "alternative": display.get("alternative"),
        "compatible_addition": display.get("compatible_addition"),
        "unavailable_reason": None,
    }


def _rss_megabytes() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1024 / 1024, 2)
    except (ImportError, OSError):
        return None


def build_document(project_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    started_tracing = not tracemalloc.is_tracing()
    if started_tracing:
        tracemalloc.start()
    initial_rss = _rss_megabytes()
    project = PROJECT_ROOT / "data/projects" / project_id
    paths = {
        "alignment": project / "working/lyrics/word_alignment.json",
        "quality": project / "working/analysis/emotion/lyric_quality_gate.json",
        "emotion": (
            project
            / "working/analysis/emotion/emotion_analysis_goemotions_experimental.json"
        ),
        "register": (
            project
            / "working/analysis/registers/register_analysis_experimental.json"
        ),
        "technique": (
            project
            / "working/analysis/techniques/technique_analysis.json"
        ),
        "notes": (
            project
            / "working/analysis/notes/quantized_notes.csv"
        ),
        "stage5b1": (
            project
            / "working/analysis/recommendations/"
            "technique_recommendations_stage5b1_experimental.json"
        ),
        "stage5c1": (
            project
            / "working/analysis/recommendations/coaching/stage5c1/"
            "coaching_cards_stage5c1_presentation.json"
        ),
    }
    required_names = {"alignment", "quality", "emotion", "stage5b1", "stage5c1"}
    missing = [
        str(path)
        for name, path in paths.items()
        if name in required_names and not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Required Stage 5D source artifacts are missing: " + ", ".join(missing))

    config = load_json(CONFIG_PATH)
    alignment = load_json(paths["alignment"])
    quality_document = load_json(paths["quality"])
    emotion_document = load_json(paths["emotion"])
    register_document = (
        load_json(paths["register"])
        if paths["register"].exists()
        else {"phrases": []}
    )
    technique_document = (
        load_json(paths["technique"])
        if paths["technique"].exists()
        else {"phrase_mappings": []}
    )
    notes: list[dict[str, Any]] = []
    if paths["notes"].exists():
        with paths["notes"].open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            notes = list(csv.DictReader(handle))
    presentation_document = load_json(paths["stage5c1"])
    quality_by_id = phrase_index(quality_document)
    emotion_by_id = phrase_index(emotion_document)
    register_by_id = phrase_index(register_document)
    presentation_by_id = phrase_index(presentation_document)
    lines = alignment.get("lines", [])
    vocal_setup_by_id = build_vocal_setup_estimates(
        lines,
        register_document.get("phrases", []),
        technique_document.get("phrase_mappings", []),
        notes,
    )
    lyric_lines = [str(line.get("text") or "") for line in lines]
    context = song_context(lyric_lines, emotion_document.get("phrases", []))

    outputs: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        phrase_id = str(line.get("line_id"))
        lyric = str(line.get("text") or "").strip()
        previous = lyric_lines[index - 1] if index else None
        next_phrase = lyric_lines[index + 1] if index + 1 < len(lines) else None
        quality = quality_by_id.get(phrase_id, {})
        emotion = emotion_by_id.get(phrase_id, {})
        normalized_context = (
            (emotion.get("contextual_input") or {}).get(
                "normalized_analysis"
            )
            or {}
        )
        analysis_lyric = str(
            emotion.get("analysis_lyrics")
            or normalized_context.get("current_phrase")
            or lyric
        )
        register = register_output(
            register_by_id.get(phrase_id),
            vocal_setup_by_id.get(phrase_id),
        )
        card_phrase = presentation_by_id.get(phrase_id, {})
        themes = detect_themes(
            " ".join(
                filter(
                    None,
                    [
                        normalized_context.get("previous_phrase")
                        or previous,
                        analysis_lyric,
                        normalized_context.get("next_phrase")
                        or next_phrase,
                    ],
                )
            )
        )
        current_lyric_status = lyric_status(quality)
        current_timing_status = timing_status(quality, line)
        blocked = current_lyric_status == "blocked_non_lyric"
        vocalisation = is_short_vocalisation(lyric, config)
        interpretation_available = not blocked and not vocalisation and bool(normalized_tokens(lyric))
        direction = enforce_limit(
            emotional_direction(emotion),
            int(config["word_limits"]["emotional_direction"]),
        )
        imagined = (
            enforce_limit(
                imagined_situation(lyric, previous, next_phrase, themes),
                int(config["word_limits"]["imagined_situation"]),
            )
            if interpretation_available
            else None
        )
        simple = (
            enforce_limit(
                simple_meaning(lyric, previous, next_phrase, themes),
                int(config["word_limits"]["simple_lyric_meaning"]),
            )
            if interpretation_available
            else (
                "A short vocalisation; its meaning depends on the surrounding music."
                if vocalisation and not blocked
                else None
            )
        )
        technique = optional_technique(card_phrase, direction, config)
        if blocked:
            technique = {
                **technique,
                "available": False,
                "technique_id": None,
                "technique_name": None,
                "target": None,
                "how_to_use": None,
                "why_it_works": None,
                "alternative": None,
                "compatible_addition": None,
                "unavailable_reason": (
                    "Guidance was blocked because the phrase could not be verified as song lyrics."
                ),
            }
        confidence_values = [
            float(value)
            for value in (
                quality.get("transcript_quality_score"),
                emotion.get("confidence"),
            )
            if value is not None
        ]
        interpretation_confidence = (
            round(sum(confidence_values) / len(confidence_values), 4)
            if confidence_values and interpretation_available
            else None
        )
        phrase_output = {
            "project_id": project_id,
            "phrase_id": phrase_id,
            "lyric": lyric,
            "normalized_analysis_lyric": analysis_lyric,
            "previous_phrase": previous,
            "next_phrase": next_phrase,
            "start_time": line.get("start_s"),
            "end_time": line.get("end_s"),
            "interpretation_available": interpretation_available,
            "register_available": register["estimated_setup"]["available"],
            "technique_available": technique["available"],
            "technique_unavailable_reason": technique["unavailable_reason"],
            "imagined_situation": imagined,
            "simple_lyric_meaning": simple,
            "emotional_direction": direction if not blocked else None,
            "interpretation_confidence": interpretation_confidence,
            "interpretation_is_plausible_reading": interpretation_available,
            "register": register,
            "optional_technique": technique,
            "lyric_status": current_lyric_status,
            "timing_status": current_timing_status,
            "emotion_status": emotion.get("emotion_status"),
            "status_flags": {
                "lyrics_need_review": current_lyric_status not in {"confirmed", "verified"},
                "timing_uncertain": current_timing_status == "timing_uncertain",
                "emotion_uncertain": (
                    emotion.get("uncertainty_status") == "uncertain_or_ambiguous"
                    or emotion.get("emotion_status") in {"provisional", "blocked"}
                ),
                "register_uncertain": (
                    not register["estimated_setup"]["available"]
                    or register["estimated_setup"]["confidence"] == "low"
                ),
                "technique_unavailable": not technique["available"],
                "blocked_non_lyric": blocked,
                "short_vocalisation": vocalisation,
            },
            "repeat": {
                "repeated_from_phrase_id": card_phrase.get("repeated_from_phrase_id"),
                "same_core_guidance": bool(card_phrase.get("same_core_guidance")),
                "changed_musical_context": card_phrase.get("changed_musical_context"),
            },
            "source_evidence": {
                "alignment_phrase_id": phrase_id,
                "quality_phrase_id": phrase_id,
                "emotion_phrase_id": phrase_id,
                "register_phrase_id": phrase_id if phrase_id in register_by_id else None,
                "stage5c1_phrase_id": phrase_id if phrase_id in presentation_by_id else None,
            },
            "experimental": True,
            "accuracy_validated": False,
        }
        outputs.append(phrase_output)
        for field, limit_name in (
            ("imagined_situation", "imagined_situation"),
            ("simple_lyric_meaning", "simple_lyric_meaning"),
            ("emotional_direction", "emotional_direction"),
        ):
            value = phrase_output.get(field)
            limit = int(config["word_limits"][limit_name])
            if value and word_count(value) > limit:
                issues.append({"phrase_id": phrase_id, "type": "word_limit", "field": field})
        for field in ("how_to_use", "why_it_works"):
            value = technique.get(field)
            limit = int(config["word_limits"][field])
            if value and word_count(value) > limit:
                issues.append({"phrase_id": phrase_id, "type": "word_limit", "field": field})
        if technique["available"]:
            selected_id = (card_phrase.get("displayed_primary") or {}).get("technique_id")
            if technique["technique_id"] != selected_id:
                issues.append({"phrase_id": phrase_id, "type": "invented_technique"})
        raw_source = register_by_id.get(phrase_id, {})
        if register["raw_register_label"] != str(
            raw_source.get("predicted_register") or "unavailable"
        ):
            issues.append(
                {"phrase_id": phrase_id, "type": "raw_register_not_preserved"}
            )

    final_rss = _rss_megabytes()
    _, traced_peak_bytes = tracemalloc.get_traced_memory()
    if started_tracing:
        tracemalloc.stop()
    runtime = round(time.perf_counter() - started, 4)
    source_paths = {key: relative_path(path) for key, path in paths.items()}
    document = {
        "schema_version": 1,
        "status": "experimental",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "generation": {
            "method": config["generation_method"],
            "configuration_id": config["configuration_id"],
            "model": None,
            "local_only": True,
            "cloud_dependency": False,
            "licence": "Project-authored deterministic rules; no external model licence.",
            "expected_runtime": "Sub-second CPU generation after source artifacts exist.",
            "memory_requirement": "Negligible incremental memory; no model weights loaded.",
            "fallback": "The same bounded deterministic templates are the guaranteed fallback.",
        },
        "song_context": context,
        "source_artifacts": source_paths,
        "source_hashes": {
            key: file_hash(path)
            for key, path in paths.items()
            if path.exists()
        },
        "word_limits": config["word_limits"],
        "runtime_seconds": runtime,
        "process_memory_mb": {
            "before": initial_rss,
            "after": final_rss,
            "observed_delta": (
                round(final_rss - initial_rss, 2)
                if initial_rss is not None and final_rss is not None
                else None
            ),
            "python_allocation_peak": round(
                traced_peak_bytes / 1024 / 1024, 4
            ),
            "gpu_memory": 0,
        },
        "summary": {
            "phrase_count": len(outputs),
            "verified_phrase_count": sum(
                item["lyric_status"] in {"confirmed", "verified"} for item in outputs
            ),
            "interpretation_available_count": sum(
                item["interpretation_available"] for item in outputs
            ),
            "confident_register_count": sum(item["register_available"] for item in outputs),
            "available_vocal_setup_count": sum(
                item["register_available"] for item in outputs
            ),
            "uncertain_register_count": sum(
                item["status_flags"]["register_uncertain"] for item in outputs
            ),
            "vocal_setup_distribution": dict(
                Counter(
                    item["register"]["estimated_setup"]["label"]
                    or "unavailable"
                    for item in outputs
                )
            ),
            "vocal_setup_confidence_distribution": dict(
                Counter(
                    item["register"]["estimated_setup"]["confidence"]
                    or "unavailable"
                    for item in outputs
                )
            ),
            "optional_technique_count": sum(item["technique_available"] for item in outputs),
            "interpretation_without_technique_count": sum(
                item["interpretation_available"] and not item["technique_available"]
                for item in outputs
            ),
            "blocked_non_lyric_count": sum(
                item["status_flags"]["blocked_non_lyric"] for item in outputs
            ),
            "short_vocalisation_count": sum(
                item["status_flags"]["short_vocalisation"] for item in outputs
            ),
        },
        "phrases": outputs,
        "limitations": [
            "Interpretations are plausible coaching readings, not authorial facts.",
            "The generator is deterministic and grounded but less linguistically flexible than a validated local instruction model.",
            "Head voice and falsetto are conceptually different; a combined estimate is used whenever current acoustic evidence cannot support that distinction.",
            "The practical estimate uses existing register evidence, song-relative pitch, voiced coverage and neighboring continuity; emotion and selected techniques do not determine it.",
            "No user-specific vocal range is available, so this describes the original performance rather than prescribing the same setup at the same pitch for every singer.",
        ],
    }
    report = {
        "schema_version": 1,
        "status": "experimental_quality_report",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "summary": {
            **document["summary"],
            "issue_count": len(issues),
        },
        "issues": issues,
        "repetitive_wording": [
            {"text": text, "count": count}
            for text, count in Counter(
                item["imagined_situation"]
                for item in outputs
                if item["imagined_situation"]
            ).items()
            if count >= 3
        ],
        "unsupported_or_exaggerated_interpretations": [
            issue for issue in issues
            if issue["type"] in {
                "invented_technique", "raw_register_not_preserved"
            }
        ],
    }
    return document, report


def run(project_id: str) -> tuple[Path, Path]:
    project = PROJECT_ROOT / "data/projects" / project_id
    project_json = project / "project.json"
    protected_paths = [
        project_json,
        project
        / "working/analysis/recommendations/coaching/stage5c1/"
        "coaching_cards_stage5c1_presentation.json",
        project
        / "working/analysis/recommendations/"
        "technique_recommendations_stage5b1_experimental.json",
        project
        / "working/analysis/registers/register_analysis_experimental.json",
        project
        / "working/analysis/emotion/emotion_analysis_goemotions_experimental.json",
    ]
    before = {
        path: file_hash(path) for path in protected_paths if path.exists()
    }
    document, report = build_document(project_id)
    output_path = project / OUTPUT_RELATIVE_PATH
    report_path = project / REPORT_RELATIVE_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    after = {
        path: file_hash(path) for path in protected_paths if path.exists()
    }
    if before != after:
        raise RuntimeError("Stage 5D changed a protected source or project.json.")
    return output_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    arguments = parser.parse_args()
    output_path, report_path = run(arguments.project_id)
    document = load_json(output_path)
    summary = document["summary"]
    print(f"Project: {arguments.project_id}")
    print(f"Verified phrases: {summary['verified_phrase_count']}")
    print(f"Interpretations: {summary['interpretation_available_count']}")
    print(f"Available vocal setups: {summary['available_vocal_setup_count']}")
    print(
        "Low-confidence or unavailable setups: "
        f"{summary['uncertain_register_count']}"
    )
    print(f"Optional techniques: {summary['optional_technique_count']}")
    print(
        "Interpretation without technique: "
        f"{summary['interpretation_without_technique_count']}"
    )
    print(f"Blocked non-lyrics: {summary['blocked_non_lyric_count']}")
    print(f"Output: {output_path}")
    print(f"Quality report: {report_path}")


if __name__ == "__main__":
    main()
