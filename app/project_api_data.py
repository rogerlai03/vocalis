"""Safe API representations for projects, lyrics, and experimental guidance."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from app.learner_why_explanations import learner_why_explanation

from app.manual_guidance import (
    editable_target_catalog,
    load_manual_guidance,
)

from app.project_workflow import (
    PROJECTS_ROOT,
    load_workflow_state,
    project_directory,
    sha256_text,
    workflow_public_view,
)


ABSOLUTE_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _safe_number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _sanitized(value: Any) -> Any:
    """Remove absolute local paths from material exposed by the API."""

    if isinstance(value, dict):
        return {str(key): _sanitized(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitized(item) for item in value]
    if isinstance(value, str) and (
        ABSOLUTE_WINDOWS_PATH.match(value) or value.startswith("/")
    ):
        return "[local artifact omitted]"
    return value


def list_projects() -> dict[str, Any]:
    projects = []
    if not PROJECTS_ROOT.exists():
        return {"projects": projects}
    for directory in PROJECTS_ROOT.iterdir():
        if not directory.is_dir():
            continue
        metadata_path = directory / "project.json"
        if not metadata_path.exists():
            continue
        try:
            state = load_workflow_state(directory.name)
            metadata = _load_json(metadata_path)
            provenance = _load_json(
                directory / "analysis_provenance.json"
            )
        except (ValueError, OSError, json.JSONDecodeError):
            continue
        public = workflow_public_view(state)
        projects.append(
            {
                "project_id": directory.name,
                "title": metadata.get("title", directory.name),
                "original_filename": metadata.get(
                    "source_audio", {}
                ).get("original_filename", ""),
                "created_at_utc": metadata.get("created_at_utc"),
                "updated_at_utc": public.get("updated_at_utc"),
                "state": public.get("state"),
                "lyric_review_status": public.get(
                    "lyric_review_status"
                ),
                "lyrics_review_required": public.get(
                    "lyric_review_status"
                )
                != "confirmed",
                "experimental_guidance_available": public.get(
                    "can_explore_guidance"
                ),
                "fresh_analysis": provenance.get("fresh_analysis"),
                "experimental": True,
                "accuracy_validated": False,
            }
        )
    projects.sort(
        key=lambda item: (
            item.get("updated_at_utc")
            or item.get("created_at_utc")
            or ""
        ),
        reverse=True,
    )
    return {"projects": projects}


def _primary_candidate(
    automatic: dict[str, Any],
) -> dict[str, Any]:
    candidates = automatic.get("candidates", [])
    primary_source = automatic.get("primary_source")
    return next(
        (
            candidate
            for candidate in candidates
            if candidate.get("source") == primary_source
        ),
        candidates[0] if candidates else {},
    )


def _automatic_line_records(
    automatic: dict[str, Any],
) -> list[dict[str, Any]]:
    records = []
    for index, segment in enumerate(
        _primary_candidate(automatic).get("segments", [])
    ):
        probabilities = [
            float(word["probability"])
            for word in segment.get("words", [])
            if word.get("probability") is not None
        ]
        records.append(
            {
                "line_id": (
                    segment.get("segment_id")
                    or f"auto_line_{index + 1:03d}"
                ),
                "text": str(segment.get("text", "")).strip(),
                "start_time_s": _safe_number(segment.get("start_s")),
                "end_time_s": _safe_number(segment.get("end_s")),
                "transcript_confidence": (
                    round(mean(probabilities), 4)
                    if probabilities
                    else None
                ),
                "no_speech_probability": _safe_number(
                    segment.get("no_speech_probability")
                ),
                "filter_state": segment.get("filter_state", "accepted"),
                "review_notice": segment.get("review_notice"),
            }
        )
    return [record for record in records if record["text"]]


def build_lyrics_payload(project_id: str) -> dict[str, Any]:
    directory = project_directory(project_id)
    state = load_workflow_state(project_id)
    lyric_directory = directory / "working" / "lyrics"
    automatic = _load_json(lyric_directory / "automatic_lyrics.json")
    machine_text = str(
        automatic.get("primary_transcript")
        or _load_text(lyric_directory / "automatic_lyrics_draft.txt")
    ).strip()
    saved_draft = _load_text(
        lyric_directory / "lyrics_review_draft.txt"
    )
    corrected = _load_text(lyric_directory / "corrected_lyrics.txt")
    review_status = state.get("lyric_review", {}).get(
        "status", "review_required"
    )
    confirmed = review_status == "confirmed"
    current_draft = saved_draft or corrected or machine_text

    alignment = _load_json(lyric_directory / "word_alignment.json")
    aligned_records = [
        {
            "line_id": line.get("line_id"),
            "text": line.get("text", ""),
            "start_time_s": line.get("start_s"),
            "end_time_s": line.get("end_s"),
            "transcript_confidence": None,
            "no_speech_probability": None,
        }
        for line in alignment.get("lines", [])
    ]
    machine_records = _automatic_line_records(automatic)
    timing_records = aligned_records if confirmed and aligned_records else machine_records
    editable_lines = []
    for index, text in enumerate(_lines(current_draft)):
        timing = timing_records[index] if index < len(timing_records) else {}
        editable_lines.append(
            {
                "line_id": (
                    timing.get("line_id") or f"line_{index + 1:03d}"
                ),
                "line_index": index,
                "text": text,
                "start_time_s": timing.get("start_time_s"),
                "end_time_s": timing.get("end_time_s"),
                "transcript_confidence": timing.get(
                    "transcript_confidence"
                ),
                "no_speech_probability": timing.get(
                    "no_speech_probability"
                ),
            }
        )

    low_confidence_counts = [
        int(candidate.get("low_confidence_word_count", 0))
        for candidate in automatic.get("candidates", [])
    ]
    review_reasons = automatic.get("review_reasons") or []
    if isinstance(review_reasons, dict):
        converted_reasons = []
        for key, value in review_reasons.items():
            if value in {False, None, 0, ""}:
                continue
            if key == "possible_unclear_lyrics":
                converted_reasons.append(
                    "Possible unclear lyric — please review"
                )
            else:
                converted_reasons.append(f"{key}:{value}")
        review_reasons = converted_reasons
    return {
        "schema_version": 1,
        "project_id": project_id,
        "language": state.get("lyric_review", {}).get("language") or "en",
        "machine_transcript": machine_text,
        "current_editable_draft": current_draft,
        "confirmed_lyrics": corrected if confirmed else None,
        "confirmed": confirmed,
        "review_status": review_status,
        "review_warnings": review_reasons,
        "transcript_confidence": {
            "source_agreement": automatic.get("source_agreement"),
            "review_required": automatic.get("review_required"),
            "low_confidence_word_count": (
                max(low_confidence_counts)
                if low_confidence_counts
                else None
            ),
            "model": automatic.get("model"),
            "primary_source": automatic.get("primary_source"),
        },
        "lines": editable_lines,
        "machine_lines": machine_records,
        "alignment": {
            "available": bool(alignment),
            "coverage": alignment.get("alignment_coverage"),
            "unaligned_word_count": alignment.get(
                "unaligned_word_count"
            ),
            "review_word_count": alignment.get("review_word_count"),
        },
    }


def _artifact_paths(directory: Path) -> dict[str, Path]:
    return {
        "alignment": directory / "working/lyrics/word_alignment.json",
        "quality": (
            directory
            / "working/analysis/emotion/lyric_quality_gate.json"
        ),
        "emotion": (
            directory
            / "working/analysis/emotion/"
            "emotion_analysis_goemotions_experimental.json"
        ),
        "recommendations": (
            directory
            / "working/analysis/recommendations/"
            "technique_recommendations_stage5b1_experimental.json"
        ),
        "coaching": (
            directory
            / "working/analysis/recommendations/coaching/"
            "coaching_cards_stage5c_experimental.json"
        ),
        "presentation": (
            directory
            / "working/analysis/recommendations/coaching/stage5c1/"
            "coaching_cards_stage5c1_presentation.json"
        ),
        "layered_guidance": (
            directory
            / "working/analysis/guidance/stage5d/"
            "layered_guidance_experimental.json"
        ),
        "learner_guidance": (
            directory
            / "working/analysis/guidance/learner_v1/"
            "learner_guidance_v1.json"
        ),
        "vocal_coaching": (
            directory
            / "working/analysis/guidance/vocal_coaching_v1/"
            "vocal_coaching_v1.json"
        ),
        "emotional_direction": (
            directory
            / "working/analysis/guidance/emotional_direction_v2/"
            "emotional_direction_v2.json"
        ),
        "dynamics": (
            directory
            / "working/analysis/dynamics/vocal_dynamics_v1.json"
        ),
        "technique": (
            directory
            / "working/analysis/techniques/technique_analysis.json"
        ),
        "register": (
            directory
            / "working/analysis/registers/"
            "register_analysis_experimental.json"
        ),
    }


def _index(document: dict[str, Any], key: str = "phrase_id") -> dict[str, Any]:
    return {
        str(item.get(key)): item
        for item in document.get("phrases", [])
        if item.get(key) is not None
    }


def _secondary_emotions(value: Any) -> list[str]:
    output = []
    for item in value or []:
        if isinstance(item, dict):
            label = item.get("emotion")
        else:
            label = item
        if label:
            output.append(str(label))
    return output


def _ui_state(
    quality: dict[str, Any],
    emotion: dict[str, Any],
    guidance_available: bool,
) -> str:
    quality_status = quality.get("transcript_quality_status")
    emotion_status = emotion.get("emotion_status")
    if quality_status == "unusable" or emotion_status == "blocked":
        return "blocked"
    if quality_status == "needs_review":
        return "needs_review"
    if (
        quality_status == "likely_correct"
        or emotion_status == "provisional"
    ):
        return "provisional"
    if not guidance_available:
        return "no_recommendation"
    return "final"


def _guidance(card_phrase: dict[str, Any]) -> dict[str, Any]:
    card = card_phrase.get("display_card")
    if not card:
        return {
            "available": False,
            "technique": None,
            "target": None,
            "feeling": None,
            "image": None,
            "try": None,
            "why": None,
            "alternative": None,
            "compatible_addition": None,
            "repeated_from_phrase_id": card_phrase.get(
                "repeated_from_phrase_id"
            ),
            "same_core_guidance": bool(
                card_phrase.get("same_core_guidance")
            ),
            "changed_musical_context": card_phrase.get(
                "changed_musical_context"
            ),
        }
    return {
        "available": True,
        "technique": card.get("technique"),
        "target": card.get("target"),
        "feeling": card.get("feeling"),
        "image": card.get("image"),
        "try": card.get("try"),
        "why": card.get("why"),
        "alternative": card.get("alternative"),
        "compatible_addition": card.get("compatible_addition"),
        "repeated_from_phrase_id": card_phrase.get(
            "repeated_from_phrase_id"
        ),
        "same_core_guidance": bool(
            card_phrase.get("same_core_guidance")
        ),
        "changed_musical_context": card_phrase.get(
            "changed_musical_context"
        ),
    }


def _learner_vocal_coaching(
    coaching: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return the action-only view; numeric evidence stays in evidence API."""
    if not coaching:
        return None
    allowed = (
        "phrase_id",
        "lyric_text",
        "detected_reference",
        "suggested_learner_approach",
        "where_to_apply",
        "how_to_do",
        "what_to_avoid",
        "quick_practice",
        "safety_note",
        "short_vocalisation",
        "melisma_present",
    )
    return {key: coaching.get(key) for key in allowed}


def _learner_emotional_direction(
    direction: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Expose learner wording while keeping confidence/evidence technical."""
    if not direction:
        return None
    allowed = (
        "phrase_id",
        "lyric_text",
        "emotional_intention",
        "important_words",
        "why_this_fits",
        "emotional_delivery_intensity",
        "delivery_character",
        "short_vocalisation",
        "direction_status",
    )
    return {key: direction.get(key) for key in allowed}


def _guidance_tokens(value: Any) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", str(value).casefold())


def _lyric_words(line: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose only the aligned word fields needed by the lyric renderer."""

    words = []
    for index, word in enumerate(line.get("words", []), start=1):
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        words.append(
            {
                "word_id": str(
                    word.get("word_id")
                    or f"{line.get('line_id')}_word_{index:03d}"
                ),
                "text": text,
                "start_time_s": _safe_number(word.get("start_s")),
                "end_time_s": _safe_number(word.get("end_s")),
                "alignment_status": word.get("match_status"),
                "review_required": bool(word.get("review_required", False)),
            }
        )
    return words


def _resolve_guidance_target(
    words: list[dict[str, Any]], target: Any
) -> dict[str, Any]:
    """Resolve an existing textual target without inventing a narrower one."""

    target_tokens = _guidance_tokens(target)
    if not target_tokens or target_tokens[0] in {"midi", "note", "phrase"}:
        return {"scope": "phrase", "word_ids": []}
    word_tokens = [_guidance_tokens(word["text"]) for word in words]
    flattened = [tokens[0] if len(tokens) == 1 else " ".join(tokens) for tokens in word_tokens]
    for start in range(0, len(flattened) - len(target_tokens) + 1):
        if flattened[start : start + len(target_tokens)] != target_tokens:
            continue
        matched = words[start : start + len(target_tokens)]
        return {
            "scope": "word" if len(matched) == 1 else "span",
            "word_ids": [word["word_id"] for word in matched],
        }
    return {"scope": "phrase", "word_ids": []}


def _lyric_guidance_marks(
    phrase_id: str,
    words: list[dict[str, Any]],
    ui_state: str,
    guidance: dict[str, Any],
    learner: dict[str, Any] | None,
    coaching: dict[str, Any] | None,
    emotional: dict[str, Any] | None,
    emotion_analysis: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if ui_state == "blocked" or not learner:
        return []

    marks: list[dict[str, Any]] = []
    approach = coaching.get("suggested_learner_approach", {}) if coaching else {}
    recommendation = learner.get("recommendation") or {}
    technique_name = (
        guidance.get("technique")
        or approach.get("name")
        or recommendation.get("technique_name")
    )
    if technique_name:
        target = guidance.get("target")
        if not target and learner.get("recommendation"):
            target = learner["recommendation"].get("target")
        resolved = _resolve_guidance_target(words, target)
        instructions = coaching.get("how_to_do", []) if coaching else []
        emotion_label = (emotion_analysis or {}).get("primary_emotion")
        natural_why = learner_why_explanation(
            emotion_label=emotion_label,
            technique_name=technique_name,
            target_text=(
                target
                if resolved["scope"] in {"word", "span"}
                else None
            ),
        )
        marks.append(
            {
                "mark_id": f"{phrase_id}_recommended_01",
                "kind": "recommended",
                "technique_name": str(technique_name),
                "scope": resolved["scope"],
                "word_ids": resolved["word_ids"],
                "tooltip": {
                    "approach": str(technique_name),
                    "what_to_do": (
                        str(instructions[0])
                        if instructions
                        else str(
                            guidance.get("try")
                            or (learner.get("suggested_approach") or [
                                "Keep the lyric clear and comfortable."
                            ])[0]
                        )
                    ),
                    "where_to_apply": str(
                        coaching.get("where_to_apply")
                        if coaching
                        else target or "Across this lyric line"
                    ),
                    "why_it_fits": str(
                        natural_why
                    ),
                },
            }
        )

    detected = (
        coaching.get("detected_reference", {}) if coaching else {}
    )
    detected_techniques = [
        str(item) for item in detected.get("techniques", []) if item
    ]
    if detected_techniques and all(
        item.casefold() != str(technique_name or "").casefold()
        for item in detected_techniques
    ):
        detected_name = detected_techniques[0]
        marks.append(
            {
                "mark_id": f"{phrase_id}_detected_01",
                "kind": "detected",
                "technique_name": detected_name,
                "scope": "phrase",
                "word_ids": [],
                "tooltip": {
                    "approach": f"Heard: {detected_name}",
                    "what_to_do": "Listen for this colour in the reference vocal.",
                    "where_to_apply": "Across this lyric line",
                    "why_it_fits": str(
                        detected.get("summary")
                        or "The current vocal analysis detected this approach."
                    ),
                },
            }
        )
    return marks


def _dynamic_guidance_marks(
    phrase_id: str,
    ui_state: str,
    dynamics: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Shape accepted acoustic dynamics into learner-facing lyric marks."""

    if ui_state == "blocked" or not dynamics:
        return []
    direction = str(dynamics.get("dynamic", ""))
    if direction not in {"crescendo", "decrescendo"}:
        return []
    tooltip = dynamics.get("learner_tooltip") or {}
    return [
        {
            "mark_id": f"{phrase_id}_{direction}_01",
            "kind": "detected",
            "technique_name": direction.capitalize(),
            "scope": dynamics.get("scope", "phrase"),
            "word_ids": list(dynamics.get("word_ids") or []),
            "tooltip": {
                "approach": str(
                    tooltip.get("approach") or direction.capitalize()
                ),
                "definition": str(
                    tooltip.get("definition")
                    or "A gradual change in vocal intensity."
                ),
                "what_to_do": str(
                    tooltip.get("what_to_do")
                    or "Follow the smooth change without pushing."
                ),
                "where_to_apply": str(
                    tooltip.get("where_to_apply")
                    or "Across this lyric line"
                ),
                "why_it_fits": str(
                    tooltip.get("why_it_fits")
                    or "The vocal audio contains a strong, steady change."
                ),
            },
        }
    ]


def _manual_mark(
    annotation: dict[str, Any],
    original: dict[str, Any] | None = None,
) -> dict[str, Any]:
    technique = annotation.get("manual_technique") or (
        original or {}
    ).get("technique_name") or "Teacher note"
    register = annotation.get("manual_register")
    description = str(annotation.get("manual_description") or "")
    original_tooltip = (original or {}).get("tooltip", {})
    return {
        "mark_id": str(original.get("mark_id")) if original else str(annotation["annotation_id"]),
        "kind": (original or {}).get("kind", "manual"),
        "technique_name": str(technique),
        "scope": annotation.get("target_type", "phrase"),
        "word_ids": list(annotation.get("word_ids") or []),
        "origin": "manual" if not original else "ai",
        "edited": True,
        "manual_annotation_id": annotation.get("annotation_id"),
        "manual_register": register,
        "original_ai_annotation_reference": annotation.get(
            "original_ai_annotation_reference"
        ),
        "tooltip": {
            "approach": str(annotation.get("short_label") or technique),
            "definition": (
                f"Teacher-selected register: {register}."
                if register and register != "Not specified"
                else str(original_tooltip.get("definition") or "")
            ),
            "what_to_do": description or str(
                original_tooltip.get("what_to_do")
                or "Follow this teacher-added singing note."
            ),
            "where_to_apply": str(
                annotation.get("target_text")
                or original_tooltip.get("where_to_apply")
                or "Across this lyric line"
            ),
            "why_it_fits": str(
                original_tooltip.get("why_it_fits")
                if original
                else "This guidance was added manually for this performance."
            ),
        },
    }


def _apply_manual_guidance(
    phrase_id: str,
    words: list[dict[str, Any]],
    original_marks: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    word_ids = {word["word_id"] for word in words}
    phrase_annotations = [
        item for item in annotations if item.get("phrase_id") == phrase_id
    ]
    valid = []
    needs_remapping = []
    for annotation in phrase_annotations:
        targets = set(annotation.get("word_ids") or [])
        if targets and not targets.issubset(word_ids):
            needs_remapping.append(str(annotation.get("annotation_id")))
        else:
            valid.append(annotation)
    overrides = {
        str(item.get("original_ai_annotation_reference")): item
        for item in valid
        if item.get("original_ai_annotation_reference")
    }
    original_ids = {str(item.get("mark_id")) for item in original_marks}
    for reference, annotation in overrides.items():
        if reference not in original_ids:
            needs_remapping.append(str(annotation.get("annotation_id")))
    effective = []
    applied = []
    for original in original_marks:
        override = overrides.get(str(original.get("mark_id")))
        if not override:
            effective.append({**original, "origin": "ai", "edited": False})
            continue
        applied.append(str(override.get("annotation_id")))
        if not override.get("hidden"):
            effective.append(_manual_mark(override, original))
    for annotation in valid:
        if annotation.get("original_ai_annotation_reference"):
            continue
        applied.append(str(annotation.get("annotation_id")))
        if not annotation.get("hidden"):
            effective.append(_manual_mark(annotation))
    return effective, applied, needs_remapping


def build_aggregate_analysis(project_id: str) -> dict[str, Any]:
    directory = project_directory(project_id)
    state = load_workflow_state(project_id)
    paths = _artifact_paths(directory)
    confirmed_hash = state.get("lyric_review", {}).get(
        "confirmed_lyrics_sha256"
    )
    current_hash = state.get("experimental_analysis", {}).get(
        "current_lyrics_sha256"
    )
    current = bool(
        confirmed_hash
        and current_hash == confirmed_hash
        and state.get("lyric_review", {}).get("status") == "confirmed"
    )
    availability = {
        name: {
            "available": path.exists() and current,
            "status": (
                "available"
                if path.exists() and current
                else "stale"
                if path.exists()
                else "not_run"
            ),
        }
        for name, path in paths.items()
        if name
        in {
            "alignment",
            "quality",
            "emotion",
            "recommendations",
            "coaching",
            "presentation",
            "layered_guidance",
            "learner_guidance",
            "vocal_coaching",
            "emotional_direction",
            "dynamics",
        }
    }
    manual_document = load_manual_guidance(project_id)
    manual_annotations = manual_document.get("annotations", [])
    if not current:
        return {
            "schema_version": 2,
            "project_id": project_id,
            "experimental": True,
            "accuracy_validated": False,
            "current_for_confirmed_lyrics": False,
            "availability": availability,
            "summary": {
                "phrase_count": 0,
                "final_count": 0,
                "provisional_count": 0,
                "needs_review_count": 0,
                "blocked_count": 0,
                "no_recommendation_count": 0,
            },
            "phrases": [],
            "manual_guidance": {
                "annotations": manual_annotations,
                "needs_remapping": [],
                "editable_targets": [],
            },
        }

    alignment = _load_json(paths["alignment"])
    quality_document = _load_json(paths["quality"])
    emotion_document = _load_json(paths["emotion"])
    recommendation_document = _load_json(paths["recommendations"])
    presentation_document = _load_json(paths["presentation"])
    layered_document = _load_json(paths["layered_guidance"])
    learner_document = _load_json(paths["learner_guidance"])
    vocal_coaching_document = _load_json(paths["vocal_coaching"])
    emotional_direction_document = _load_json(
        paths["emotional_direction"]
    )
    dynamics_document = _load_json(paths["dynamics"])
    quality_by_id = _index(quality_document)
    emotion_by_id = _index(emotion_document)
    recommendation_by_id = _index(recommendation_document)
    presentation_by_id = _index(presentation_document)
    layered_by_id = _index(layered_document)
    learner_by_id = _index(learner_document)
    vocal_coaching_by_id = _index(vocal_coaching_document)
    emotional_direction_by_id = _index(emotional_direction_document)
    dynamics_by_id = _index(dynamics_document)

    phrases = []
    applied_manual_ids: set[str] = set()
    remapping_ids: set[str] = set()
    for order, line in enumerate(alignment.get("lines", []), start=1):
        phrase_id = str(line.get("line_id"))
        quality = quality_by_id.get(phrase_id, {})
        emotion = emotion_by_id.get(phrase_id, {})
        recommendation = recommendation_by_id.get(phrase_id, {})
        card_phrase = presentation_by_id.get(phrase_id, {})
        layered_guidance = layered_by_id.get(phrase_id)
        learner_guidance = learner_by_id.get(phrase_id)
        vocal_coaching = _learner_vocal_coaching(
            vocal_coaching_by_id.get(phrase_id)
        )
        emotional_direction = _learner_emotional_direction(
            emotional_direction_by_id.get(phrase_id)
        )
        dynamics = dynamics_by_id.get(phrase_id)
        guidance = _guidance(card_phrase)
        ui_state = _ui_state(
            quality, emotion, bool(learner_guidance)
        )
        lyric_words = _lyric_words(line)
        lyric_marks = _lyric_guidance_marks(
            phrase_id,
            lyric_words,
            ui_state,
            guidance,
            learner_guidance,
            vocal_coaching,
            emotional_direction,
            emotion,
        )
        lyric_marks.extend(
            _dynamic_guidance_marks(phrase_id, ui_state, dynamics)
        )
        original_lyric_marks = lyric_marks
        lyric_marks, applied_ids, remapping = _apply_manual_guidance(
            phrase_id,
            lyric_words,
            original_lyric_marks,
            manual_annotations,
        )
        applied_manual_ids.update(applied_ids)
        remapping_ids.update(remapping)
        phrases.append(
            {
                "phrase_id": phrase_id,
                "order": order,
                "lyrics": line.get("text", ""),
                "start_time_s": line.get("start_s"),
                "end_time_s": line.get("end_s"),
                "ui_state": ui_state,
                "transcript": {
                    "source": quality.get("lyrics_source"),
                    "quality_status": quality.get(
                        "transcript_quality_status"
                    ),
                    "quality_score": quality.get(
                        "transcript_quality_score"
                    ),
                    "review_reasons": quality.get(
                        "review_reasons", []
                    ),
                },
                "emotion": {
                    "status": emotion.get("emotion_status"),
                    "primary": emotion.get("primary_emotion"),
                    "secondary": _secondary_emotions(
                        emotion.get("secondary_emotions")
                    ),
                    "valence": emotion.get("valence"),
                    "arousal": emotion.get("arousal"),
                    "intensity": emotion.get(
                        "emotional_intensity"
                    ),
                    "confidence": emotion.get("confidence"),
                },
                "guidance": guidance,
                "layered_guidance": layered_guidance,
                "learner_guidance": learner_guidance,
                "vocal_coaching": vocal_coaching,
                "emotional_direction": emotional_direction,
                "lyric_rendering": {
                    "words": lyric_words,
                    "guidance_marks": lyric_marks,
                    "original_guidance_marks": original_lyric_marks,
                },
                "recommendation_count": recommendation.get(
                    "recommendation_count", 0
                ),
                "evidence_available": bool(
                    quality
                    or emotion
                    or recommendation
                    or card_phrase
                    or layered_guidance
                    or learner_guidance
                    or vocal_coaching
                    or emotional_direction
                    or dynamics
                ),
            }
        )
    counts = {
        state_name: sum(
            phrase["ui_state"] == state_name for phrase in phrases
        )
        for state_name in (
            "final",
            "provisional",
            "needs_review",
            "blocked",
            "no_recommendation",
        )
    }
    return _sanitized(
        {
            "schema_version": 2,
            "project_id": project_id,
            "experimental": True,
            "accuracy_validated": False,
            "current_for_confirmed_lyrics": True,
            "availability": availability,
            "summary": {
                "phrase_count": len(phrases),
                "final_count": counts["final"],
                "provisional_count": counts["provisional"],
                "needs_review_count": counts["needs_review"],
                "blocked_count": counts["blocked"],
                "no_recommendation_count": counts[
                    "no_recommendation"
                ],
                "interpretation_available_count": sum(
                    bool(phrase.get("layered_guidance", {}).get(
                        "interpretation_available"
                    ))
                    for phrase in phrases
                    if phrase.get("layered_guidance")
                ),
                "optional_technique_count": sum(
                    bool(
                        phrase.get("learner_guidance", {}).get(
                            "recommendation"
                        )
                    )
                    for phrase in phrases
                    if phrase.get("learner_guidance")
                ),
                "learner_guidance_count": sum(
                    bool(phrase.get("learner_guidance"))
                    for phrase in phrases
                ),
                "vocal_coaching_count": sum(
                    bool(phrase.get("vocal_coaching"))
                    for phrase in phrases
                ),
                "emotional_direction_count": sum(
                    bool(phrase.get("emotional_direction"))
                    for phrase in phrases
                ),
                "detected_approach_count": sum(
                    bool(
                        phrase.get("learner_guidance", {})
                        .get("detected_vocal_approach", {})
                        .get("model_label")
                    )
                    for phrase in phrases
                    if phrase.get("learner_guidance")
                ),
                "lyric_guidance_mark_count": sum(
                    len(
                        phrase.get("lyric_rendering", {}).get(
                            "guidance_marks", []
                        )
                    )
                    for phrase in phrases
                ),
                "dynamic_guidance_mark_count": sum(
                    sum(
                        mark.get("technique_name")
                        in {"Crescendo", "Decrescendo"}
                        for mark in phrase.get(
                            "lyric_rendering", {}
                        ).get("guidance_marks", [])
                    )
                    for phrase in phrases
                ),
            },
            "phrases": phrases,
            "manual_guidance": {
                "annotations": manual_annotations,
                "applied_annotation_ids": sorted(applied_manual_ids),
                "needs_remapping": sorted(
                    remapping_ids
                    | {
                        str(item.get("annotation_id"))
                        for item in manual_annotations
                        if item.get("phrase_id") not in {
                            phrase["phrase_id"] for phrase in phrases
                        }
                    }
                ),
                "editable_targets": editable_target_catalog(project_id),
            },
        }
    )


def build_phrase_evidence(
    project_id: str, phrase_id: str
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", phrase_id):
        raise ValueError("Invalid phrase ID.")
    directory = project_directory(project_id)
    state = load_workflow_state(project_id)
    confirmed_hash = state.get("lyric_review", {}).get(
        "confirmed_lyrics_sha256"
    )
    if (
        not confirmed_hash
        or state.get("experimental_analysis", {}).get(
            "current_lyrics_sha256"
        )
        != confirmed_hash
    ):
        raise RuntimeError(
            "Experimental analysis is not current for confirmed lyrics."
        )
    paths = _artifact_paths(directory)
    alignment = _load_json(paths["alignment"])
    alignment_by_id = {
        str(item.get("line_id")): item
        for item in alignment.get("lines", [])
    }
    documents = {
        name: _load_json(path)
        for name, path in paths.items()
        if path.exists()
    }
    technique = {
        str(item.get("phrase_id")): item
        for item in documents.get("technique", {}).get(
            "phrase_mappings", []
        )
    }
    aggregate_phrase = next(
        (
            phrase
            for phrase in build_aggregate_analysis(project_id).get("phrases", [])
            if phrase.get("phrase_id") == phrase_id
        ),
        {},
    )
    phrase_annotations = [
        item
        for item in load_manual_guidance(project_id).get("annotations", [])
        if item.get("phrase_id") == phrase_id
    ]
    return _sanitized(
        {
            "schema_version": 1,
            "project_id": project_id,
            "phrase_id": phrase_id,
            "experimental": True,
            "accuracy_validated": False,
            "alignment": alignment_by_id.get(phrase_id),
            "lyric_quality": _index(
                documents.get("quality", {})
            ).get(phrase_id),
            "emotion": _index(documents.get("emotion", {})).get(
                phrase_id
            ),
            "recommendation": _index(
                documents.get("recommendations", {})
            ).get(phrase_id),
            "coaching_presentation": _index(
                documents.get("presentation", {})
            ).get(phrase_id),
            "layered_guidance": _index(
                documents.get("layered_guidance", {})
            ).get(phrase_id),
            "learner_guidance": _index(
                documents.get("learner_guidance", {})
            ).get(phrase_id),
            "vocal_coaching": _index(
                documents.get("vocal_coaching", {})
            ).get(phrase_id),
            "emotional_direction": _index(
                documents.get("emotional_direction", {})
            ).get(phrase_id),
            "vocal_dynamics": _index(
                documents.get("dynamics", {})
            ).get(phrase_id),
            "detected_performance_technique": technique.get(
                phrase_id
            ),
            "experimental_register": _index(
                documents.get("register", {})
            ).get(phrase_id),
            "manual_guidance": {
                "annotations": phrase_annotations,
                "original_ai_annotations": aggregate_phrase.get(
                    "lyric_rendering", {}
                ).get("original_guidance_marks", []),
                "effective_learner_annotations": aggregate_phrase.get(
                    "lyric_rendering", {}
                ).get("guidance_marks", []),
            },
        }
    )
