"""Project-local manual guidance annotations layered over immutable AI output."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.project_workflow import project_directory
from app.safe_persistence import atomic_write_json, project_write_lock, read_json


SCHEMA_VERSION = 1
ARTIFACT_RELATIVE_PATH = Path(
    "working/analysis/guidance/manual_guidance_overrides_v1.json"
)
ANNOTATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,120}$")
TECHNIQUES = {
    "Belt", "Breathy tone", "Straight tone", "Vibrato", "Vocal fry",
    "Mixed voice", "Falsetto", "Pharyngeal", "Glissando", "Crescendo",
    "Decrescendo", "Natural delivery", "Custom",
}
REGISTERS = {
    "Chest voice", "Head voice", "Mixed voice", "Falsetto", "Vocal fry",
    "Not specified", "Custom",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def artifact_path(project_id: str) -> Path:
    return project_directory(project_id) / ARTIFACT_RELATIVE_PATH


def _empty(project_id: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "project_id": project_id,
        "updated_at_utc": None,
        "annotations": [],
    }


def load_manual_guidance(project_id: str) -> dict[str, Any]:
    path = artifact_path(project_id)
    if not path.exists():
        return _empty(project_id)
    document = read_json(path)
    if document.get("project_id") != project_id:
        raise ValueError("Manual guidance belongs to another project.")
    if not isinstance(document.get("annotations"), list):
        raise ValueError("Manual guidance artifact is malformed.")
    return document


def _alignment_catalog(project_id: str) -> dict[str, dict[str, Any]]:
    directory = project_directory(project_id)
    path = directory / "working" / "lyrics" / "word_alignment.json"
    if not path.exists():
        raise ValueError("Aligned lyrics are required before editing guidance.")
    alignment = read_json(path)
    catalog: dict[str, dict[str, Any]] = {}
    for line in alignment.get("lines", []):
        phrase_id = str(line.get("line_id") or "")
        if not phrase_id:
            continue
        words = []
        for index, word in enumerate(line.get("words", []), start=1):
            text = str(word.get("word") or word.get("text") or "").strip()
            if not text:
                continue
            words.append(
                {
                    "word_id": str(word.get("word_id") or f"{phrase_id}_word_{index:03d}"),
                    "text": text,
                    "start_time_s": word.get("start_s"),
                    "end_time_s": word.get("end_s"),
                }
            )
        catalog[phrase_id] = {
            "phrase_id": phrase_id,
            "text": str(line.get("text") or ""),
            "start_time_s": line.get("start_s"),
            "end_time_s": line.get("end_s"),
            "words": words,
        }
    return catalog


def editable_target_catalog(project_id: str) -> list[dict[str, Any]]:
    return list(_alignment_catalog(project_id).values())


def _validate_text(value: Any, field: str, maximum: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > maximum or "\x00" in value:
        raise ValueError(f"Invalid {field}.")
    return value


def _validated_annotation(
    project_id: str,
    payload: dict[str, Any],
    *,
    annotation_id: str,
    created_at: str,
    known_ai_mark_ids: set[str] | None = None,
) -> dict[str, Any]:
    catalog = _alignment_catalog(project_id)
    phrase_id = str(payload.get("phrase_id") or "")
    phrase = catalog.get(phrase_id)
    if phrase is None:
        raise ValueError("The selected lyric phrase does not belong to this project.")
    target_type = str(payload.get("target_type") or "")
    if target_type not in {"word", "span", "phrase"}:
        raise ValueError("Guidance target must be a word, connected span or phrase.")
    word_ids = [str(item) for item in payload.get("word_ids", [])]
    available_ids = [word["word_id"] for word in phrase["words"]]
    if len(word_ids) != len(set(word_ids)) or any(item not in available_ids for item in word_ids):
        raise ValueError("A selected word does not belong to this lyric phrase.")
    if target_type == "phrase" and word_ids:
        raise ValueError("Phrase guidance must not contain word targets.")
    if target_type == "word" and len(word_ids) != 1:
        raise ValueError("Word guidance requires exactly one aligned word.")
    if target_type == "span":
        positions = [available_ids.index(item) for item in word_ids]
        if len(positions) < 2 or positions != list(range(min(positions), max(positions) + 1)):
            raise ValueError("Guidance spans must use connected aligned words.")

    ai_reference = payload.get("original_ai_annotation_reference")
    source = "ai_override" if ai_reference else "manual"
    if ai_reference:
        ai_reference = str(ai_reference)
        if known_ai_mark_ids is not None and ai_reference not in known_ai_mark_ids:
            raise ValueError("The selected AI guidance mark does not belong to this project.")

    technique = _validate_text(payload.get("manual_technique"), "technique", 80)
    register = _validate_text(payload.get("manual_register"), "register", 80)
    if technique and technique not in TECHNIQUES:
        raise ValueError("Unsupported singing technique.")
    if register and register not in REGISTERS:
        raise ValueError("Unsupported vocal register.")
    label = _validate_text(payload.get("short_label"), "short label", 60)
    description = _validate_text(payload.get("manual_description"), "manual description", 2000)
    if not any((
        technique,
        register and register != "Not specified",
        description,
        payload.get("hidden"),
    )):
        raise ValueError("Add a technique, register, or manual description.")

    selected_words = [word for word in phrase["words"] if word["word_id"] in word_ids]
    start = selected_words[0]["start_time_s"] if selected_words else phrase["start_time_s"]
    end = selected_words[-1]["end_time_s"] if selected_words else phrase["end_time_s"]
    now = utc_now()
    return {
        "annotation_id": annotation_id,
        "project_id": project_id,
        "target_type": target_type,
        "phrase_id": phrase_id,
        "word_ids": word_ids,
        "start_time_s": start,
        "end_time_s": end,
        "original_ai_annotation_reference": ai_reference,
        "manual_technique": technique or None,
        "manual_register": register or "Not specified",
        "short_label": label or None,
        "manual_description": description,
        "hidden": bool(payload.get("hidden", False)),
        "created_at_utc": created_at,
        "last_modified_at_utc": now,
        "source": source,
        "target_text": (
            " ".join(word["text"] for word in selected_words)
            if selected_words else phrase["text"]
        ),
        "needs_remapping": False,
    }


def save_annotation(
    project_id: str,
    payload: dict[str, Any],
    *,
    annotation_id: str | None = None,
    known_ai_mark_ids: set[str] | None = None,
) -> dict[str, Any]:
    directory = project_directory(project_id)
    with project_write_lock(directory):
        document = load_manual_guidance(project_id)
        existing = next(
            (item for item in document["annotations"] if item.get("annotation_id") == annotation_id),
            None,
        )
        if annotation_id is None and payload.get("original_ai_annotation_reference"):
            existing = next(
                (
                    item for item in document["annotations"]
                    if item.get("original_ai_annotation_reference")
                    == payload.get("original_ai_annotation_reference")
                ),
                None,
            )
        if annotation_id and existing is None:
            raise KeyError("Manual guidance annotation was not found.")
        identifier = str(existing.get("annotation_id")) if existing else (
            annotation_id or f"manual_{uuid.uuid4().hex}"
        )
        annotation = _validated_annotation(
            project_id,
            payload,
            annotation_id=identifier,
            created_at=str(existing.get("created_at_utc")) if existing else utc_now(),
            known_ai_mark_ids=known_ai_mark_ids,
        )
        if existing:
            document["annotations"][document["annotations"].index(existing)] = annotation
        else:
            document["annotations"].append(annotation)
        document["updated_at_utc"] = utc_now()
        atomic_write_json(artifact_path(project_id), document)
        return annotation


def delete_annotation(project_id: str, annotation_id: str) -> bool:
    if not ANNOTATION_ID_PATTERN.fullmatch(annotation_id):
        raise ValueError("Invalid manual guidance annotation ID.")
    directory = project_directory(project_id)
    with project_write_lock(directory):
        document = load_manual_guidance(project_id)
        before = len(document["annotations"])
        document["annotations"] = [
            item for item in document["annotations"]
            if item.get("annotation_id") != annotation_id
        ]
        if len(document["annotations"]) == before:
            return False
        document["updated_at_utc"] = utc_now()
        atomic_write_json(artifact_path(project_id), document)
        return True
