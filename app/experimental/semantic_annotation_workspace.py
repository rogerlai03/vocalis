"""Local-only human annotation and review workspace for Stage 5E.4.

This server is deliberately separate from the production API and frontend.  It
never calls a language model and never reads or writes project.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import shutil
import tempfile
import threading
import time
import webbrowser
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

from app.experimental.prepare_semantic_phrase_annotations import (
    CSV_FIELDS,
    TARGET_FIELDS,
    normalize_text,
)
from app.experimental.semantic_annotation_validation import (
    list_value,
    require_human_actor,
    validate_annotation,
    validate_summary,
)
from app.lyric_text_normalization import normalization_record


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "evaluation" / "semantic_phrase_annotations.csv"
DEFAULT_SUMMARIES = PROJECT_ROOT / "data" / "evaluation" / "semantic_song_summaries.json"
DEFAULT_DIAGNOSTIC = PROJECT_ROOT / "data" / "evaluation" / "semantic_diagnostic_subset.json"
DEFAULT_SETTINGS = PROJECT_ROOT / "data" / "evaluation" / "semantic_annotation_workspace_settings.json"
DEFAULT_BACKUPS = PROJECT_ROOT / "data" / "evaluation" / "semantic_annotation_backups"
DEFAULT_STATIC = PROJECT_ROOT / "research" / "semantic_annotation_workspace"
DEFAULT_PROJECTS = PROJECT_ROOT / "data" / "projects"

ANNOTATION_EDITABLE_FIELDS = (
    *TARGET_FIELDS,
    "annotator_id",
    "comments",
)
REVIEW_EDITABLE_FIELDS = ("reviewer_id", "reviewer_comments")
LIST_FIELDS = {"lyric_evidence", "uncertainty_notes"}

DEFAULT_WORKSPACE_SETTINGS = {
    "solo_researcher_mode": True,
    "annotator_id": "roger",
    "reviewer_id": "roger_self_review",
    "diagnostic_fast_review": True,
}


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def display_name(project_id: str) -> str:
    return " ".join(part.capitalize() for part in project_id.replace("-", "_").split("_") if part)


def blank_summary(project_id: str) -> dict[str, Any]:
    return {
        "project_id": project_id,
        "song_id": project_id,
        "display_name": display_name(project_id),
        "central_situation": "",
        "themes": [],
        "emotional_atmosphere": "",
        "emotional_progression": "",
        "recurring_imagery": [],
        "uncertainty_notes": [],
        "supporting_phrase_ids": [],
        "annotator_id": "",
        "annotation_status": "unannotated",
        "reviewer_id": "",
        "review_status": "not_reviewed",
        "comments": "",
        "reviewer_comments": "",
        "updated_at_utc": None,
    }


def _tags(row: Mapping[str, Any]) -> set[str]:
    return set(list_value(row.get("candidate_tags")))


def diagnostic_categories(row: Mapping[str, Any]) -> list[str]:
    tags = _tags(row)
    categories: list[str] = []
    if "phrase_type:direct_or_contextual" in tags:
        categories.append("direct_emotional")
    if tags.intersection(
        {
            "phrase_type:poetic_imagery_candidate",
            "phrase_type:metaphor_candidate",
            "phrase_type:figurative_comparison_candidate",
        }
    ):
        categories.append("poetic")
    if "phrase_type:rhetorical_question_candidate" in tags:
        categories.append("rhetorical_question")
    if "phrase_type:repeated_section" in tags:
        categories.append("repeated_chorus")
    if "phrase_type:numerical_lyric" in tags:
        categories.append("numeric_lyric")
    if "phrase_type:short_vocalisation" in tags:
        categories.append("short_vocalisation")
    if tags.intersection(
        {
            "phrase_type:unclear_meaning_candidate",
            "phrase_type:short_or_context_dependent",
            "review_priority:emotion_ambiguous",
        }
    ):
        categories.append("insufficient_context")
    return categories


def select_diagnostic_subset(rows: Sequence[Mapping[str, Any]], target: int = 30) -> list[dict[str, Any]]:
    """Select routing examples only; never generate semantic labels."""

    category_order = (
        "direct_emotional",
        "poetic",
        "rhetorical_question",
        "repeated_chorus",
        "numeric_lyric",
        "short_vocalisation",
        "insufficient_context",
    )
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for category in diagnostic_categories(row):
            by_category[category].append(row)

    selected: dict[tuple[str, str], dict[str, Any]] = {}
    # First pass guarantees category and project breadth where examples exist.
    for category in category_order:
        candidates = sorted(
            by_category.get(category, []),
            key=lambda row: (str(row.get("project_id")), str(row.get("phrase_id"))),
        )
        used_projects: set[str] = set()
        for row in candidates:
            key = (str(row["project_id"]), str(row["phrase_id"]))
            if str(row["project_id"]) in used_projects or key in selected:
                continue
            selected[key] = {
                "project_id": key[0],
                "phrase_id": key[1],
                "categories": diagnostic_categories(row),
            }
            used_projects.add(key[0])
            if len(used_projects) >= 4:
                break

    # Fill deterministically, favouring rows that cover more categories.
    remaining = sorted(
        rows,
        key=lambda row: (
            -len(diagnostic_categories(row)),
            str(row.get("project_id")),
            str(row.get("phrase_id")),
        ),
    )
    for row in remaining:
        if len(selected) >= target:
            break
        key = (str(row["project_id"]), str(row["phrase_id"]))
        categories = diagnostic_categories(row)
        if key in selected or not categories:
            continue
        selected[key] = {"project_id": key[0], "phrase_id": key[1], "categories": categories}
    return list(selected.values())[:target]


class AnnotationStore:
    def __init__(
        self,
        csv_path: Path = DEFAULT_CSV,
        summaries_path: Path = DEFAULT_SUMMARIES,
        diagnostic_path: Path = DEFAULT_DIAGNOSTIC,
        backups_dir: Path = DEFAULT_BACKUPS,
        projects_root: Path = DEFAULT_PROJECTS,
        settings_path: Path = DEFAULT_SETTINGS,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.summaries_path = Path(summaries_path)
        self.diagnostic_path = Path(diagnostic_path)
        self.backups_dir = Path(backups_dir)
        self.projects_root = Path(projects_root)
        self.settings_path = Path(settings_path)
        self.lock = threading.RLock()
        self.rows = self._load_rows()
        self.summaries = self._load_or_create_summaries()
        self.diagnostic = self._load_or_create_diagnostic()
        self.settings = self._load_or_create_settings()
        if tuple(self._source_fields) != CSV_FIELDS:
            self._save_rows(reason="schema_migration", backup=True)

    def _load_rows(self) -> list[dict[str, str]]:
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            self._source_fields = tuple(reader.fieldnames or ())
            rows = []
            for source in reader:
                row = {field: str(source.get(field) or "") for field in CSV_FIELDS}
                rows.append(row)
        if not rows:
            raise ValueError(f"No annotation rows found in {self.csv_path}")
        return rows

    def _load_or_create_summaries(self) -> list[dict[str, Any]]:
        project_ids = sorted({row["project_id"] for row in self.rows})
        if self.summaries_path.exists():
            payload = json.loads(self.summaries_path.read_text(encoding="utf-8"))
            loaded = list(payload.get("summaries") or [])
            existing = {str(item.get("project_id")): item for item in loaded}
            summaries = [existing.get(project_id, blank_summary(project_id)) for project_id in project_ids]
        else:
            summaries = [blank_summary(project_id) for project_id in project_ids]
            self._atomic_json(
                self.summaries_path,
                {"schema_version": 1, "human_controlled": True, "summaries": summaries},
            )
        return summaries

    def _load_or_create_diagnostic(self) -> list[dict[str, Any]]:
        if self.diagnostic_path.exists():
            payload = json.loads(self.diagnostic_path.read_text(encoding="utf-8"))
            return list(payload.get("phrases") or [])
        selected = select_diagnostic_subset(self.rows)
        self._atomic_json(
            self.diagnostic_path,
            {
                "schema_version": 1,
                "purpose": "Human annotation routing only; categories are not semantic labels.",
                "created_at_utc": utc_timestamp(),
                "phrases": selected,
            },
        )
        return selected

    def _load_or_create_settings(self) -> dict[str, Any]:
        if self.settings_path.exists():
            loaded = json.loads(self.settings_path.read_text(encoding="utf-8"))
            return {**DEFAULT_WORKSPACE_SETTINGS, **loaded}
        settings = dict(DEFAULT_WORKSPACE_SETTINGS)
        self._atomic_json(self.settings_path, settings)
        return settings

    def _backup(self, path: Path, reason: str) -> None:
        if not path.exists():
            return
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime()) + f"_{time.time_ns() % 1_000_000:06d}"
        destination = self.backups_dir / f"{path.stem}_{stamp}_{reason}{path.suffix}"
        shutil.copy2(path, destination)

    @staticmethod
    def _atomic_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            temporary = Path(handle.name)
        os.replace(temporary, path)

    def _save_rows(self, reason: str, backup: bool = True) -> None:
        if backup:
            self._backup(self.csv_path, reason)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8-sig", newline="", dir=self.csv_path.parent, delete=False
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
            temporary = Path(handle.name)
        os.replace(temporary, self.csv_path)

    def _save_summaries(self, reason: str) -> None:
        self._backup(self.summaries_path, reason)
        self._atomic_json(
            self.summaries_path,
            {"schema_version": 1, "human_controlled": True, "summaries": self.summaries},
        )

    def _row(self, project_id: str, phrase_id: str) -> dict[str, str]:
        for row in self.rows:
            if row["project_id"] == project_id and row["phrase_id"] == phrase_id:
                return row
        raise KeyError(f"Unknown phrase: {project_id}:{phrase_id}")

    def _summary(self, project_id: str) -> dict[str, Any]:
        for summary in self.summaries:
            if summary["project_id"] == project_id:
                return summary
        raise KeyError(f"Unknown project summary: {project_id}")

    @staticmethod
    def _serialize_field(field: str, value: Any) -> str:
        if field in LIST_FIELDS:
            return json.dumps(list_value(value), ensure_ascii=False)
        return str(value or "")

    def save_annotation(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        require_human_actor(payload)
        with self.lock:
            row = self._row(str(payload["project_id"]), str(payload["phrase_id"]))
            values = payload.get("values") or {}
            for field in (*ANNOTATION_EDITABLE_FIELDS, *REVIEW_EDITABLE_FIELDS):
                if field in values:
                    row[field] = self._serialize_field(field, values[field])
            row["annotation_status"] = "draft"
            if row["review_status"] in {"approved", "changes_requested"}:
                row["review_status"] = "not_reviewed"
                row["reviewer_id"] = ""
                row["reviewer_comments"] = ""
                row["reviewed_at_utc"] = ""
            self._save_rows("draft")
            return self.phrase_payload(row)

    def complete_annotation(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        result = self.save_annotation(payload)
        with self.lock:
            row = self._row(str(payload["project_id"]), str(payload["phrase_id"]))
            validation = validate_annotation(row)
            if validation["errors"]:
                raise ValueError(" | ".join(validation["errors"]))
            row["annotation_status"] = "annotated"
            row["review_status"] = "in_review"
            self._save_rows("complete")
            result = self.phrase_payload(row)
            result["validation"] = validation
            return result

    def review_annotation(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        require_human_actor(payload)
        decision = str(payload.get("decision") or "")
        if decision not in {"approved", "changes_requested"}:
            raise ValueError("decision must be approved or changes_requested")
        with self.lock:
            row = self._row(str(payload["project_id"]), str(payload["phrase_id"]))
            values = payload.get("values") or {}
            for field in REVIEW_EDITABLE_FIELDS:
                if field in values:
                    row[field] = str(values[field] or "")
            if decision == "changes_requested" and not row["reviewer_comments"].strip():
                raise ValueError("reviewer comments are required when requesting changes")
            validation = validate_annotation(
                row,
                for_approval=decision == "approved",
                solo_mode=bool(self.settings.get("solo_researcher_mode", True)),
            )
            if decision == "approved":
                summary = self._summary(row["project_id"])
                if summary["review_status"] != "approved":
                    validation["warnings"].append(
                        "Song summary is not approved; phrase approval is still allowed."
                    )
            if validation["errors"]:
                raise ValueError(" | ".join(validation["errors"]))
            row["review_status"] = decision
            row["reviewed_at_utc"] = utc_timestamp()
            self._save_rows("review")
            result = self.phrase_payload(row)
            result["validation"] = validation
            return result

    def solo_approve(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Save and approve one visible draft after an explicit human action."""

        require_human_actor(payload)
        if not self.settings.get("solo_researcher_mode", True):
            raise ValueError("Solo researcher mode is disabled in workspace settings")
        with self.lock:
            row = self._row(str(payload["project_id"]), str(payload["phrase_id"]))
            values = payload.get("values") or {}
            for field in ANNOTATION_EDITABLE_FIELDS:
                if field in values:
                    row[field] = self._serialize_field(field, values[field])
            row["annotator_id"] = str(self.settings["annotator_id"])
            row["reviewer_id"] = str(self.settings["reviewer_id"])
            row["annotation_status"] = "annotated"
            row["review_status"] = "approved"
            row["reviewed_at_utc"] = utc_timestamp()
            validation = validate_annotation(row, for_approval=True, solo_mode=True)
            summary = self._summary(row["project_id"])
            if summary["review_status"] != "approved":
                validation["warnings"].append(
                    "Song summary is not approved; phrase approval is allowed in solo mode."
                )
            if validation["errors"]:
                row["annotation_status"] = "draft"
                row["review_status"] = "not_reviewed"
                row["reviewed_at_utc"] = ""
                self._save_rows("solo_approval_blocked")
                raise ValueError(" | ".join(validation["errors"]))
            self._save_rows("solo_approval")
            result = self.phrase_payload(row)
            result["validation"] = validation
            return result

    def save_settings(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        require_human_actor(payload)
        values = payload.get("values") or {}
        with self.lock:
            settings = dict(self.settings)
            if "solo_researcher_mode" in values:
                settings["solo_researcher_mode"] = bool(values["solo_researcher_mode"])
            if "diagnostic_fast_review" in values:
                settings["diagnostic_fast_review"] = bool(values["diagnostic_fast_review"])
            for field in ("annotator_id", "reviewer_id"):
                if field in values:
                    value = str(values[field] or "").strip()
                    if not value:
                        raise ValueError(f"{field} cannot be blank")
                    settings[field] = value
            self.settings = settings
            self._backup(self.settings_path, "settings")
            self._atomic_json(self.settings_path, settings)
            return settings

    def reuse_repeat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        require_human_actor(payload)
        with self.lock:
            target = self._row(str(payload["project_id"]), str(payload["phrase_id"]))
            source = self._row(str(payload["source_project_id"]), str(payload["source_phrase_id"]))
            if source["review_status"] != "approved":
                raise ValueError("Only an approved human interpretation may be reused")
            if source["song_id"] != target["song_id"] or normalize_text(source["current_phrase"]) != normalize_text(target["current_phrase"]):
                raise ValueError("Repeat reuse requires the same song and exact normalized phrase")
            for field in TARGET_FIELDS:
                target[field] = source[field]
            target["annotator_id"] = str(payload.get("annotator_id") or "")
            target["annotation_status"] = "draft"
            target["reviewer_id"] = ""
            target["review_status"] = "not_reviewed"
            target["reviewer_comments"] = ""
            note = f"Reused from approved repeat {source['phrase_id']}; context still requires human review."
            target["comments"] = "\n".join(filter(None, [target["comments"].strip(), note]))
            self._save_rows("repeat_reuse")
            return self.phrase_payload(target)

    def save_summary(self, payload: Mapping[str, Any], *, complete: bool = False) -> dict[str, Any]:
        require_human_actor(payload)
        with self.lock:
            summary = self._summary(str(payload["project_id"]))
            values = payload.get("values") or {}
            editable = {
                "central_situation", "themes", "emotional_atmosphere", "emotional_progression",
                "recurring_imagery", "uncertainty_notes", "supporting_phrase_ids", "annotator_id", "comments",
            }
            list_fields = {"themes", "recurring_imagery", "uncertainty_notes", "supporting_phrase_ids"}
            for field in editable:
                if field in values:
                    summary[field] = list_value(values[field]) if field in list_fields else str(values[field] or "")
            summary["annotation_status"] = "draft"
            summary["review_status"] = "not_reviewed"
            summary["reviewer_id"] = ""
            summary["reviewer_comments"] = ""
            if complete:
                validation = self._validate_summary_with_project(summary)
                if validation["errors"]:
                    raise ValueError(" | ".join(validation["errors"]))
                summary["annotation_status"] = "annotated"
                summary["review_status"] = "in_review"
            summary["updated_at_utc"] = utc_timestamp()
            self._save_summaries("summary")
            if any(
                row["project_id"] == summary["project_id"] and row["song_context_summary"]
                for row in self.rows
            ):
                for row in self.rows:
                    if row["project_id"] == summary["project_id"]:
                        row["song_context_summary"] = ""
                self._save_rows("summary_unverified")
            return summary

    def review_summary(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        require_human_actor(payload)
        decision = str(payload.get("decision") or "")
        if decision not in {"approved", "changes_requested"}:
            raise ValueError("decision must be approved or changes_requested")
        with self.lock:
            summary = self._summary(str(payload["project_id"]))
            values = payload.get("values") or {}
            summary["reviewer_id"] = str(values.get("reviewer_id") or "")
            summary["reviewer_comments"] = str(values.get("reviewer_comments") or "")
            if decision == "changes_requested" and not summary["reviewer_comments"].strip():
                raise ValueError("reviewer comments are required when requesting changes")
            validation = self._validate_summary_with_project(
                summary, for_approval=decision == "approved"
            )
            if validation["errors"]:
                raise ValueError(" | ".join(validation["errors"]))
            summary["review_status"] = decision
            summary["updated_at_utc"] = utc_timestamp()
            self._save_summaries("summary_review")
            for row in self.rows:
                if row["project_id"] == summary["project_id"]:
                    row["song_context_summary"] = (
                        summary["central_situation"] if decision == "approved" else ""
                    )
            self._save_rows("summary_review")
            return summary

    def _validate_summary_with_project(
        self,
        summary: Mapping[str, Any],
        *,
        for_approval: bool = False,
    ) -> dict[str, list[str]]:
        validation = validate_summary(summary, for_approval=for_approval)
        valid_phrase_ids = {
            row["phrase_id"]
            for row in self.rows
            if row["project_id"] == summary["project_id"]
        }
        for phrase_id in list_value(summary.get("supporting_phrase_ids")):
            if phrase_id not in valid_phrase_ids:
                validation["errors"].append(
                    f"supporting phrase ID is not in this song: {phrase_id}"
                )
        return validation

    def repeat_source(self, row: Mapping[str, Any]) -> dict[str, str] | None:
        if row.get("repeated_section") == "unique":
            return None
        for candidate in self.rows:
            if (
                candidate["song_id"] == row["song_id"]
                and candidate["phrase_id"] != row["phrase_id"]
                and normalize_text(candidate["current_phrase"]) == normalize_text(row["current_phrase"])
                and candidate["review_status"] == "approved"
            ):
                return {"project_id": candidate["project_id"], "phrase_id": candidate["phrase_id"]}
        return None

    def phrase_payload(self, row: Mapping[str, str]) -> dict[str, Any]:
        output: dict[str, Any] = dict(row)
        for field in LIST_FIELDS | {"salient_words", "candidate_tags"}:
            output[field] = list_value(row.get(field))
        evidence = str(row.get("existing_emotion_evidence") or "").strip()
        output["existing_emotion_evidence"] = json.loads(evidence) if evidence else None
        output["normalization"] = normalization_record(row["current_phrase"])
        output["diagnostic_categories"] = diagnostic_categories(row)
        output["repeat_source"] = self.repeat_source(row)
        return output

    def progress(self) -> dict[str, Any]:
        diagnostic_keys = {(item["project_id"], item["phrase_id"]) for item in self.diagnostic}
        return {
            "total": len(self.rows),
            "by_annotation_status": dict(Counter(row["annotation_status"] for row in self.rows)),
            "by_review_status": dict(Counter(row["review_status"] for row in self.rows)),
            "approved": sum(row["review_status"] == "approved" for row in self.rows),
            "diagnostic_total": len(self.diagnostic),
            "diagnostic_approved": sum(
                row["review_status"] == "approved"
                and (row["project_id"], row["phrase_id"]) in diagnostic_keys
                for row in self.rows
            ),
            "summaries_total": len(self.summaries),
            "summaries_approved": sum(item["review_status"] == "approved" for item in self.summaries),
        }

    def fast_review_rows(self) -> list[dict[str, Any]]:
        """Return exactly the human-selected diagnostic queue, in saved order."""

        rows_by_key = {
            (row["project_id"], row["phrase_id"]): row
            for row in self.rows
        }
        return [
            self.phrase_payload(rows_by_key[(item["project_id"], item["phrase_id"])])
            for item in self.diagnostic
            if (item["project_id"], item["phrase_id"]) in rows_by_key
        ]

    def state(self) -> dict[str, Any]:
        diagnostic_keys = {(item["project_id"], item["phrase_id"]) for item in self.diagnostic}
        phrases = []
        for row in self.rows:
            item = self.phrase_payload(row)
            item["in_diagnostic_subset"] = (row["project_id"], row["phrase_id"]) in diagnostic_keys
            phrases.append(item)
        return {
            "schema_version": 1,
            "human_controlled": True,
            "production_isolated": True,
            "phrases": phrases,
            "summaries": self.summaries,
            "diagnostic_subset": self.diagnostic,
            "fast_review_phrase_keys": [
                f"{row['project_id']}:{row['phrase_id']}"
                for row in self.fast_review_rows()
            ],
            "settings": self.settings,
            "progress": self.progress(),
        }

    def jsonl_bytes(self) -> bytes:
        lines = [json.dumps(self.phrase_payload(row), ensure_ascii=False) for row in self.rows]
        return ("\n".join(lines) + "\n").encode("utf-8")

    def csv_bytes(self) -> bytes:
        import io

        handle = io.StringIO(newline="")
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(self.rows)
        return handle.getvalue().encode("utf-8-sig")

    def audio_path(self, project_id: str) -> Path:
        if project_id not in {row["project_id"] for row in self.rows}:
            raise KeyError("Unknown project")
        path = (self.projects_root / project_id / "working" / "stems" / "vocals.wav").resolve()
        root = self.projects_root.resolve()
        if root not in path.parents or not path.exists():
            raise FileNotFoundError("Vocal stem is unavailable")
        return path


class WorkspaceHandler(BaseHTTPRequestHandler):
    server_version = "VocalisSemanticWorkspace/1.0"

    @property
    def app_server(self) -> "WorkspaceServer":
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _payload(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2_000_000:
            raise ValueError("Request is too large")
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/state":
                self._json(HTTPStatus.OK, self.app_server.store.state())
                return
            if parsed.path == "/api/export.csv":
                self._send(HTTPStatus.OK, self.app_server.store.csv_bytes(), "text/csv; charset=utf-8")
                return
            if parsed.path == "/api/export.jsonl":
                self._send(HTTPStatus.OK, self.app_server.store.jsonl_bytes(), "application/x-ndjson; charset=utf-8")
                return
            if parsed.path == "/api/audio":
                project_id = parse_qs(parsed.query).get("project_id", [""])[0]
                self._serve_audio(self.app_server.store.audio_path(project_id))
                return
            self._serve_static(parsed.path)
        except (KeyError, FileNotFoundError) as error:
            self._json(HTTPStatus.NOT_FOUND, {"error": str(error)})
        except Exception as error:  # pragma: no cover - defensive HTTP boundary
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

    def do_POST(self) -> None:  # noqa: N802
        routes = {
            "/api/annotations/save": self.app_server.store.save_annotation,
            "/api/annotations/complete": self.app_server.store.complete_annotation,
            "/api/annotations/review": self.app_server.store.review_annotation,
            "/api/annotations/solo-approve": self.app_server.store.solo_approve,
            "/api/repeats/reuse": self.app_server.store.reuse_repeat,
            "/api/summaries/save": lambda payload: self.app_server.store.save_summary(payload),
            "/api/summaries/complete": lambda payload: self.app_server.store.save_summary(payload, complete=True),
            "/api/summaries/review": self.app_server.store.review_summary,
            "/api/settings/save": self.app_server.store.save_settings,
        }
        try:
            action = routes.get(urlparse(self.path).path)
            if action is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
                return
            self._json(HTTPStatus.OK, {"ok": True, "result": action(self._payload())})
        except (ValueError, KeyError, PermissionError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(error)})

    def _serve_static(self, request_path: str) -> None:
        relative = "index.html" if request_path in {"", "/"} else request_path.lstrip("/")
        path = (self.app_server.static_root / relative).resolve()
        if self.app_server.static_root.resolve() not in path.parents or not path.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
            return
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, path.read_bytes(), media_type)

    def _serve_audio(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        status = HTTPStatus.OK
        if range_header and range_header.startswith("bytes="):
            left, _, right = range_header[6:].partition("-")
            start = int(left or 0)
            end = min(int(right) if right else size - 1, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            self.wfile.write(handle.read(length))


class WorkspaceServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], store: AnnotationStore, static_root: Path = DEFAULT_STATIC):
        self.store = store
        self.static_root = Path(static_root)
        super().__init__(address, WorkspaceHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--open", action="store_true", dest="open_browser")
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--summaries", type=Path, default=DEFAULT_SUMMARIES)
    parser.add_argument("--diagnostic", type=Path, default=DEFAULT_DIAGNOSTIC)
    args = parser.parse_args()

    store = AnnotationStore(args.csv, args.summaries, args.diagnostic)
    if args.initialize_only:
        print(json.dumps(store.progress(), indent=2))
        print(f"Annotation CSV: {store.csv_path}")
        print(f"Song summaries: {store.summaries_path}")
        print(f"Diagnostic subset: {store.diagnostic_path}")
        return

    server = WorkspaceServer((args.host, args.port), store)
    url = f"http://{args.host}:{args.port}/"
    print("Stage 5E.4 human annotation workspace")
    print(f"Open: {url}")
    print("Press Ctrl+C to stop. Production Vocalis services are not used.")
    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
