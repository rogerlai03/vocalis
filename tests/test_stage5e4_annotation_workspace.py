import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from app.experimental.prepare_semantic_phrase_annotations import CSV_FIELDS
from app.experimental.semantic_annotation_validation import validate_annotation
from app.experimental.semantic_annotation_workspace import (
    AnnotationStore,
    blank_summary,
    select_diagnostic_subset,
)


ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = ROOT / "data" / "evaluation" / "semantic_phrase_annotations.csv"


def base_row(phrase_id="line_01", text="I wait beneath the moon"):
    row = {field: "" for field in CSV_FIELDS}
    row.update(
        {
            "project_id": "song_a",
            "song_id": "song_a",
            "phrase_id": phrase_id,
            "previous_phrase": "You left without a word",
            "current_phrase": text,
            "next_phrase": "Will you return tonight?",
            "phrase_position": "middle",
            "repeated_section": "unique",
            "annotation_status": "unannotated",
            "review_status": "not_reviewed",
            "split": "train",
            "phrase_start_s": "1.0",
            "phrase_end_s": "3.0",
            "alignment_coverage": "1.0",
            "source_lyrics_status": "confirmed",
            "existing_emotion_evidence": "",
            "salient_words": "[]",
            "candidate_tags": '["phrase_type:direct_or_contextual"]',
            "source_context_sha256": "a" * 64,
        }
    )
    return row


def valid_values():
    return {
        "literal_meaning": "The speaker waits under the moon.",
        "implied_meaning": "The waiting may suggest loneliness and lingering hope.",
        "emotional_direction": "lonely determination",
        "lyric_evidence": ["wait beneath the moon"],
        "poetic_device": "imagery",
        "interpretation_confidence": "medium",
        "uncertainty_notes": ["The listener's identity is unclear."],
        "annotator_id": "human_a",
        "comments": "",
    }


def make_store(tmp_path, rows=None):
    csv_path = tmp_path / "semantic_phrase_annotations.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows or [base_row()])
    return AnnotationStore(
        csv_path=csv_path,
        summaries_path=tmp_path / "summaries.json",
        diagnostic_path=tmp_path / "diagnostic.json",
        backups_dir=tmp_path / "backups",
        projects_root=tmp_path / "projects",
        settings_path=tmp_path / "settings.json",
    )


def approve_summary(store):
    store.save_summary(
        {
            "actor_type": "human",
            "project_id": "song_a",
            "values": {
                "central_situation": "The speaker waits for someone after a painful separation.",
                "themes": ["absence", "hope"],
                "emotional_atmosphere": "Quietly lonely but still hopeful.",
                "emotional_progression": "The speaker moves from hurt toward cautious hope.",
                "recurring_imagery": ["moon"],
                "uncertainty_notes": ["The relationship is not explicitly defined."],
                "supporting_phrase_ids": ["line_01"],
                "annotator_id": "human_a",
                "comments": "",
            },
        },
        complete=True,
    )
    store.review_summary(
        {
            "actor_type": "human",
            "project_id": "song_a",
            "decision": "approved",
            "values": {"reviewer_id": "human_b", "reviewer_comments": "Grounded."},
        }
    )


def test_unannotated_rows_and_new_song_summaries_remain_blank(tmp_path):
    store = make_store(tmp_path)
    row = store.rows[0]
    assert row["annotation_status"] == "unannotated"
    assert all(not row[field] for field in ("literal_meaning", "implied_meaning", "emotional_direction"))
    summary = store.summaries[0]
    assert summary == blank_summary("song_a")
    assert not summary["central_situation"]


def test_automatic_models_cannot_approve(tmp_path):
    store = make_store(tmp_path)
    store.complete_annotation(
        {"actor_type": "human", "project_id": "song_a", "phrase_id": "line_01", "values": valid_values()}
    )
    with pytest.raises(PermissionError):
        store.review_annotation(
            {
                "actor_type": "model",
                "project_id": "song_a",
                "phrase_id": "line_01",
                "decision": "approved",
                "values": {"reviewer_id": "qwen", "reviewer_comments": ""},
            }
        )


def test_lyric_evidence_must_be_in_displayed_context():
    row = base_row()
    row.update(valid_values())
    row["lyric_evidence"] = '["a beach in Paris"]'
    result = validate_annotation(row)
    assert any("not present" in error for error in result["errors"])


def test_normal_capitalized_words_are_not_treated_as_named_entities():
    row = base_row()
    row.update(valid_values())
    row["implied_meaning"] = "Love may represent memory, companionship, and togetherness under the Moon."
    result = validate_annotation(row)
    assert not any("proper noun" in issue for issue in result["errors"] + result["warnings"])


def test_word_limits_are_enforced():
    row = base_row()
    row.update(valid_values())
    row["literal_meaning"] = "word " * 60
    result = validate_annotation(row)
    assert any("literal_meaning severely exceeds" in error for error in result["errors"])


def test_moderate_word_limit_overrun_is_only_a_warning():
    row = base_row()
    row.update(valid_values())
    row["literal_meaning"] = "word " * 40
    result = validate_annotation(row)
    assert not any("literal_meaning" in error for error in result["errors"])
    assert any("literal_meaning exceeds" in warning for warning in result["warnings"])


def test_short_vocalisations_reject_invented_narratives():
    row = base_row(text="Ooh")
    row.update(valid_values())
    row["lyric_evidence"] = '["Ooh"]'
    row["literal_meaning"] = "The singer visits Paris after a wedding and recounts a detailed secret history."
    result = validate_annotation(row)
    assert any("vocalisation" in error or "unsupported" in error for error in result["errors"])


def test_approved_repeat_can_be_reused_only_as_draft(tmp_path):
    source = base_row("line_01", "I wait beneath the moon")
    target = base_row("line_09", "I wait beneath the moon")
    source["repeated_section"] = target["repeated_section"] = "repeat_abc:1/2"
    store = make_store(tmp_path, [source, target])
    approve_summary(store)
    store.complete_annotation(
        {"actor_type": "human", "project_id": "song_a", "phrase_id": "line_01", "values": valid_values()}
    )
    store.review_annotation(
        {
            "actor_type": "human",
            "project_id": "song_a",
            "phrase_id": "line_01",
            "decision": "approved",
            "values": {"reviewer_id": "human_b", "reviewer_comments": "Grounded."},
        }
    )
    reused = store.reuse_repeat(
        {
            "actor_type": "human",
            "project_id": "song_a",
            "phrase_id": "line_09",
            "source_project_id": "song_a",
            "source_phrase_id": "line_01",
            "annotator_id": "human_a",
        }
    )
    assert reused["literal_meaning"] == valid_values()["literal_meaning"]
    assert reused["annotation_status"] == "draft"
    assert reused["review_status"] == "not_reviewed"


def test_rejected_rows_require_reviewer_comments(tmp_path):
    store = make_store(tmp_path)
    store.complete_annotation(
        {"actor_type": "human", "project_id": "song_a", "phrase_id": "line_01", "values": valid_values()}
    )
    with pytest.raises(ValueError, match="reviewer comments"):
        store.review_annotation(
            {
                "actor_type": "human",
                "project_id": "song_a",
                "phrase_id": "line_01",
                "decision": "changes_requested",
                "values": {"reviewer_id": "human_b", "reviewer_comments": ""},
            }
        )


def test_song_splits_and_diagnostic_membership_remain_identifiable():
    with REAL_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = select_diagnostic_subset(rows, target=30)
    assert len(selected) == 30
    assert all(item["project_id"] and item["phrase_id"] and item["categories"] for item in selected)
    song_splits = {}
    for row in rows:
        song_splits.setdefault(row["song_id"], set()).add(row["split"])
    assert all(len(values) == 1 for values in song_splits.values())


def test_saved_annotation_persists_after_store_restart(tmp_path):
    store = make_store(tmp_path)
    store.save_annotation(
        {"actor_type": "human", "project_id": "song_a", "phrase_id": "line_01", "values": valid_values()}
    )
    reopened = AnnotationStore(
        store.csv_path,
        store.summaries_path,
        store.diagnostic_path,
        store.backups_dir,
        store.projects_root,
        store.settings_path,
    )
    assert reopened.rows[0]["implied_meaning"] == valid_values()["implied_meaning"]
    assert reopened.rows[0]["annotation_status"] == "draft"
    assert list(store.backups_dir.glob("*.csv"))


def test_one_click_solo_approval_applies_defaults_and_summary_is_advisory(tmp_path):
    store = make_store(tmp_path)
    result = store.solo_approve(
        {
            "actor_type": "human",
            "project_id": "song_a",
            "phrase_id": "line_01",
            "values": valid_values(),
        }
    )
    assert result["annotation_status"] == "annotated"
    assert result["review_status"] == "approved"
    assert result["annotator_id"] == "roger"
    assert result["reviewer_id"] == "roger_self_review"
    assert result["reviewed_at_utc"]
    assert any("summary" in warning.casefold() for warning in result["validation"]["warnings"])
    assert store.progress()["diagnostic_approved"] == 1


def test_workspace_defaults_can_be_changed_once_and_are_reused(tmp_path):
    store = make_store(tmp_path)
    store.save_settings(
        {
            "actor_type": "human",
            "values": {
                "solo_researcher_mode": True,
                "diagnostic_fast_review": True,
                "annotator_id": "researcher_one",
                "reviewer_id": "researcher_one_self_review",
            },
        }
    )
    result = store.solo_approve(
        {
            "actor_type": "human",
            "project_id": "song_a",
            "phrase_id": "line_01",
            "values": valid_values(),
        }
    )
    assert result["annotator_id"] == "researcher_one"
    assert result["reviewer_id"] == "researcher_one_self_review"


def test_opening_workspace_never_auto_approves_a_draft(tmp_path):
    store = make_store(tmp_path)
    assert store.rows[0]["review_status"] == "not_reviewed"
    reopened = AnnotationStore(
        store.csv_path,
        store.summaries_path,
        store.diagnostic_path,
        store.backups_dir,
        store.projects_root,
        store.settings_path,
    )
    assert reopened.rows[0]["review_status"] == "not_reviewed"
    assert reopened.progress()["approved"] == 0


def test_fast_review_contains_only_the_30_diagnostic_rows(tmp_path):
    rows = []
    for index in range(35):
        row = base_row(f"line_{index + 1:02d}", f"I wait beneath the moon {index}")
        row["candidate_tags"] = (
            '["phrase_type:direct_or_contextual"]' if index < 30 else "[]"
        )
        rows.append(row)
    store = make_store(tmp_path, rows)
    fast_rows = store.fast_review_rows()
    diagnostic_keys = {
        (item["project_id"], item["phrase_id"]) for item in store.diagnostic
    }
    assert len(fast_rows) == 30
    assert {(row["project_id"], row["phrase_id"]) for row in fast_rows} == diagnostic_keys


def test_workspace_writes_only_configured_evaluation_artifacts(tmp_path):
    production_sentinel = tmp_path / "projects" / "song_a" / "project.json"
    production_sentinel.parent.mkdir(parents=True)
    production_sentinel.write_text('{"untouched": true}', encoding="utf-8")
    before = production_sentinel.read_bytes()
    store = make_store(tmp_path)
    store.save_annotation(
        {"actor_type": "human", "project_id": "song_a", "phrase_id": "line_01", "values": valid_values()}
    )
    assert production_sentinel.read_bytes() == before
    source = (ROOT / "app" / "experimental" / "semantic_annotation_workspace.py").read_text(encoding="utf-8")
    assert "project.json" in source  # Explicitly documented as never accessed.
    assert "app.local_api" not in source


def test_static_workspace_assets_exist():
    root = ROOT / "research" / "semantic_annotation_workspace"
    assert (root / "index.html").exists()
    assert (root / "workspace.css").exists()
    assert (root / "workspace.js").exists()
    script = (root / "workspace.js").read_text(encoding="utf-8")
    assert "soloApprove" in script
    assert 'event.key==="Enter"' in script
    assert 'event.key==="ArrowLeft"' in script
    assert 'event.key==="ArrowRight"' in script
