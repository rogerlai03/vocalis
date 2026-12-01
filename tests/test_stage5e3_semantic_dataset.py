import csv
import json
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from app.experimental.prepare_semantic_phrase_annotations import (
    CSV_FIELDS,
    TARGET_FIELDS,
    assign_song_splits,
    build_rows,
    find_target_leakage,
    repeat_metadata,
    row_to_training_record,
    validate_rows,
)


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "evaluation" / "semantic_phrase_annotations.csv"
SCHEMA_PATH = ROOT / "docs" / "schemas" / "semantic_phrase_training.schema.json"


def read_rows():
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_annotation_set_preserves_blank_unannotated_rows_and_requested_size():
    rows = read_rows()
    assert 150 <= len(rows) <= 250
    assert len({row["project_id"] for row in rows}) >= 5
    unannotated = [row for row in rows if row["annotation_status"] == "unannotated"]
    assert unannotated
    assert all(not row[field] for row in unannotated for field in TARGET_FIELDS)
    assert all(
        row["review_status"] in {"not_reviewed", "in_review", "approved", "changes_requested"}
        for row in rows
    )


def test_csv_has_all_required_and_provenance_fields():
    rows = read_rows()
    assert tuple(rows[0]) == CSV_FIELDS
    assert all(row["source_context_sha256"] for row in rows)
    assert all(row["song_context_summary"] == "" for row in rows)


def test_blank_record_validates_against_json_schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    errors = list(validator.iter_errors(row_to_training_record(read_rows()[0])))
    assert errors == []


def test_song_split_is_deterministic_and_has_no_song_leakage():
    project_ids = ["song_c", "song_a", "song_b", "song_d", "song_e"]
    first = assign_song_splits(project_ids, seed="fixed")
    second = assign_song_splits(list(reversed(project_ids)), seed="fixed")
    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}

    rows = read_rows()
    by_song = {}
    for row in rows:
        by_song.setdefault(row["song_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_song.values())
    assert validate_rows(rows) == []


def test_repeated_phrases_receive_one_repeat_group_and_one_split():
    repeats = repeat_metadata(
        [
            {"text": "A line"},
            {"text": "Another line"},
            {"text": "A line"},
        ]
    )
    assert repeats[0].split(":")[0] == repeats[2].split(":")[0]
    assert repeats[1] == "unique"

    rows = read_rows()
    groups = {}
    for row in rows:
        if row["repeated_section"] == "unique":
            continue
        key = (row["song_id"], row["repeated_section"].split(":", 1)[0])
        groups.setdefault(key, set()).add(row["split"])
    assert groups
    assert all(len(splits) == 1 for splits in groups.values())


def test_near_duplicate_reviewed_targets_crossing_splits_are_rejected():
    base = read_rows()[0]
    left = deepcopy(base)
    right = deepcopy(base)
    for row, project_id, split in ((left, "one", "train"), (right, "two", "test")):
        row.update(
            {
                "project_id": project_id,
                "song_id": project_id,
                "phrase_id": "line_01",
                "split": split,
                "literal_meaning": "The speaker waits for somebody to return.",
                "implied_meaning": "This may express patient hope despite absence.",
                "emotional_direction": "patient longing",
                "lyric_evidence": '["wait"]',
                "poetic_device": "",
                "interpretation_confidence": "medium",
                "uncertainty_notes": "[]",
                "annotator_id": "a1",
                "annotation_status": "annotated",
                "reviewer_id": "r1",
                "review_status": "approved",
            }
        )
    leaks = find_target_leakage([left, right])
    assert len(leaks) == 1
    assert any("near-duplicate target leakage" in error for error in validate_rows([left, right]))


def test_approved_rows_require_human_annotation_and_review_fields():
    row = deepcopy(read_rows()[0])
    row["review_status"] = "approved"
    row["annotator_id"] = ""
    row["reviewer_id"] = ""
    row["literal_meaning"] = ""
    errors = validate_rows([row])
    assert any("approved annotation missing" in error for error in errors)


def test_extractor_never_imports_model_generated_semantic_targets():
    source = (
        ROOT / "app" / "experimental" / "prepare_semantic_phrase_annotations.py"
    ).read_text(encoding="utf-8")
    assert "imagined_situation" not in source
    assert "simple_lyric_meaning" not in source
    assert "bart_fusion" not in source.casefold()
    assert "qwen" not in source.casefold()
    assert "phi" not in source.casefold()


def test_builder_reads_project_evidence_but_keeps_targets_blank():
    rows = build_rows(["alan_walker_alone_demo"])
    assert rows
    assert all(row["current_phrase"] for row in rows)
    assert all(not row[field] for row in rows for field in TARGET_FIELDS)
    assert all(row["existing_emotion_evidence"] for row in rows)


def test_local_copyrighted_csv_is_ignored_by_git_policy():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/evaluation/semantic_phrase_annotations.csv" in gitignore
