"""Prepare blank, local-only phrase interpretation annotation rows.

The script reads existing English alignment and experimental evidence artifacts.
It never writes into project workspaces and never copies generated interpretations
into target fields.  The CSV is intended for manual annotation and review only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "semantic_phrase_annotations.csv"

TARGET_FIELDS = (
    "literal_meaning",
    "implied_meaning",
    "emotional_direction",
    "lyric_evidence",
    "poetic_device",
    "interpretation_confidence",
    "uncertainty_notes",
)

CSV_FIELDS = (
    "project_id",
    "song_id",
    "phrase_id",
    "previous_phrase",
    "current_phrase",
    "next_phrase",
    "song_context_summary",
    "phrase_position",
    "repeated_section",
    *TARGET_FIELDS,
    "annotator_id",
    "annotation_status",
    "reviewer_id",
    "review_status",
    "comments",
    "reviewer_comments",
    "reviewed_at_utc",
    # Provenance and optional input evidence. These are not semantic labels.
    "split",
    "phrase_start_s",
    "phrase_end_s",
    "alignment_coverage",
    "source_lyrics_status",
    "existing_emotion_evidence",
    "salient_words",
    "candidate_tags",
    "source_context_sha256",
)

VOCALISATIONS = {
    "ah", "aha", "eh", "hey", "hm", "hmm", "la", "na", "oh", "ooh",
    "uh", "whoa", "woah", "yeah", "yo",
}

THEME_TERMS = {
    "heartbreak": {"apart", "break", "broken", "cry", "goodbye", "leave", "left", "lost", "miss"},
    "romance": {"baby", "darling", "heart", "kiss", "love", "lover", "together"},
    "loneliness": {"alone", "empty", "lonely", "nobody", "somewhere"},
    "hope": {"believe", "hope", "promise", "someday", "together", "will"},
    "friendship": {"count", "friend", "help", "side", "there"},
    "nostalgia": {"ago", "memory", "remember", "summer", "used", "year", "young"},
    "confidence": {"can", "know", "ready", "strong", "will", "won't"},
    "regret": {"again", "could", "never", "sorry", "wish", "would"},
}

IMAGERY_TERMS = {
    "dark", "dream", "feather", "fire", "flame", "light", "moon", "night",
    "ocean", "rain", "river", "shadow", "sky", "star", "stars", "sun", "wind",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.casefold()))


def text_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.casefold())


def discover_project_ids(projects_root: Path = PROJECTS_ROOT) -> list[str]:
    """Return projects that have aligned English lyrics and Stage 5D phrases."""

    discovered: list[str] = []
    if not projects_root.exists():
        return discovered
    for project_dir in sorted(path for path in projects_root.iterdir() if path.is_dir()):
        alignment_path = project_dir / "working" / "lyrics" / "word_alignment.json"
        guidance_path = (
            project_dir
            / "working"
            / "analysis"
            / "guidance"
            / "stage5d"
            / "layered_guidance_experimental.json"
        )
        if not alignment_path.exists() or not guidance_path.exists():
            continue
        alignment = load_json(alignment_path)
        if str(alignment.get("language", "")).casefold() not in {"en", "english"}:
            continue
        discovered.append(project_dir.name)
    return discovered


def assign_song_splits(project_ids: Sequence[str], seed: str = "stage5e3-v1") -> dict[str, str]:
    """Assign complete songs to deterministic train/validation/test splits."""

    unique_ids = sorted(set(project_ids))
    ranked = sorted(
        unique_ids,
        key=lambda project_id: hashlib.sha256(f"{seed}|{project_id}".encode()).hexdigest(),
    )
    count = len(ranked)
    if count < 3:
        return {project_id: "train" for project_id in ranked}

    validation_count = max(1, round(count * 0.2))
    test_count = max(1, round(count * 0.2))
    while validation_count + test_count >= count:
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            break

    train_end = count - validation_count - test_count
    validation_end = count - test_count
    result: dict[str, str] = {}
    for index, project_id in enumerate(ranked):
        if index < train_end:
            result[project_id] = "train"
        elif index < validation_end:
            result[project_id] = "validation"
        else:
            result[project_id] = "test"
    return result


def phrase_position(index: int, count: int) -> str:
    if count <= 1:
        return "whole_song"
    fraction = index / (count - 1)
    if index == 0:
        return "opening"
    if index == count - 1:
        return "closing"
    if fraction < 0.33:
        return "early"
    if fraction < 0.67:
        return "middle"
    return "late"


def repeat_metadata(lines: Sequence[Mapping[str, Any]]) -> list[str]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, line in enumerate(lines):
        normalized = normalize_text(str(line.get("text", "")))
        if normalized:
            groups[normalized].append(index)

    result = ["unique"] * len(lines)
    for normalized, indexes in groups.items():
        if len(indexes) < 2:
            continue
        group_id = hashlib.sha256(normalized.encode()).hexdigest()[:10]
        for occurrence, index in enumerate(indexes, start=1):
            result[index] = f"repeat_{group_id}:{occurrence}/{len(indexes)}"
    return result


def is_short_vocalisation(text: str) -> bool:
    tokens = text_tokens(text)
    return bool(tokens) and len(tokens) <= 3 and all(token in VOCALISATIONS for token in tokens)


def candidate_tags(
    text: str,
    repeated_section: str,
    emotion_phrase: Mapping[str, Any] | None,
) -> list[str]:
    """Create annotation-routing hints, never ground-truth semantic labels."""

    tokens = set(text_tokens(text))
    tags: set[str] = set()
    for theme, terms in THEME_TERMS.items():
        if tokens & terms:
            tags.add(f"theme_candidate:{theme}")
    if tokens & IMAGERY_TERMS:
        tags.add("phrase_type:poetic_imagery_candidate")
        tags.add("phrase_type:metaphor_candidate")
    if re.search(r"\b(?:like\s+(?:a|an|the)|as\s+\w+\s+as)\b", text.casefold()):
        tags.add("phrase_type:figurative_comparison_candidate")
    if "?" in text:
        tags.add("phrase_type:rhetorical_question_candidate")
    if re.search(r"\d", text):
        tags.add("phrase_type:numerical_lyric")
    if repeated_section != "unique":
        tags.add("phrase_type:repeated_section")
    if is_short_vocalisation(text):
        tags.add("phrase_type:short_vocalisation")
    elif len(tokens) <= 3:
        tags.add("phrase_type:short_or_context_dependent")
    else:
        tags.add("phrase_type:direct_or_contextual")

    if emotion_phrase:
        primary = str(emotion_phrase.get("primary_emotion", "")).strip()
        if primary:
            tags.add(f"emotion_routing:{primary}")
        if emotion_phrase.get("uncertainty_status") == "uncertain_or_ambiguous":
            tags.add("review_priority:emotion_ambiguous")
            tags.add("phrase_type:unclear_meaning_candidate")
    return sorted(tags)


def _mean_alignment(line: Mapping[str, Any]) -> float:
    words = list(line.get("words") or [])
    if not words:
        return 0.0
    aligned = [word for word in words if word.get("start_s") is not None and word.get("end_s") is not None]
    return round(len(aligned) / len(words), 4)


def _emotion_evidence(phrase: Mapping[str, Any] | None) -> str:
    if not phrase:
        return ""
    evidence = {
        "source": phrase.get("model_name"),
        "primary_emotion": phrase.get("primary_emotion"),
        "secondary_emotions": phrase.get("secondary_emotions") or [],
        "confidence": phrase.get("confidence"),
        "uncertainty_status": phrase.get("uncertainty_status"),
        "status": "advisory_not_ground_truth",
    }
    return json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))


def _salient_words(phrase: Mapping[str, Any] | None) -> str:
    if not phrase:
        return "[]"
    words: list[str] = []
    for item in phrase.get("salient_words") or []:
        word = item.get("word") if isinstance(item, Mapping) else str(item)
        if word:
            words.append(str(word))
    return json.dumps(words, ensure_ascii=False)


def build_rows(
    project_ids: Sequence[str],
    projects_root: Path = PROJECTS_ROOT,
    split_seed: str = "stage5e3-v1",
) -> list[dict[str, str]]:
    splits = assign_song_splits(project_ids, seed=split_seed)
    rows: list[dict[str, str]] = []

    for project_id in project_ids:
        project_dir = projects_root / project_id
        alignment = load_json(project_dir / "working" / "lyrics" / "word_alignment.json")
        lines = list(alignment.get("lines") or [])
        repeats = repeat_metadata(lines)

        emotion_path = (
            project_dir
            / "working"
            / "analysis"
            / "emotion"
            / "emotion_analysis_goemotions_experimental.json"
        )
        emotion = load_json(emotion_path) if emotion_path.exists() else {}
        emotion_by_id = {
            str(item.get("phrase_id")): item for item in emotion.get("phrases") or []
        }

        guidance_path = (
            project_dir
            / "working"
            / "analysis"
            / "guidance"
            / "stage5d"
            / "layered_guidance_experimental.json"
        )
        guidance = load_json(guidance_path)
        guidance_by_id = {
            str(item.get("phrase_id")): item for item in guidance.get("phrases") or []
        }

        for index, line in enumerate(lines):
            phrase_id = str(line.get("line_id") or f"line_{index + 1:03d}")
            current = str(line.get("text") or "").strip()
            previous = str(lines[index - 1].get("text") or "").strip() if index else ""
            following = (
                str(lines[index + 1].get("text") or "").strip()
                if index + 1 < len(lines)
                else ""
            )
            emotion_phrase = emotion_by_id.get(phrase_id)
            guidance_phrase = guidance_by_id.get(phrase_id, {})
            lyrics_status = str(
                guidance_phrase.get("lyric_status")
                or (emotion_phrase or {}).get("lyrics_source")
                or "aligned_unknown"
            )
            context_hash = hashlib.sha256(
                "\n".join((project_id, phrase_id, previous, current, following)).encode("utf-8")
            ).hexdigest()
            row = {field: "" for field in CSV_FIELDS}
            row.update(
                {
                    "project_id": project_id,
                    "song_id": project_id,
                    "phrase_id": phrase_id,
                    "previous_phrase": previous,
                    "current_phrase": current,
                    "next_phrase": following,
                    # A human must provide and verify this before training.
                    "song_context_summary": "",
                    "phrase_position": phrase_position(index, len(lines)),
                    "repeated_section": repeats[index],
                    "annotation_status": "unannotated",
                    "review_status": "not_reviewed",
                    "split": splits[project_id],
                    "phrase_start_s": str(line.get("start_s", "")),
                    "phrase_end_s": str(line.get("end_s", "")),
                    "alignment_coverage": str(_mean_alignment(line)),
                    "source_lyrics_status": lyrics_status,
                    "existing_emotion_evidence": _emotion_evidence(emotion_phrase),
                    "salient_words": _salient_words(emotion_phrase),
                    "candidate_tags": json.dumps(
                        candidate_tags(current, repeats[index], emotion_phrase),
                        ensure_ascii=False,
                    ),
                    "source_context_sha256": context_hash,
                }
            )
            rows.append(row)
    return rows


def write_csv(rows: Sequence[Mapping[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def row_to_training_record(row: Mapping[str, str]) -> dict[str, Any]:
    """Convert one CSV row into the typed JSON-schema representation."""

    record: dict[str, Any] = dict(row)
    for field in ("lyric_evidence", "uncertainty_notes", "salient_words", "candidate_tags"):
        value = str(record.get(field, "")).strip()
        record[field] = json.loads(value) if value else []
    emotion = str(record.get("existing_emotion_evidence", "")).strip()
    record["existing_emotion_evidence"] = json.loads(emotion) if emotion else None
    confidence = str(record.get("interpretation_confidence", "")).strip()
    record["interpretation_confidence"] = confidence or None
    for field in ("phrase_start_s", "phrase_end_s"):
        value = str(record.get(field, "")).strip()
        record[field] = float(value) if value else None
    record["alignment_coverage"] = float(record.get("alignment_coverage") or 0.0)
    return record


def target_fingerprint(row: Mapping[str, str]) -> str:
    return normalize_text(" ".join(str(row.get(field, "")) for field in TARGET_FIELDS[:3]))


def find_target_leakage(
    rows: Sequence[Mapping[str, str]],
    similarity_threshold: float = 0.92,
) -> list[dict[str, str]]:
    """Find reviewed target paraphrases that cross song-level splits."""

    candidates = [
        (row, target_fingerprint(row))
        for row in rows
        if row.get("review_status") == "approved" and target_fingerprint(row)
    ]
    leaks: list[dict[str, str]] = []
    for left_index, (left, left_text) in enumerate(candidates):
        for right, right_text in candidates[left_index + 1 :]:
            if left.get("split") == right.get("split"):
                continue
            similarity = SequenceMatcher(None, left_text, right_text).ratio()
            if similarity >= similarity_threshold:
                leaks.append(
                    {
                        "left": f"{left.get('project_id')}:{left.get('phrase_id')}",
                        "right": f"{right.get('project_id')}:{right.get('phrase_id')}",
                        "similarity": f"{similarity:.4f}",
                    }
                )
    return leaks


def validate_rows(rows: Sequence[Mapping[str, str]]) -> list[str]:
    errors: list[str] = []
    song_splits: dict[str, set[str]] = defaultdict(set)
    repeat_splits: dict[tuple[str, str], set[str]] = defaultdict(set)

    for row_number, row in enumerate(rows, start=2):
        missing = [field for field in CSV_FIELDS if field not in row]
        if missing:
            errors.append(f"row {row_number}: missing fields {missing}")
            continue
        song_splits[row["song_id"]].add(row["split"])
        if row["repeated_section"] != "unique":
            repeat_group = row["repeated_section"].split(":", 1)[0]
            repeat_splits[(row["song_id"], repeat_group)].add(row["split"])

        if row["annotation_status"] == "unannotated":
            populated = [field for field in TARGET_FIELDS if str(row[field]).strip()]
            if populated:
                errors.append(f"row {row_number}: unannotated target fields populated: {populated}")
        if row["review_status"] == "approved":
            required = (*TARGET_FIELDS[:4], "annotator_id", "reviewer_id")
            absent = [field for field in required if not str(row[field]).strip()]
            if absent:
                errors.append(f"row {row_number}: approved annotation missing {absent}")

    for song_id, splits in song_splits.items():
        if len(splits) > 1:
            errors.append(f"song leakage: {song_id} appears in {sorted(splits)}")
    for (song_id, group), splits in repeat_splits.items():
        if len(splits) > 1:
            errors.append(f"repeat leakage: {song_id}:{group} appears in {sorted(splits)}")
    for leak in find_target_leakage(rows):
        errors.append(
            f"near-duplicate target leakage: {leak['left']} / {leak['right']} ({leak['similarity']})"
        )
    return errors


def coverage_summary(rows: Iterable[Mapping[str, str]]) -> dict[str, Any]:
    rows = list(rows)
    tags: Counter[str] = Counter()
    for row in rows:
        tags.update(json.loads(row.get("candidate_tags") or "[]"))
    return {
        "row_count": len(rows),
        "project_count": len({row["project_id"] for row in rows}),
        "rows_by_split": dict(Counter(row["split"] for row in rows)),
        "candidate_tag_counts": dict(sorted(tags.items())),
        "labels_populated": sum(
            1 for row in rows if any(str(row.get(field, "")).strip() for field in TARGET_FIELDS)
        ),
        "policy": "Candidate tags are heuristic annotation-routing hints, not ground truth.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_ids", nargs="*", help="Optional explicit project IDs")
    parser.add_argument("--projects-root", type=Path, default=PROJECTS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split-seed", default="stage5e3-v1")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.validate_only:
        with args.output.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        project_ids = args.project_ids or discover_project_ids(args.projects_root)
        rows = build_rows(project_ids, args.projects_root, args.split_seed)
        write_csv(rows, args.output)

    errors = validate_rows(rows)
    if errors:
        raise ValueError("Annotation validation failed:\n- " + "\n- ".join(errors))

    print(json.dumps(coverage_summary(rows), indent=2, ensure_ascii=False))
    print(f"Validated: {args.output}")


if __name__ == "__main__":
    main()
