"""Prepare metadata-rich, leakage-checked GTSinger recording manifests."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from app.technique_taxonomy import GTSINGER_FIELD_TO_LABEL, GTSINGER_LABELS, ordered_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_ROOT = PROJECT_ROOT / "data" / "training" / "gtsinger" / "metadata"
AUDIO_ROOT = PROJECT_ROOT / "data" / "training" / "gtsinger" / "audio"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "manifests" / "gtsinger"

BASE_SPLITS = {"EN-Tenor-1": "train", "EN-Alto-1": "validation", "EN-Alto-2": "test"}
ENGLISH_FOLDS = {
    "fold_1": {"EN-Alto-2": "train", "EN-Alto-1": "validation", "EN-Tenor-1": "test"},
    "fold_2": {"EN-Tenor-1": "train", "EN-Alto-2": "validation", "EN-Alto-1": "test"},
    "fold_3": {"EN-Alto-1": "train", "EN-Tenor-1": "validation", "EN-Alto-2": "test"},
}
SPLIT_PRIORITY = ("test", "validation", "train")

FIELDNAMES = (
    "segment_id", "singer_id", "language", "song_id", "recording_id",
    "example_type", "technique_labels", "known_technique_labels",
    "confirmed_negative_labels", "unknown_technique_labels",
    "original_emotion_label", "normalized_emotion_label", "emotion_label_status",
    "singing_method", "pace", "vocal_range", "word_text", "word_start_s",
    "word_end_s", "word_duration_s", "phoneme", "phoneme_start_s",
    "phoneme_end_s", "phoneme_duration_s", "phoneme_to_word", "note_pitch",
    "note_duration", "note_type", "audio_path", "audio_available",
    "source_metadata_path", "source_item_name", "source_speech_path",
)


def portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def cumulative_intervals(durations: Iterable[Any]) -> tuple[list[float], list[float], list[float]]:
    starts: list[float] = []
    ends: list[float] = []
    clean: list[float] = []
    position = 0.0
    for raw in durations:
        duration = max(0.0, float(raw))
        starts.append(round(position, 6))
        position += duration
        ends.append(round(position, 6))
        clean.append(round(duration, 6))
    return starts, ends, clean


def emotion_values(raw: Any) -> tuple[str, str, str]:
    original = "" if raw is None else str(raw)
    normalized = original.strip().lower()
    if normalized in {"happy", "sad", "neutral", "angry", "fear", "surprise"}:
        return original, normalized, "recognized"
    if normalized:
        return original, normalized, "suspicious_unknown"
    return original, "", "missing"


def item_identifiers(item: dict[str, Any]) -> tuple[str, str]:
    parts = str(item.get("item_name", "")).split("#")
    language = str(item.get("language") or (parts[0] if parts else "unknown"))
    song = parts[3] if len(parts) > 3 else Path(str(item.get("wav_fn", "unknown"))).stem
    # This composition identifier intentionally excludes singer identity so
    # cover-song overlap is detected and removed across splits.
    return f"{language}:{song}", str(item.get("wav_fn") or item.get("item_name"))


def example_type(item: dict[str, Any]) -> str:
    name = str(item.get("item_name", ""))
    if "#Control_Group#" in name:
        return "natural_control"
    if any(f"#{group}#" in name for group in (
        "Mixed_Voice_Group", "Falsetto_Group", "Breathy_Group",
        "Pharyngeal_Group", "Vibrato_Group", "Glissando_Group",
    )):
        return "technique_example"
    return "unknown_unmatched"


def control_negative(item: dict[str, Any]) -> list[str]:
    if example_type(item) != "natural_control":
        return []
    category = str(item.get("item_name", "")).split("#")
    category = category[2].lower() if len(category) > 2 else ""
    lookup = {
        "mixed voice": "mixed_voice", "falsetto": "falsetto",
        "breathy": "breathy", "pharyngeal": "pharyngeal",
        "vibrato": "vibrato", "glissando": "glissando",
    }
    return [lookup[category]] if category in lookup else []


def transform_item(item: dict[str, Any], metadata_file: Path) -> dict[str, str]:
    word_starts, word_ends, word_durations = cumulative_intervals(item.get("word_durs", []))
    ph_starts, ph_ends, ph_durations = cumulative_intervals(item.get("ph_durs", []))
    positives = ordered_labels(
        label for field, label in GTSINGER_FIELD_TO_LABEL.items()
        if field in item and any(float(value) > 0 for value in item.get(field, []))
    )
    known = ordered_labels(
        label for field, label in GTSINGER_FIELD_TO_LABEL.items() if field in item
    )
    confirmed_negative = control_negative(item)
    unknown = [label for label in GTSINGER_LABELS if label not in known]
    original_emotion, normalized_emotion, emotion_status = emotion_values(item.get("emotion"))
    song_id, recording_id = item_identifiers(item)
    relative_audio = str(item.get("wav_fn", "")).replace("\\", "/")
    audio_path = AUDIO_ROOT / relative_audio
    words = item.get("txt", [])
    if isinstance(words, str):
        words = words.split()
    row = {
        "segment_id": recording_id,
        "singer_id": str(item.get("singer", "unknown")),
        "language": str(item.get("language", metadata_file.parent.name)),
        "song_id": song_id,
        "recording_id": recording_id,
        "example_type": example_type(item),
        "technique_labels": json_cell(positives),
        "known_technique_labels": json_cell(known),
        "confirmed_negative_labels": json_cell(confirmed_negative),
        "unknown_technique_labels": json_cell(unknown),
        "original_emotion_label": original_emotion,
        "normalized_emotion_label": normalized_emotion,
        "emotion_label_status": emotion_status,
        "singing_method": str(item.get("singing_method", "")),
        "pace": str(item.get("pace", "")),
        "vocal_range": str(item.get("range", "")),
        "word_text": json_cell(words),
        "word_start_s": json_cell(word_starts),
        "word_end_s": json_cell(word_ends),
        "word_duration_s": json_cell(word_durations),
        "phoneme": json_cell(item.get("ph", [])),
        "phoneme_start_s": json_cell(ph_starts),
        "phoneme_end_s": json_cell(ph_ends),
        "phoneme_duration_s": json_cell(ph_durations),
        "phoneme_to_word": json_cell(item.get("ph2words", [])),
        "note_pitch": json_cell(item.get("ep_pitches", [])),
        "note_duration": json_cell(item.get("ep_notedurs", [])),
        "note_type": json_cell(item.get("ep_types", [])),
        "audio_path": portable(audio_path),
        "audio_available": str(audio_path.exists()).lower(),
        "source_metadata_path": portable(metadata_file),
        "source_item_name": str(item.get("item_name", "")),
        "source_speech_path": str(item.get("speech_fn", "")),
    }
    return row


def load_rows(languages: set[str] | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for metadata_file in sorted(METADATA_ROOT.glob("*/metadata.json")):
        if languages and metadata_file.parent.name not in languages:
            continue
        data = json.loads(metadata_file.read_text(encoding="utf-8"))
        rows.extend(transform_item(item, metadata_file) for item in data)
    if not rows:
        raise FileNotFoundError(f"No GTSinger metadata found under {METADATA_ROOT}")
    return rows


def assign_without_song_leakage(
    rows: list[dict[str, str]], assignments: dict[str, str]
) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, str]]]:
    selected = [row for row in rows if row["singer_id"] in assignments]
    by_split = {split: [] for split in ("train", "validation", "test")}
    excluded: list[dict[str, str]] = []
    claimed_songs: set[str] = set()
    for split in SPLIT_PRIORITY:
        candidates = [row for row in selected if assignments[row["singer_id"]] == split]
        for row in candidates:
            if row["song_id"] in claimed_songs:
                excluded.append({
                    "recording_id": row["recording_id"], "song_id": row["song_id"],
                    "singer_id": row["singer_id"], "excluded_from": split,
                    "reason": "song_present_in_higher_priority_split",
                })
            else:
                by_split[split].append(row)
        claimed_songs.update(row["song_id"] for row in by_split[split])
    return by_split, excluded


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def overlap_report(splits: dict[str, list[dict[str, str]]], include_hashes: bool) -> dict[str, Any]:
    fields = {"singer": "singer_id", "song": "song_id", "recording": "recording_id", "segment": "segment_id"}
    result: dict[str, Any] = {}
    names = ("train", "validation", "test")
    for label, field in fields.items():
        pairs: dict[str, list[str]] = {}
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = sorted({row[field] for row in splits[left]} & {row[field] for row in splits[right]})
                pairs[f"{left}_vs_{right}"] = overlap
        result[f"{label}_overlap"] = {"count": sum(len(v) for v in pairs.values()), "pairs": pairs}
    duplicate_hashes: dict[str, list[dict[str, str]]] = {}
    if include_hashes:
        hashes: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
        for split, rows in splits.items():
            for row in rows:
                path = PROJECT_ROOT / row["audio_path"]
                if path.exists():
                    hashes[file_hash(path)].append({"split": split, "recording_id": row["recording_id"]})
        duplicate_hashes = {
            digest: values for digest, values in hashes.items()
            if len({value["split"] for value in values}) > 1
        }
    result["duplicate_file_hashes"] = {"count": len(duplicate_hashes), "items": duplicate_hashes}
    result["passed"] = all(result[f"{label}_overlap"]["count"] == 0 for label in fields) and not duplicate_hashes
    return result


def nested_counts(rows: list[dict[str, str]], first: str, second: str) -> dict[str, dict[str, int]]:
    result: defaultdict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for technique in json.loads(row["technique_labels"]):
            result[technique][row[second]] += 1
    return {key: dict(sorted(value.items())) for key, value in sorted(result.items())}


def statistics(rows: list[dict[str, str]]) -> dict[str, Any]:
    def count(field: str) -> dict[str, int]:
        return dict(sorted(Counter(row[field] or "missing" for row in rows).items()))
    techniques = Counter(label for row in rows for label in json.loads(row["technique_labels"]))
    phonemes = Counter(phone for row in rows for phone in json.loads(row["phoneme"]))
    return {
        "recordings": len(rows), "by_technique": dict(sorted(techniques.items())),
        "by_language": count("language"), "by_singer": count("singer_id"),
        "by_emotion": count("normalized_emotion_label"), "by_pace": count("pace"),
        "by_range": count("vocal_range"), "by_example_type": count("example_type"),
        "by_phoneme": dict(sorted(phonemes.items())),
        "technique_by_language": nested_counts(rows, "technique_labels", "language"),
        "technique_by_singer": nested_counts(rows, "technique_labels", "singer_id"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="*", default=None)
    parser.add_argument("--skip-hashes", action="store_true", help="Skip expensive audio SHA-256 leakage checking.")
    args = parser.parse_args()
    languages = set(args.languages) if args.languages else None
    rows = load_rows(languages)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_ROOT / "metadata_inventory.csv", rows)

    english = [row for row in rows if row["language"] == "English"]
    base, base_excluded = assign_without_song_leakage(english, BASE_SPLITS)
    for split, split_rows in base.items():
        write_csv(OUTPUT_ROOT / f"{split}.csv", split_rows)
    write_csv(OUTPUT_ROOT / "english_test.csv", base["test"])

    fold_info: dict[str, Any] = {}
    fold_leakage: dict[str, Any] = {}
    for fold_name, assignments in ENGLISH_FOLDS.items():
        fold_splits, excluded = assign_without_song_leakage(english, assignments)
        for split, split_rows in fold_splits.items():
            write_csv(OUTPUT_ROOT / "folds" / f"{fold_name}_{split}.csv", split_rows)
        fold_info[fold_name] = {"assignments": assignments, "counts": {k: len(v) for k, v in fold_splits.items()}, "excluded_for_song_leakage": excluded}
        fold_leakage[fold_name] = overlap_report(fold_splits, include_hashes=False)

    leakage = overlap_report(base, include_hashes=not args.skip_hashes)
    leakage["folds"] = fold_leakage
    (OUTPUT_ROOT / "leakage_report.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")
    suspicious = [row for row in rows if row["emotion_label_status"] == "suspicious_unknown"]
    summary = {
        "statistics": statistics(rows),
        "english_recordings": len(english),
        "english_statistics": statistics(english),
        "base_split_counts": {key: len(value) for key, value in base.items()},
        "base_excluded_for_song_leakage": base_excluded,
        "suspicious_emotion_count": len(suspicious),
        "suspicious_emotion_labels": dict(Counter(row["original_emotion_label"] for row in suspicious)),
        "metadata_fields": list(FIELDNAMES),
        "control_policy": "Missing technique fields remain unknown/masked. Confirmed negatives are recorded only for matched natural/control examples.",
        "future_balanced_sampling": ["select technique", "select language", "select singer", "select segment"],
        "folds": fold_info,
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    singer_splits = {"base": BASE_SPLITS, "folds": ENGLISH_FOLDS, "song_overlap_policy": "test wins, then validation; conflicting lower-priority recordings are excluded", "fold_details": fold_info}
    (OUTPUT_ROOT / "singer_splits.json").write_text(json.dumps(singer_splits, indent=2), encoding="utf-8")
    print(f"Metadata rows: {len(rows)}; English: {len(english)}")
    print(f"Suspicious emotions retained: {len(suspicious)}")
    print(f"Base splits: {summary['base_split_counts']}; leakage passed: {leakage['passed']}")
    print(f"Created: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
