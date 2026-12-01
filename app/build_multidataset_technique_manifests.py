"""Build unified, partially labelled manifests for VocalSet and GTSinger."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from app.technique_taxonomy import (
    GTSINGER_FIELD_TO_LABEL,
    GTSINGER_LABELS,
    TECHNIQUE_LABELS,
    VOCALSET_LABELS,
    normalize_label,
    ordered_labels,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GTSINGER_METADATA = (
    PROJECT_ROOT
    / "data"
    / "training"
    / "gtsinger"
    / "metadata"
    / "English"
    / "metadata.json"
)

DEFAULT_GTSINGER_AUDIO_ROOT = (
    PROJECT_ROOT
    / "data"
    / "training"
    / "gtsinger"
    / "audio"
)

VOCALSET_MANIFESTS = {
    split: (
        PROJECT_ROOT
        / "data"
        / "manifests"
        / "segments"
        / f"vocalset_{split}_segments.csv"
    )
    for split in ("train", "validation", "test")
}

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "manifests" / "multidataset"
)

# With only three English GTSinger singers, each split receives a completely
# unseen singer.  The limitation should be reported alongside final metrics.
DEFAULT_GTSINGER_SPLITS = {
    "EN-Tenor-1": "train",
    "EN-Alto-1": "validation",
    "EN-Alto-2": "test",
}

FIELDNAMES = (
    "segment_id",
    "dataset",
    "split",
    "file_path",
    "singer_id",
    "language",
    "start_time_s",
    "end_time_s",
    "source_duration_s",
    "positive_labels",
    "known_labels",
    "annotation_level",
    "audio_available",
)


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def evenly_spaced_starts(
    duration: float,
    window_duration: float,
    hop_duration: float,
) -> list[float]:
    """Return starts that cover the full item without tiny final windows."""

    if duration <= window_duration:
        return [0.0]

    maximum_start = duration - window_duration
    starts: list[float] = []
    current = 0.0
    while current < maximum_start:
        starts.append(current)
        current += hop_duration

    if not starts or abs(starts[-1] - maximum_start) > 1e-6:
        starts.append(maximum_start)

    return starts


def create_vocalset_rows() -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    known = "|".join(VOCALSET_LABELS)

    for split, manifest_path in VOCALSET_MANIFESTS.items():
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"VocalSet segment manifest not found: {manifest_path}"
            )

        with manifest_path.open("r", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                audio_path = PROJECT_ROOT / row["file_path"]
                label = normalize_label(row["technique"])
                output.append(
                    {
                        "segment_id": f"vocalset_{row['segment_id']}",
                        "dataset": "vocalset",
                        "split": split,
                        "file_path": portable_path(audio_path),
                        "singer_id": f"vocalset:{row['singer_id']}",
                        "language": "non_lexical",
                        "start_time_s": row["start_time_s"],
                        "end_time_s": row["end_time_s"],
                        "source_duration_s": row["source_duration_s"],
                        "positive_labels": label,
                        "known_labels": known,
                        "annotation_level": "clip",
                        "audio_available": str(audio_path.exists()).lower(),
                    }
                )

    return output


def phoneme_intervals(item: dict[str, Any]) -> list[tuple[float, float, int]]:
    phones = item.get("ph", [])
    durations = item.get("ph_durs", [])
    if len(phones) != len(durations):
        raise ValueError(
            f"Mismatched ph/ph_durs in GTSinger item {item.get('item_name')}"
        )

    intervals: list[tuple[float, float, int]] = []
    position = 0.0
    for index, raw_duration in enumerate(durations):
        duration = max(0.0, float(raw_duration))
        intervals.append((position, position + duration, index))
        position += duration
    return intervals


def labels_for_gtsinger_window(
    item: dict[str, Any],
    start_time: float,
    end_time: float,
    positive_ratio: float,
) -> list[str]:
    """Aggregate phoneme labels into a multi-label fixed-length window."""

    phones = item.get("ph", [])
    technique_durations = defaultdict(float)
    voiced_duration = 0.0

    for phone_start, phone_end, index in phoneme_intervals(item):
        overlap = max(
            0.0,
            min(phone_end, end_time) - max(phone_start, start_time),
        )
        if overlap <= 0:
            continue

        phone = str(phones[index]).upper()
        if phone in {"<SP>", "<AP>"}:
            continue

        voiced_duration += overlap
        for field, label in GTSINGER_FIELD_TO_LABEL.items():
            values = item.get(field, [])
            if len(values) != len(phones):
                raise ValueError(
                    f"Mismatched {field}/ph in {item.get('item_name')}"
                )
            if int(values[index]) != 0:
                technique_durations[label] += overlap

    if voiced_duration <= 0:
        return []

    positives = [
        label
        for label, duration in technique_durations.items()
        if duration / voiced_duration >= positive_ratio
    ]
    return ordered_labels(positives)


def create_gtsinger_rows(
    metadata_path: Path,
    audio_root: Path,
    window_duration: float,
    hop_duration: float,
    positive_ratio: float,
) -> list[dict[str, str]]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, list):
        raise ValueError("GTSinger metadata must contain a JSON list.")

    rows: list[dict[str, str]] = []
    known = "|".join(GTSINGER_LABELS)

    for item_index, item in enumerate(metadata, start=1):
        if item.get("language") != "English":
            continue

        singer = str(item["singer"])
        split = DEFAULT_GTSINGER_SPLITS.get(singer)
        if split is None:
            raise ValueError(f"No split configured for GTSinger singer: {singer}")

        duration = sum(float(value) for value in item["ph_durs"])
        audio_path = audio_root / Path(str(item["wav_fn"]))

        for window_index, start_time in enumerate(
            evenly_spaced_starts(duration, window_duration, hop_duration),
            start=1,
        ):
            end_time = min(start_time + window_duration, duration)
            positives = labels_for_gtsinger_window(
                item,
                start_time,
                end_time,
                positive_ratio,
            )
            rows.append(
                {
                    "segment_id": (
                        f"gtsinger_{item_index:05d}_{window_index:03d}"
                    ),
                    "dataset": "gtsinger",
                    "split": split,
                    "file_path": portable_path(audio_path),
                    "singer_id": f"gtsinger:{singer}",
                    "language": "en",
                    "start_time_s": f"{start_time:.4f}",
                    "end_time_s": f"{end_time:.4f}",
                    "source_duration_s": f"{duration:.4f}",
                    "positive_labels": "|".join(positives),
                    "known_labels": known,
                    "annotation_level": "phoneme",
                    "audio_available": str(audio_path.exists()).lower(),
                }
            )

    return rows


def write_manifests(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        output_path = output_directory / f"techniques_{split}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(split_rows)


def build_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "taxonomy": list(TECHNIQUE_LABELS),
        "total_segments": len(rows),
        "missing_audio_segments": sum(
            row["audio_available"] != "true" for row in rows
        ),
        "splits": {},
    }
    for split in ("train", "validation", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        dataset_counts = Counter(row["dataset"] for row in split_rows)
        label_counts: Counter[str] = Counter()
        for row in split_rows:
            label_counts.update(
                label for label in row["positive_labels"].split("|") if label
            )
        summary["splits"][split] = {
            "segments": len(split_rows),
            "datasets": dict(sorted(dataset_counts.items())),
            "positive_label_counts": {
                label: label_counts[label] for label in TECHNIQUE_LABELS
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build VocalSet + English GTSinger technique manifests."
    )
    parser.add_argument(
        "--gtsinger-metadata",
        type=Path,
        default=DEFAULT_GTSINGER_METADATA,
    )
    parser.add_argument(
        "--gtsinger-audio-root",
        type=Path,
        default=DEFAULT_GTSINGER_AUDIO_ROOT,
    )
    parser.add_argument("--window-duration", type=float, default=3.0)
    parser.add_argument("--hop-duration", type=float, default=1.5)
    parser.add_argument("--positive-ratio", type=float, default=0.15)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument(
        "--allow-missing-audio",
        action="store_true",
        help="Prepare manifests before the GTSinger WAV files are downloaded.",
    )
    arguments = parser.parse_args()

    metadata_path = arguments.gtsinger_metadata.resolve()
    if not metadata_path.exists():
        raise FileNotFoundError(f"GTSinger metadata not found: {metadata_path}")

    rows = create_vocalset_rows()
    rows.extend(
        create_gtsinger_rows(
            metadata_path,
            arguments.gtsinger_audio_root.resolve(),
            arguments.window_duration,
            arguments.hop_duration,
            arguments.positive_ratio,
        )
    )
    summary = build_summary(rows)

    if summary["missing_audio_segments"] and not arguments.allow_missing_audio:
        raise FileNotFoundError(
            f"{summary['missing_audio_segments']} manifest segments reference "
            "missing audio. Download the English GTSinger WAV files or use "
            "--allow-missing-audio to inspect the planned manifests only."
        )

    output_directory = arguments.output_directory.resolve()
    write_manifests(rows, output_directory)
    summary_path = output_directory / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Combined segments: {summary['total_segments']}")
    print(f"Missing-audio segments: {summary['missing_audio_segments']}")
    for split, split_summary in summary["splits"].items():
        print(
            f"{split:<10}: {split_summary['segments']:>6} segments | "
            f"{split_summary['datasets']}"
        )
    print(f"Created: {output_directory}")


if __name__ == "__main__":
    main()

