"""Inspect CCMUSIC chest/falsetto Arrow data and create an isolated manifest.

The extracted WAV files are local working copies of the audio embedded in the
official Arrow release. They must not be redistributed. The official split is
retained only as provenance because singer identities are not documented.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import statistics
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "training" / "ccmusic_chest_falsetto"
SOURCE_ROOT = DATASET_ROOT / "source" / "default"
AUDIO_ROOT = DATASET_ROOT / "audio"
MANIFEST_ROOT = PROJECT_ROOT / "data" / "manifests" / "ccmusic_register"
MANIFEST_PATH = MANIFEST_ROOT / "metadata_inventory.csv"
REPORT_PATH = MANIFEST_ROOT / "inspection_report.json"

SPLITS = ("train", "validation", "test")
LABEL_NAMES = ("m_chest", "f_chest", "m_falsetto", "f_falsetto")
GENDER_NAMES = ("female", "male")
METHOD_NAMES = ("falsetto", "chest")

FIELDNAMES = (
    "audio_path",
    "register_label",
    "original_label",
    "gender",
    "source_id",
    "duration_s",
    "sample_rate_hz",
    "channels",
    "speaker_id",
    "source_split",
    "source_arrow_path",
    "source_row_index",
    "source_audio_path",
    "audio_sha256",
    "pcm_sha256",
    "file_size_bytes",
)


def portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def percentile(sorted_values: list[float], proportion: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * proportion
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def duration_summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {key: 0.0 for key in ("count", "total_s", "min_s", "q1_s", "median_s", "q3_s", "max_s", "mean_s")}
    return {
        "count": len(ordered),
        "total_s": round(sum(ordered), 6),
        "min_s": round(ordered[0], 6),
        "q1_s": round(percentile(ordered, 0.25), 6),
        "median_s": round(statistics.median(ordered), 6),
        "q3_s": round(percentile(ordered, 0.75), 6),
        "max_s": round(ordered[-1], 6),
        "mean_s": round(statistics.fmean(ordered), 6),
    }


def arrow_rows(path: Path):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_stream(source)
        row_index = 0
        for batch in reader:
            for row in batch.to_pylist():
                yield row_index, row
                row_index += 1


def pcm_digest(audio: np.ndarray, sample_rate: int) -> str:
    contiguous = np.ascontiguousarray(audio, dtype=np.float32)
    digest = sha256()
    digest.update(str(sample_rate).encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def inspect_record(
    row: dict[str, Any],
    split: str,
    arrow_path: Path,
    row_index: int,
) -> dict[str, str]:
    audio_value = row.get("audio") or {}
    audio_bytes = audio_value.get("bytes")
    source_audio_path = str(audio_value.get("path") or "")
    if not isinstance(audio_bytes, bytes) or not audio_bytes:
        raise ValueError("embedded audio bytes are missing")

    original_label = LABEL_NAMES[int(row["label"])]
    gender = GENDER_NAMES[int(row["gender"])]
    register_label = METHOD_NAMES[int(row["singing_method"])]
    if not original_label.endswith(register_label):
        raise ValueError(
            f"label mismatch: {original_label} versus {register_label}"
        )
    expected_gender = "male" if original_label.startswith("m_") else "female"
    if gender != expected_gender:
        raise ValueError(f"gender mismatch: {original_label} versus {gender}")

    with sf.SoundFile(BytesIO(audio_bytes)) as handle:
        sample_rate = int(handle.samplerate)
        channels = int(handle.channels)
        frames = int(handle.frames)
        if frames <= 0 or sample_rate <= 0:
            raise ValueError("audio contains no valid frames")
        decoded = handle.read(dtype="float32", always_2d=True)
    if not np.isfinite(decoded).all():
        raise ValueError("audio contains NaN or infinite samples")

    source_id = Path(source_audio_path).stem or f"{split}_{row_index:04d}"
    destination = AUDIO_ROOT / split / f"{source_id}.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(audio_bytes)

    return {
        "audio_path": portable(destination),
        "register_label": register_label,
        "original_label": original_label,
        "gender": gender,
        "source_id": source_id,
        "duration_s": f"{frames / sample_rate:.6f}",
        "sample_rate_hz": str(sample_rate),
        "channels": str(channels),
        # The official release does not expose a documented singer identity.
        "speaker_id": "",
        "source_split": split,
        "source_arrow_path": portable(arrow_path),
        "source_row_index": str(row_index),
        "source_audio_path": source_audio_path,
        "audio_sha256": sha256(audio_bytes).hexdigest(),
        "pcm_sha256": pcm_digest(decoded, sample_rate),
        "file_size_bytes": str(len(audio_bytes)),
    }


def duplicate_groups(rows: list[dict[str, str]], field: str) -> list[dict[str, Any]]:
    groups: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return [
        {
            field: digest,
            "count": len(items),
            "source_ids": [item["source_id"] for item in items],
            "splits": sorted({item["source_split"] for item in items}),
            "labels": sorted({item["register_label"] for item in items}),
        }
        for digest, items in groups.items()
        if len(items) > 1
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=SOURCE_ROOT,
        help="Downloaded official default-subset directory.",
    )
    arguments = parser.parse_args()

    source_root = arguments.source_root.resolve()
    rows: list[dict[str, str]] = []
    corrupt: list[dict[str, Any]] = []
    source_files: list[Path] = []
    for split in SPLITS:
        matches = sorted((source_root / split).glob("*.arrow"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one Arrow file for {split}, found {len(matches)}"
            )
        arrow_path = matches[0]
        source_files.append(arrow_path)
        for row_index, row in arrow_rows(arrow_path):
            try:
                rows.append(inspect_record(row, split, arrow_path, row_index))
            except Exception as error:
                corrupt.append(
                    {
                        "split": split,
                        "row_index": row_index,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    class_counts = Counter(row["register_label"] for row in rows)
    original_counts = Counter(row["original_label"] for row in rows)
    gender_counts = Counter(row["gender"] for row in rows)
    split_counts = Counter(row["source_split"] for row in rows)
    durations = [float(row["duration_s"]) for row in rows]
    by_class = {
        label: duration_summary(
            [float(row["duration_s"]) for row in rows if row["register_label"] == label]
        )
        for label in sorted(class_counts)
    }
    raw_duplicates = duplicate_groups(rows, "audio_sha256")
    decoded_duplicates = duplicate_groups(rows, "pcm_sha256")
    source_size = sum(path.stat().st_size for path in source_root.parent.rglob("*") if path.is_file())
    extracted_size = sum(path.stat().st_size for path in AUDIO_ROOT.rglob("*.wav"))
    report = {
        "schema_version": 1,
        "official_source": "https://huggingface.co/datasets/ccmusic-database/chest_falsetto",
        "license": "CC BY-NC-ND 4.0",
        "redistribution_policy": "Do not redistribute source audio, extracted WAV files, or processed copies.",
        "use_policy": "Supplementary chest-versus-falsetto training evidence only; never the final commercial-song test set.",
        "source_subset": "default",
        "source_splits_are_singer_independent": False,
        "identity_metadata": {
            "gender_available": True,
            "speaker_id_available": False,
            "singer_count": None,
            "limitation": "The official card identifies performers only as China Conservatory vocal-music students; individual singer identities are not provided.",
        },
        "downloaded_source_size_bytes": source_size,
        "downloaded_source_size_mib": round(source_size / 1024**2, 3),
        "extracted_audio_size_bytes": extracted_size,
        "extracted_audio_size_mib": round(extracted_size / 1024**2, 3),
        "source_arrow_files": [portable(path) for path in source_files],
        "total_source_records": len(rows) + len(corrupt),
        "usable_samples": len(rows),
        "corrupt_samples": len(corrupt),
        "corrupt_records": corrupt,
        "class_counts": dict(sorted(class_counts.items())),
        "original_class_counts": dict(sorted(original_counts.items())),
        "gender_counts": dict(sorted(gender_counts.items())),
        "source_split_counts": dict(sorted(split_counts.items())),
        "sample_rates_hz": dict(sorted(Counter(row["sample_rate_hz"] for row in rows).items())),
        "channel_counts": dict(sorted(Counter(row["channels"] for row in rows).items())),
        "duration_distribution": duration_summary(durations),
        "duration_distribution_by_class": by_class,
        "duplicate_raw_audio_group_count": len(raw_duplicates),
        "duplicate_raw_audio_groups": raw_duplicates,
        "duplicate_decoded_pcm_group_count": len(decoded_duplicates),
        "duplicate_decoded_pcm_groups": decoded_duplicates,
        "manifest_path": portable(MANIFEST_PATH),
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Source records: {report['total_source_records']}")
    print(f"Usable samples: {report['usable_samples']}")
    print(f"Corrupt samples: {report['corrupt_samples']}")
    print(f"Class counts: {report['class_counts']}")
    print(f"Raw duplicate groups: {len(raw_duplicates)}")
    print(f"PCM duplicate groups: {len(decoded_duplicates)}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
