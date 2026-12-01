import csv
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_FILES = {
    "train": (
        PROJECT_ROOT
        / "data"
        / "manifests"
        / "vocalset_train.csv"
    ),
    "validation": (
        PROJECT_ROOT
        / "data"
        / "manifests"
        / "vocalset_validation.csv"
    ),
    "test": (
        PROJECT_ROOT
        / "data"
        / "manifests"
        / "vocalset_test.csv"
    ),
}

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "segments"
)

SEGMENT_DURATION = 3.0


def load_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def choose_segment_count(duration: float) -> int:
    """
    Avoid generating nearly identical overlapping segments
    from short recordings.
    """

    if duration < 4.5:
        return 1

    if duration < 6.0:
        return 2

    return 3


def calculate_segment_starts(
    duration: float,
) -> list[float]:
    available_span = max(
        0.0,
        duration - SEGMENT_DURATION,
    )

    segment_count = choose_segment_count(duration)

    if segment_count == 1:
        return [available_span / 2]

    return [
        float(start)
        for start in np.linspace(
            0.0,
            available_span,
            num=segment_count,
        )
    ]


def create_segments(
    rows: list[dict],
    split_name: str,
) -> list[dict]:
    segments = []
    segment_number = 1

    for row in rows:
        duration = float(
            row["duration_seconds"]
        )

        starts = calculate_segment_starts(
            duration
        )

        for start_time in starts:
            end_time = min(
                start_time + SEGMENT_DURATION,
                duration,
            )

            segments.append(
                {
                    "segment_id": (
                        f"{split_name}_"
                        f"{segment_number:05d}"
                    ),
                    "file_path": row["file_path"],
                    "filename": row["filename"],
                    "singer_id": row["singer_id"],
                    "exercise": row["exercise"],
                    "technique": row["technique"],
                    "start_time_s": round(
                        start_time,
                        4,
                    ),
                    "end_time_s": round(
                        end_time,
                        4,
                    ),
                    "segment_duration_s": round(
                        end_time - start_time,
                        4,
                    ),
                    "source_duration_s": duration,
                }
            )

            segment_number += 1

    return segments


def save_segments(
    segments: list[dict],
    output_path: Path,
) -> None:
    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=segments[0].keys(),
        )

        writer.writeheader()
        writer.writerows(segments)


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split_name, manifest_path in (
        MANIFEST_FILES.items()
    ):
        source_rows = load_manifest(
            manifest_path
        )

        segments = create_segments(
            source_rows,
            split_name,
        )

        output_path = (
            OUTPUT_DIRECTORY
            / f"vocalset_{split_name}_segments.csv"
        )

        save_segments(
            segments,
            output_path,
        )

        class_counts = Counter(
            segment["technique"]
            for segment in segments
        )

        singer_count = len(
            {
                segment["singer_id"]
                for segment in segments
            }
        )

        print(f"\n{split_name.upper()}")
        print(
            f"Source recordings: "
            f"{len(source_rows)}"
        )
        print(
            f"Segments created: "
            f"{len(segments)}"
        )
        print(
            f"Singers: "
            f"{singer_count}"
        )

        print("Class counts:")

        for technique, count in sorted(
            class_counts.items()
        ):
            print(
                f"  {technique:<12}: {count}"
            )

        print(f"Created: {output_path}")


if __name__ == "__main__":
    main()