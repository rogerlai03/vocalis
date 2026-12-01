import csv
from collections import defaultdict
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


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def print_statistics(
    name: str,
    durations: list[float],
) -> None:
    values = np.asarray(durations, dtype=float)

    print(f"\n{name.upper()}")
    print(f"Files: {len(values)}")
    print(f"Minimum: {values.min():.2f}s")
    print(f"25th percentile: {np.percentile(values, 25):.2f}s")
    print(f"Median: {np.median(values):.2f}s")
    print(f"75th percentile: {np.percentile(values, 75):.2f}s")
    print(f"Maximum: {values.max():.2f}s")
    print(f"Mean: {values.mean():.2f}s")


def main() -> None:
    all_durations = []
    durations_by_technique = defaultdict(list)

    for split_name, manifest_path in MANIFEST_FILES.items():
        rows = load_rows(manifest_path)

        split_durations = [
            float(row["duration_seconds"])
            for row in rows
        ]

        print_statistics(
            split_name,
            split_durations,
        )

        all_durations.extend(split_durations)

        for row in rows:
            durations_by_technique[
                row["technique"]
            ].append(
                float(row["duration_seconds"])
            )

    print_statistics(
        "complete dataset",
        all_durations,
    )

    print("\nBY TECHNIQUE")

    for technique in sorted(durations_by_technique):
        values = np.asarray(
            durations_by_technique[technique],
            dtype=float,
        )

        print(
            f"{technique:<12} | "
            f"files: {len(values):>3} | "
            f"median: {np.median(values):>6.2f}s | "
            f"mean: {values.mean():>6.2f}s"
        )


if __name__ == "__main__":
    main()