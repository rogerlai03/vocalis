import csv
from collections import Counter
from pathlib import Path

import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "training"
    / "vocalset"
    / "extracted"
    / "FULL"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "vocalset_manifest.csv"
)

TARGET_TECHNIQUES = {
    "straight",
    "vibrato",
    "belt",
    "breathy",
    "vocal_fry",
}

NORMALIZED_LABELS = {
    "vibrado": "vibrato",
}


def main() -> None:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"VocalSet folder not found: {DATASET_ROOT}"
        )

    rows = []
    skipped_files = 0

    for audio_path in DATASET_ROOT.rglob("*.wav"):
        relative_path = audio_path.relative_to(DATASET_ROOT)
        path_parts = relative_path.parts

        if len(path_parts) < 4:
            skipped_files += 1
            continue

        singer = path_parts[0]
        exercise = path_parts[1]
        original_technique = path_parts[2]

        technique = NORMALIZED_LABELS.get(
            original_technique,
            original_technique,
        )

        if technique not in TARGET_TECHNIQUES:
            continue

        try:
            audio_info = sf.info(str(audio_path))
        except RuntimeError:
            print(f"Could not read: {audio_path}")
            skipped_files += 1
            continue

        rows.append(
            {
                "file_path": str(
                    audio_path.relative_to(PROJECT_ROOT)
                ),
                "filename": audio_path.name,
                "singer_id": singer,
                "exercise": exercise,
                "technique": technique,
                "original_technique": original_technique,
                "duration_seconds": round(
                    audio_info.duration,
                    4,
                ),
                "sample_rate": audio_info.samplerate,
                "channels": audio_info.channels,
            }
        )

    rows.sort(
        key=lambda row: (
            row["technique"],
            row["singer_id"],
            row["filename"],
        )
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file_path",
                "filename",
                "singer_id",
                "exercise",
                "technique",
                "original_technique",
                "duration_seconds",
                "sample_rate",
                "channels",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    class_counts = Counter(
        row["technique"]
        for row in rows
    )

    singer_count = len(
        {
            row["singer_id"]
            for row in rows
        }
    )

    total_duration = sum(
        row["duration_seconds"]
        for row in rows
    )

    print(f"Files included: {len(rows)}")
    print(f"Singers included: {singer_count}")
    print(
        f"Total duration: "
        f"{total_duration / 3600:.2f} hours"
    )

    print("\nClass counts:")

    for technique, count in sorted(
        class_counts.items()
    ):
        print(f"{technique:<12}: {count}")

    print(f"\nSkipped files: {skipped_files}")
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()