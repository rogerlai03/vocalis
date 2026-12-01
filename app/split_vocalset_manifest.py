import csv
import json
import random
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "vocalset_manifest.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "manifests"
)

RANDOM_SEED = 42


def load_manifest() -> list[dict]:
    with INPUT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def split_singer_group(
    singers: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """
    Divide singers approximately into:
    70% training, 15% validation, 15% testing.
    """

    shuffled = singers.copy()
    random.shuffle(shuffled)

    total = len(shuffled)

    train_count = round(total * 0.70)
    validation_count = round(total * 0.15)

    train_singers = shuffled[:train_count]

    validation_singers = shuffled[
        train_count:
        train_count + validation_count
    ]

    test_singers = shuffled[
        train_count + validation_count:
    ]

    return (
        train_singers,
        validation_singers,
        test_singers,
    )


def write_manifest(
    rows: list[dict],
    filename: str,
) -> Path:
    output_path = OUTPUT_DIRECTORY / filename

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)

    return output_path


def summarize_split(
    rows: list[dict],
) -> dict:
    singers = sorted(
        {
            row["singer_id"]
            for row in rows
        }
    )

    class_counts = Counter(
        row["technique"]
        for row in rows
    )

    total_duration = sum(
        float(row["duration_seconds"])
        for row in rows
    )

    return {
        "file_count": len(rows),
        "singer_count": len(singers),
        "singers": singers,
        "duration_hours": round(
            total_duration / 3600,
            3,
        ),
        "class_counts": dict(
            sorted(class_counts.items())
        ),
    }


def main() -> None:
    random.seed(RANDOM_SEED)

    rows = load_manifest()

    female_singers = sorted(
        {
            row["singer_id"]
            for row in rows
            if row["singer_id"].startswith("female")
        }
    )

    male_singers = sorted(
        {
            row["singer_id"]
            for row in rows
            if row["singer_id"].startswith("male")
        }
    )

    (
        female_train,
        female_validation,
        female_test,
    ) = split_singer_group(female_singers)

    (
        male_train,
        male_validation,
        male_test,
    ) = split_singer_group(male_singers)

    split_singers = {
        "train": set(
            female_train + male_train
        ),
        "validation": set(
            female_validation + male_validation
        ),
        "test": set(
            female_test + male_test
        ),
    }

    split_rows = {
        split_name: [
            row
            for row in rows
            if row["singer_id"] in singers
        ]
        for split_name, singers
        in split_singers.items()
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_files = {
        "train": write_manifest(
            split_rows["train"],
            "vocalset_train.csv",
        ),
        "validation": write_manifest(
            split_rows["validation"],
            "vocalset_validation.csv",
        ),
        "test": write_manifest(
            split_rows["test"],
            "vocalset_test.csv",
        ),
    }

    summary = {
        "random_seed": RANDOM_SEED,
        "splits": {
            split_name: summarize_split(rows)
            for split_name, rows
            in split_rows.items()
        },
    }

    summary_file = (
        OUTPUT_DIRECTORY
        / "vocalset_split_summary.json"
    )

    summary_file.write_text(
        json.dumps(
            summary,
            indent=4,
        ),
        encoding="utf-8",
    )

    for split_name in [
        "train",
        "validation",
        "test",
    ]:
        split_summary = summary["splits"][
            split_name
        ]

        print(f"\n{split_name.upper()}")
        print(
            f"Singers: "
            f"{split_summary['singer_count']}"
        )
        print(
            f"Files: "
            f"{split_summary['file_count']}"
        )
        print(
            f"Duration: "
            f"{split_summary['duration_hours']:.2f} hours"
        )
        print(
            "Singer IDs: "
            + ", ".join(
                split_summary["singers"]
            )
        )

        print("Class counts:")

        for technique, count in (
            split_summary["class_counts"].items()
        ):
            print(
                f"  {technique:<12}: {count}"
            )

    print("\nCreated:")

    for path in output_files.values():
        print(path)

    print(summary_file)


if __name__ == "__main__":
    main()