import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NOTES_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "quantized_notes.csv"
)

LYRICS_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_lyrics_line_timing.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "lyric_note_mapping.json"
)


def load_notes() -> list[dict]:
    notes = []

    with NOTES_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):
            notes.append(
                {
                    "note_id": f"note_{index:03d}",
                    "pitch_midi": int(
                        float(row["pitch_midi"])
                    ),
                    "start_time_s": float(
                        row["start_time_s"]
                    ),
                    "end_time_s": float(
                        row["end_time_s"]
                    ),
                    "start_beat": float(
                        row["start_beat"]
                    ),
                    "end_beat": float(
                        row["end_beat"]
                    ),
                }
            )

    return notes


def load_lyrics() -> dict:
    return json.loads(
        LYRICS_FILE.read_text(
            encoding="utf-8"
        )
    )


def notes_overlapping_line(
    notes: list[dict],
    line_start: float,
    line_end: float,
) -> list[dict]:
    overlapping = []

    for note_item in notes:
        overlap_start = max(
            note_item["start_time_s"],
            line_start,
        )

        overlap_end = min(
            note_item["end_time_s"],
            line_end,
        )

        if overlap_end > overlap_start:
            overlapping.append(note_item)

    return overlapping


def main() -> None:
    notes = load_notes()
    lyric_data = load_lyrics()

    mappings = []

    for line in lyric_data["lines"]:
        line_start = float(line["start"])
        line_end = float(line["end"])

        matched_notes = notes_overlapping_line(
            notes,
            line_start,
            line_end,
        )

        mappings.append(
            {
                "line_id": line["line_id"],
                "text": line["text"],
                "start_time_s": line_start,
                "end_time_s": line_end,
                "note_count": len(matched_notes),
                "note_ids": [
                    note_item["note_id"]
                    for note_item in matched_notes
                ],
                "first_note_id": (
                    matched_notes[0]["note_id"]
                    if matched_notes
                    else None
                ),
                "first_note_beat": (
                    matched_notes[0]["start_beat"]
                    if matched_notes
                    else None
                ),
                "last_note_id": (
                    matched_notes[-1]["note_id"]
                    if matched_notes
                    else None
                ),
                "last_note_beat": (
                    matched_notes[-1]["end_beat"]
                    if matched_notes
                    else None
                ),
            }
        )

    result = {
        "notes_file": NOTES_FILE.name,
        "lyrics_file": LYRICS_FILE.name,
        "total_notes": len(notes),
        "line_mappings": mappings,
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Total notes: {len(notes)}")
    print(f"Lyric lines: {len(mappings)}")
    print()

    for mapping in mappings:
        print(
            f"{mapping['line_id']} | "
            f"{mapping['note_count']:>2} notes | "
            f"{mapping['first_note_id']} – "
            f"{mapping['last_note_id']} | "
            f"{mapping['text']}"
        )

    print(f"\nCreated: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()