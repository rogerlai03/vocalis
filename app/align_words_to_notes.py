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
    / "word_note_alignment.json"
)


def load_notes() -> list[dict]:
    notes = []

    with NOTES_FILE.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):
            notes.append(
                {
                    "note_id": f"note_{index:03d}",
                    "pitch_midi": int(float(row["pitch_midi"])),
                    "start_time_s": float(row["start_time_s"]),
                    "end_time_s": float(row["end_time_s"]),
                    "start_beat": float(row["start_beat"]),
                    "end_beat": float(row["end_beat"]),
                }
            )

    return notes


def load_lyrics() -> dict:
    return json.loads(
        LYRICS_FILE.read_text(encoding="utf-8")
    )


def notes_for_line(
    notes: list[dict],
    line_start: float,
    line_end: float,
) -> list[dict]:
    matched = []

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
            matched.append(note_item)

    return matched


def distribute_notes(
    words: list[dict],
    line_notes: list[dict],
) -> list[dict]:
    if not words:
        return []

    if not line_notes:
        return [
            {
                "word_id": word["word_id"],
                "text": word["text"],
                "note_ids": [],
            }
            for word in words
        ]

    word_count = len(words)
    note_count = len(line_notes)

    alignments = []

    for word_index, word in enumerate(words):
        start_index = round(
            word_index * note_count / word_count
        )

        end_index = round(
            (word_index + 1) * note_count / word_count
        )

        assigned_notes = line_notes[
            start_index:end_index
        ]

        alignments.append(
            {
                "word_id": word["word_id"],
                "text": word["text"],
                "note_ids": [
                    note_item["note_id"]
                    for note_item in assigned_notes
                ],
                "start_time_s": (
                    assigned_notes[0]["start_time_s"]
                    if assigned_notes
                    else None
                ),
                "end_time_s": (
                    assigned_notes[-1]["end_time_s"]
                    if assigned_notes
                    else None
                ),
            }
        )

    return alignments


def main() -> None:
    notes = load_notes()
    lyrics_data = load_lyrics()

    line_results = []

    for line in lyrics_data["lines"]:
        line_start = float(line["start"])
        line_end = float(line["end"])

        matched_notes = notes_for_line(
            notes,
            line_start,
            line_end,
        )

        word_alignments = distribute_notes(
            line["words"],
            matched_notes,
        )

        line_results.append(
            {
                "line_id": line["line_id"],
                "text": line["text"],
                "note_count": len(matched_notes),
                "word_count": len(line["words"]),
                "words": word_alignments,
            }
        )

    result = {
        "notes_file": NOTES_FILE.name,
        "lyrics_file": LYRICS_FILE.name,
        "lines": line_results,
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    for line in line_results:
        print(f"\n{line['line_id']}: {line['text']}")

        for word in line["words"]:
            note_list = ", ".join(word["note_ids"])

            print(
                f"  {word['text']:<12} -> "
                f"{note_list}"
            )

    print(f"\nCreated: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()