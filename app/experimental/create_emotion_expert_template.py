"""Create a blank contextual lyric-emotion expert annotation template."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "emotion_expert_phrase_template.csv"
FIELDS = (
    "project_id", "phrase_id", "lyrics", "previous_phrase", "next_phrase",
    "primary_emotion", "secondary_emotions", "valence", "arousal", "intensity",
    "salient_words", "annotator_id", "annotator_confidence", "comments",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_ids", nargs="*")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    project_ids = args.project_ids or sorted(path.name for path in PROJECTS_ROOT.iterdir() if path.is_dir())
    rows = []
    skipped = []
    for project_id in project_ids:
        path = PROJECTS_ROOT / project_id / "working" / "lyrics" / "word_alignment.json"
        if not path.exists():
            skipped.append({"project_id": project_id, "reason": "word_alignment_missing"})
            continue
        alignment = json.loads(path.read_text(encoding="utf-8"))
        if str(alignment.get("language", "")).lower() not in {"en", "english"}:
            skipped.append({"project_id": project_id, "reason": "not_english"})
            continue
        lines = alignment.get("lines", [])
        for index, line in enumerate(lines):
            rows.append(
                {
                    "project_id": project_id,
                    "phrase_id": line["line_id"],
                    "lyrics": line.get("text", ""),
                    "previous_phrase": lines[index - 1].get("text", "") if index else "",
                    "next_phrase": lines[index + 1].get("text", "") if index + 1 < len(lines) else "",
                    **{field: "" for field in FIELDS[5:]},
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    instructions = {
        "rows": len(rows),
        "projects_included": sorted({row["project_id"] for row in rows}),
        "skipped_projects": skipped,
        "normalized_taxonomy": [
            "sadness", "joy", "anger", "fear", "tenderness", "hope",
            "loneliness", "regret", "confidence", "neutral_or_ambiguous", "ambiguous",
        ],
        "multi_label_format": "secondary_emotions and salient_words: semicolon-separated values",
        "numeric_ranges": "valence, arousal, intensity and annotator_confidence must be between 0 and 1",
        "ground_truth_policy": "All expert fields are blank; experimental model predictions are never copied into the template.",
    }
    instruction_path = args.output.with_suffix(".instructions.json")
    instruction_path.write_text(json.dumps(instructions, indent=2), encoding="utf-8")
    print(f"Blank expert emotion phrases: {len(rows)}")
    print(f"Created: {args.output}")
    print(f"Instructions: {instruction_path}")


if __name__ == "__main__":
    main()
