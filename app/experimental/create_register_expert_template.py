"""Create a blank expert register annotation sheet from aligned lyric phrases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "register_expert_phrase_template.csv"
FIELDNAMES = (
    "project_id",
    "phrase_id",
    "start_time_s",
    "end_time_s",
    "lyrics",
    "expert_register",
    "annotator_id",
    "confidence",
    "comments",
)
ALLOWED_LABELS = ("chest", "mixed", "head_or_falsetto_dominant", "uncertain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_ids", nargs="*")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    project_ids = args.project_ids or sorted(path.name for path in PROJECTS_ROOT.iterdir() if path.is_dir())
    rows = []
    skipped = []
    for project_id in project_ids:
        alignment_path = PROJECTS_ROOT / project_id / "working" / "lyrics" / "word_alignment.json"
        if not alignment_path.exists():
            skipped.append({"project_id": project_id, "reason": "word_alignment_missing"})
            continue
        alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
        if str(alignment.get("language", "")).lower() not in {"en", "english"}:
            skipped.append({"project_id": project_id, "reason": "not_english"})
            continue
        for line in alignment.get("lines", []):
            rows.append(
                {
                    "project_id": project_id,
                    "phrase_id": line["line_id"],
                    "start_time_s": line["start_s"],
                    "end_time_s": line["end_s"],
                    "lyrics": line.get("text", ""),
                    "expert_register": "",
                    "annotator_id": "",
                    "confidence": "",
                    "comments": "",
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    instructions = {
        "template": args.output.name,
        "allowed_expert_register_values": list(ALLOWED_LABELS),
        "confidence_scale": "0.0 to 1.0, assigned by the human annotator",
        "terminology_limitation": "head_or_falsetto_dominant does not assert that head voice and falsetto are identical",
        "rows": len(rows),
        "projects_included": sorted({row["project_id"] for row in rows}),
        "skipped_projects": skipped,
        "ground_truth_policy": "Only completed human annotations are ground truth; model outputs are never copied into this template.",
    }
    instruction_path = args.output.with_suffix(".instructions.json")
    instruction_path.write_text(json.dumps(instructions, indent=2), encoding="utf-8")
    print(f"Blank expert phrases: {len(rows)}")
    print(f"Created: {args.output}")
    print(f"Instructions: {instruction_path}")


if __name__ == "__main__":
    main()
