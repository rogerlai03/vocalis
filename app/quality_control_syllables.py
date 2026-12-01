from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "whisperx_corrected"
    / "sample_syllable_alignment.json"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "whisperx_corrected"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "sample_syllable_alignment_qc.json"
)

OUTPUT_CSV = (
    OUTPUT_DIRECTORY
    / "sample_syllable_alignment_qc.csv"
)


LOW_ALIGNMENT_THRESHOLD = 0.30
VERY_SHORT_THRESHOLD_S = 0.05
SHORT_THRESHOLD_S = 0.10


# Manual corrections are kept explicitly so that the
# user-assisted correction process is reproducible.
#
# syllable_047 was incorrectly placed by corrected-lyrics
# forced alignment at 18.707–18.727 seconds with score 0.001.
#
# The medium.en automatic transcription independently
# detected the word "I" at 19.426–19.507 seconds with
# alignment score 0.639.
MANUAL_CORRECTIONS: dict[str, dict[str, Any]] = {
    "syllable_047": {
        "start_time_s": 19.426,
        "end_time_s": 19.507,
        "alignment_score": 0.639,
        "timing_method": (
            "manual_override_from_medium_asr"
        ),
        "correction_note": (
            "Replaced unreliable forced-alignment "
            "timestamp using the independently detected "
            "medium.en WhisperX timestamp."
        ),
    }
}


def load_alignment() -> dict[str, Any]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    return json.loads(
        INPUT_FILE.read_text(
            encoding="utf-8"
        )
    )


def assign_quality_status(
    duration_s: float,
    alignment_score: float | None,
) -> tuple[str, str]:
    if alignment_score is None:
        return (
            "missing_alignment_score",
            "No alignment confidence score is available.",
        )

    if alignment_score < LOW_ALIGNMENT_THRESHOLD:
        return (
            "low_alignment_confidence",
            (
                "Timestamp retained, but the alignment "
                "confidence is below the accepted threshold."
            ),
        )

    if duration_s < VERY_SHORT_THRESHOLD_S:
        return (
            "very_short",
            (
                "Syllable is shorter than 50 ms and should "
                "not be classified without contextual audio."
            ),
        )

    if duration_s < SHORT_THRESHOLD_S:
        return (
            "short_but_usable",
            (
                "Boundary is usable as an alignment marker. "
                "Technique analysis must include surrounding "
                "audio context."
            ),
        )

    return (
        "accepted",
        "Alignment is suitable for subsequent processing.",
    )


def apply_quality_control(
    syllable: dict[str, Any],
) -> dict[str, Any]:
    result = dict(syllable)

    syllable_id = str(
        result["syllable_id"]
    )

    result["original_start_time_s"] = float(
        result["start_time_s"]
    )

    result["original_end_time_s"] = float(
        result["end_time_s"]
    )

    original_score = result.get(
        "alignment_score"
    )

    result["original_alignment_score"] = (
        float(original_score)
        if original_score is not None
        else None
    )

    result["correction_applied"] = False
    result["correction_note"] = ""

    correction = MANUAL_CORRECTIONS.get(
        syllable_id
    )

    if correction is not None:
        result.update(correction)
        result["correction_applied"] = True

    start_time = float(
        result["start_time_s"]
    )

    end_time = float(
        result["end_time_s"]
    )

    duration = max(
        0.0,
        end_time - start_time,
    )

    result["duration_s"] = duration

    score = result.get(
        "alignment_score"
    )

    numeric_score = (
        float(score)
        if score is not None
        else None
    )

    quality_status, quality_note = (
        assign_quality_status(
            duration_s=duration,
            alignment_score=numeric_score,
        )
    )

    result["quality_status"] = (
        quality_status
    )

    result["quality_note"] = quality_note

    result["usable_for_technique_analysis"] = (
        quality_status
        in {
            "accepted",
            "short_but_usable",
        }
    )

    return result


def format_score(
    score: float | None,
) -> str:
    if score is None:
        return "N/A"

    return f"{score:.3f}"


def main() -> None:
    input_data = load_alignment()

    processed_syllables = [
        apply_quality_control(syllable)
        for syllable in input_data[
            "syllables"
        ]
    ]

    output_data = {
        **input_data,
        "quality_control": {
            "low_alignment_threshold": (
                LOW_ALIGNMENT_THRESHOLD
            ),
            "very_short_threshold_s": (
                VERY_SHORT_THRESHOLD_S
            ),
            "short_threshold_s": (
                SHORT_THRESHOLD_S
            ),
            "manual_correction_count": (
                len(MANUAL_CORRECTIONS)
            ),
        },
        "syllables": processed_syllables,
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            output_data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_fields = [
        "syllable_id",
        "line_number",
        "word_index",
        "word_number_in_line",
        "word",
        "syllable",
        "syllable_index",
        "syllable_count",
        "start_time_s",
        "end_time_s",
        "duration_s",
        "alignment_score",
        "timing_method",
        "quality_status",
        "usable_for_technique_analysis",
        "correction_applied",
        "correction_note",
        "original_start_time_s",
        "original_end_time_s",
        "original_alignment_score",
        "quality_note",
    ]

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=csv_fields,
        )

        writer.writeheader()

        for syllable in processed_syllables:
            writer.writerow(
                {
                    field: syllable.get(field)
                    for field in csv_fields
                }
            )

    corrected = [
        syllable
        for syllable in processed_syllables
        if syllable["correction_applied"]
    ]

    flagged = [
        syllable
        for syllable in processed_syllables
        if syllable["quality_status"]
        != "accepted"
    ]

    print(
        f"Total syllables: "
        f"{len(processed_syllables)}"
    )

    print(
        f"Manual corrections: "
        f"{len(corrected)}"
    )

    print(
        f"Flagged syllables: "
        f"{len(flagged)}"
    )

    print("\nQuality-control results:")

    for syllable in flagged:
        score_text = format_score(
            syllable.get(
                "alignment_score"
            )
        )

        print(
            f"{syllable['syllable_id']:<13} | "
            f"{syllable['word']:<9} | "
            f"{syllable['syllable']:<7} | "
            f"{syllable['start_time_s']:>7.3f}s – "
            f"{syllable['end_time_s']:>7.3f}s | "
            f"{syllable['duration_s']:>6.3f}s | "
            f"{score_text:<5} | "
            f"{syllable['quality_status']}"
        )

    print(
        f"\nCreated: {OUTPUT_CSV}"
    )

    print(
        f"Created: {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()