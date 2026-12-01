import csv
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "vocal_classifier"
    / "sample_techniques.json"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "vocal_classifier"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "sample_techniques_postprocessed.json"
)

OUTPUT_CSV = (
    OUTPUT_DIRECTORY
    / "sample_techniques_postprocessed.csv"
)

CONFIDENCE_THRESHOLD = 0.45
MINIMUM_ABSOLUTE_RMS = 0.02
RELATIVE_SILENCE_RATIO = 0.20


def main() -> None:
    input_data = json.loads(
        INPUT_FILE.read_text(
            encoding="utf-8"
        )
    )

    predictions = input_data[
        "predictions"
    ]

    active_rms_values = [
        float(prediction["rms"])
        for prediction in predictions
        if float(prediction["rms"])
        >= MINIMUM_ABSOLUTE_RMS
    ]

    median_rms = float(
        np.median(active_rms_values)
    )

    silence_threshold = max(
        MINIMUM_ABSOLUTE_RMS,
        median_rms
        * RELATIVE_SILENCE_RATIO,
    )

    processed = []

    for index, prediction in enumerate(
        predictions
    ):
        raw_label = prediction[
            "predicted_technique"
        ]

        confidence = float(
            prediction["confidence"]
        )

        rms = float(
            prediction["rms"]
        )

        final_label = raw_label
        status = "confident"

        if rms < silence_threshold:
            final_label = "silence"
            status = "silence_filtered"

        elif confidence < CONFIDENCE_THRESHOLD:
            previous_label = None
            next_label = None

            if index > 0:
                previous_label = predictions[
                    index - 1
                ]["predicted_technique"]

            if index + 1 < len(predictions):
                next_label = predictions[
                    index + 1
                ]["predicted_technique"]

            # Preserve a low-confidence prediction only when
            # both neighbouring windows support the same label.
            if (
                previous_label == raw_label
                and next_label == raw_label
            ):
                final_label = raw_label
                status = "temporally_supported"
            else:
                final_label = "uncertain"
                status = "low_confidence"

        processed.append(
            {
                "window_id": prediction[
                    "window_id"
                ],
                "start_time_s": prediction[
                    "start_time_s"
                ],
                "end_time_s": prediction[
                    "end_time_s"
                ],
                "raw_prediction": raw_label,
                "final_label": final_label,
                "confidence": confidence,
                "rms": rms,
                "status": status,
                "probabilities": prediction[
                    "probabilities"
                ],
            }
        )

    output_data = {
        "audio_file": input_data[
            "audio_file"
        ],
        "confidence_threshold": (
            CONFIDENCE_THRESHOLD
        ),
        "median_active_rms": round(
            median_rms,
            6,
        ),
        "silence_threshold": round(
            silence_threshold,
            6,
        ),
        "predictions": processed,
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            output_data,
            indent=4,
        ),
        encoding="utf-8",
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "window_id",
                "start_time_s",
                "end_time_s",
                "raw_prediction",
                "final_label",
                "confidence",
                "rms",
                "status",
            ],
        )

        writer.writeheader()

        for prediction in processed:
            writer.writerow(
                {
                    key: prediction[key]
                    for key in writer.fieldnames
                }
            )

    print(
        f"Median active RMS: "
        f"{median_rms:.6f}"
    )

    print(
        f"Silence threshold: "
        f"{silence_threshold:.6f}"
    )

    print(
        f"Confidence threshold: "
        f"{CONFIDENCE_THRESHOLD:.2f}"
    )

    print("\nPostprocessed predictions:")

    for prediction in processed:
        print(
            f"{prediction['start_time_s']:>6.2f}s – "
            f"{prediction['end_time_s']:>6.2f}s | "
            f"{prediction['final_label']:<10} | "
            f"{prediction['status']:<20} | "
            f"{prediction['confidence']:.3f}"
        )

    print(f"\nCreated: {OUTPUT_CSV}")
    print(f"Created: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()