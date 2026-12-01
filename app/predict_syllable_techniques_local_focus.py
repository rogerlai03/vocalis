from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from app.predict_syllable_techniques import (
    AUDIO_FILE,
    CONFIDENCE_THRESHOLD,
    MINIMUM_FOCUS_RMS,
    MODEL_INPUT_DURATION_SECONDS,
    SYLLABLE_ALIGNMENT_FILE,
    calculate_rms,
    create_log_mel,
    extract_centered_context,
    extract_exact_syllable_audio,
    load_model,
    load_syllables,
)
from app.vocalset_dataset import (
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    TARGET_SAMPLE_RATE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOCAL_FOCUS_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "vocal_cnn_local_focus_best.pt"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "vocal_classifier"
)

OUTPUT_CSV = (
    OUTPUT_DIRECTORY
    / "sample_syllable_techniques_local_focus.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "sample_syllable_techniques_local_focus.json"
)

FOCUS_MARGIN_SECONDS = 0.20
OUTSIDE_GAIN = 0.15
FADE_DURATION_SECONDS = 0.03


def validate_files() -> None:
    required_files = [
        AUDIO_FILE,
        SYLLABLE_ALIGNMENT_FILE,
        LOCAL_FOCUS_CHECKPOINT,
    ]

    missing_files = [
        file_path
        for file_path in required_files
        if not file_path.exists()
    ]

    if missing_files:
        missing_text = "\n".join(
            str(file_path)
            for file_path in missing_files
        )

        raise FileNotFoundError(
            "The following required files are missing:\n"
            f"{missing_text}"
        )


def apply_local_focus_envelope(
    audio_context: np.ndarray,
    sample_rate: int,
    syllable_start_s: float,
    syllable_end_s: float,
) -> tuple[np.ndarray, float, float]:
    syllable_midpoint_s = (
        syllable_start_s
        + syllable_end_s
    ) / 2.0

    requested_context_start_s = (
        syllable_midpoint_s
        - MODEL_INPUT_DURATION_SECONDS / 2.0
    )

    focus_start_relative_s = max(
        0.0,
        syllable_start_s
        - requested_context_start_s
        - FOCUS_MARGIN_SECONDS,
    )

    focus_end_relative_s = min(
        MODEL_INPUT_DURATION_SECONDS,
        syllable_end_s
        - requested_context_start_s
        + FOCUS_MARGIN_SECONDS,
    )

    focus_start_sample = int(
        round(
            focus_start_relative_s
            * sample_rate
        )
    )

    focus_end_sample = int(
        round(
            focus_end_relative_s
            * sample_rate
        )
    )

    focus_start_sample = int(
        np.clip(
            focus_start_sample,
            0,
            len(audio_context),
        )
    )

    focus_end_sample = int(
        np.clip(
            focus_end_sample,
            focus_start_sample,
            len(audio_context),
        )
    )

    envelope = np.full(
        len(audio_context),
        OUTSIDE_GAIN,
        dtype=np.float32,
    )

    envelope[
        focus_start_sample:
        focus_end_sample
    ] = 1.0

    fade_samples = max(
        1,
        int(
            round(
                FADE_DURATION_SECONDS
                * sample_rate
            )
        ),
    )

    left_fade_start = max(
        0,
        focus_start_sample
        - fade_samples,
    )

    left_fade_length = (
        focus_start_sample
        - left_fade_start
    )

    if left_fade_length > 0:
        envelope[
            left_fade_start:
            focus_start_sample
        ] = np.linspace(
            OUTSIDE_GAIN,
            1.0,
            left_fade_length,
            endpoint=False,
            dtype=np.float32,
        )

    right_fade_end = min(
        len(audio_context),
        focus_end_sample
        + fade_samples,
    )

    right_fade_length = (
        right_fade_end
        - focus_end_sample
    )

    if right_fade_length > 0:
        envelope[
            focus_end_sample:
            right_fade_end
        ] = np.linspace(
            1.0,
            OUTSIDE_GAIN,
            right_fade_length,
            endpoint=False,
            dtype=np.float32,
        )

    focused_context = (
        audio_context
        * envelope
    ).astype(np.float32)

    return (
        focused_context,
        focus_start_relative_s,
        focus_end_relative_s,
    )


def classify_focused_context(
    audio_context: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    spectrogram = create_log_mel(
        audio_context
    ).to(device)

    with torch.no_grad():
        logits = model(
            spectrogram
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    predicted_index = int(
        torch.argmax(
            probabilities,
            dim=1,
        ).item()
    )

    raw_label = INDEX_TO_LABEL[
        predicted_index
    ]

    confidence = float(
        probabilities[
            0,
            predicted_index,
        ].item()
    )

    class_probabilities = {
        INDEX_TO_LABEL[index]: round(
            float(
                probabilities[
                    0,
                    index,
                ].item()
            ),
            6,
        )
        for index in range(
            len(LABEL_TO_INDEX)
        )
    }

    if confidence >= CONFIDENCE_THRESHOLD:
        final_label = raw_label
        prediction_status = "confident"
    else:
        final_label = "uncertain"
        prediction_status = "low_confidence"

    return {
        "raw_prediction": raw_label,
        "final_label": final_label,
        "confidence": round(
            confidence,
            6,
        ),
        "prediction_status": (
            prediction_status
        ),
        "probabilities": (
            class_probabilities
        ),
    }


def build_rejected_result(
    syllable: dict[str, Any],
    reason: str,
    focus_rms: float,
) -> dict[str, Any]:
    return {
        "syllable_id": syllable[
            "syllable_id"
        ],
        "line_number": syllable[
            "line_number"
        ],
        "word_index": syllable[
            "word_index"
        ],
        "word": syllable[
            "word"
        ],
        "syllable": syllable[
            "syllable"
        ],
        "syllable_index": syllable[
            "syllable_index"
        ],
        "syllable_count": syllable[
            "syllable_count"
        ],
        "syllable_start_time_s": round(
            float(
                syllable["start_time_s"]
            ),
            6,
        ),
        "syllable_end_time_s": round(
            float(
                syllable["end_time_s"]
            ),
            6,
        ),
        "syllable_duration_s": round(
            float(
                syllable["duration_s"]
            ),
            6,
        ),
        "alignment_score": syllable.get(
            "alignment_score"
        ),
        "alignment_quality_status": (
            syllable.get(
                "quality_status"
            )
        ),
        "analysis_start_time_s": None,
        "analysis_end_time_s": None,
        "focus_region_start_s": None,
        "focus_region_end_s": None,
        "focus_rms": round(
            focus_rms,
            6,
        ),
        "unmasked_context_rms": None,
        "focused_context_rms": None,
        "raw_prediction": None,
        "final_label": None,
        "confidence": None,
        "prediction_status": reason,
        "probabilities": {},
    }


def main() -> None:
    validate_files()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    print(
        "Checkpoint: "
        f"{LOCAL_FOCUS_CHECKPOINT.name}"
    )

    model = load_model(
        LOCAL_FOCUS_CHECKPOINT,
        device,
    )

    audio, sample_rate = librosa.load(
        AUDIO_FILE,
        sr=TARGET_SAMPLE_RATE,
        mono=True,
    )

    audio = audio.astype(
        np.float32
    )

    syllables = load_syllables()
    predictions: list[dict[str, Any]] = []

    for syllable in syllables:
        syllable_start_s = float(
            syllable["start_time_s"]
        )

        syllable_end_s = float(
            syllable["end_time_s"]
        )

        exact_audio = (
            extract_exact_syllable_audio(
                audio=audio,
                sample_rate=sample_rate,
                start_time_s=(
                    syllable_start_s
                ),
                end_time_s=(
                    syllable_end_s
                ),
            )
        )

        focus_rms = calculate_rms(
            exact_audio
        )

        usable = bool(
            syllable.get(
                "usable_for_technique_analysis",
                False,
            )
        )

        if not usable:
            predictions.append(
                build_rejected_result(
                    syllable=syllable,
                    reason="alignment_rejected",
                    focus_rms=focus_rms,
                )
            )
            continue

        if focus_rms < MINIMUM_FOCUS_RMS:
            predictions.append(
                build_rejected_result(
                    syllable=syllable,
                    reason="near_silent_syllable",
                    focus_rms=focus_rms,
                )
            )
            continue

        (
            context_audio,
            analysis_start_s,
            analysis_end_s,
            _left_padding_s,
            _right_padding_s,
        ) = extract_centered_context(
            audio=audio,
            sample_rate=sample_rate,
            syllable_start_s=(
                syllable_start_s
            ),
            syllable_end_s=(
                syllable_end_s
            ),
        )

        (
            focused_context,
            focus_region_start_s,
            focus_region_end_s,
        ) = apply_local_focus_envelope(
            audio_context=context_audio,
            sample_rate=sample_rate,
            syllable_start_s=(
                syllable_start_s
            ),
            syllable_end_s=(
                syllable_end_s
            ),
        )

        classification = (
            classify_focused_context(
                audio_context=(
                    focused_context
                ),
                model=model,
                device=device,
            )
        )

        predictions.append(
            {
                "syllable_id": syllable[
                    "syllable_id"
                ],
                "line_number": syllable[
                    "line_number"
                ],
                "word_index": syllable[
                    "word_index"
                ],
                "word": syllable[
                    "word"
                ],
                "syllable": syllable[
                    "syllable"
                ],
                "syllable_index": syllable[
                    "syllable_index"
                ],
                "syllable_count": syllable[
                    "syllable_count"
                ],
                "syllable_start_time_s": round(
                    syllable_start_s,
                    6,
                ),
                "syllable_end_time_s": round(
                    syllable_end_s,
                    6,
                ),
                "syllable_duration_s": round(
                    syllable_end_s
                    - syllable_start_s,
                    6,
                ),
                "alignment_score": (
                    syllable.get(
                        "alignment_score"
                    )
                ),
                "alignment_quality_status": (
                    syllable.get(
                        "quality_status"
                    )
                ),
                "analysis_start_time_s": round(
                    analysis_start_s,
                    6,
                ),
                "analysis_end_time_s": round(
                    analysis_end_s,
                    6,
                ),
                "focus_region_start_s": round(
                    focus_region_start_s,
                    6,
                ),
                "focus_region_end_s": round(
                    focus_region_end_s,
                    6,
                ),
                "focus_rms": round(
                    focus_rms,
                    6,
                ),
                "unmasked_context_rms": round(
                    calculate_rms(
                        context_audio
                    ),
                    6,
                ),
                "focused_context_rms": round(
                    calculate_rms(
                        focused_context
                    ),
                    6,
                ),
                **classification,
            }
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_data = {
        "audio_file": str(
            AUDIO_FILE
        ),
        "syllable_alignment_file": str(
            SYLLABLE_ALIGNMENT_FILE
        ),
        "checkpoint": (
            LOCAL_FOCUS_CHECKPOINT.name
        ),
        "model_input_duration_s": (
            MODEL_INPUT_DURATION_SECONDS
        ),
        "focus_margin_s": (
            FOCUS_MARGIN_SECONDS
        ),
        "outside_gain": (
            OUTSIDE_GAIN
        ),
        "fade_duration_s": (
            FADE_DURATION_SECONDS
        ),
        "confidence_threshold": (
            CONFIDENCE_THRESHOLD
        ),
        "predictions": predictions,
    }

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
        "word",
        "syllable",
        "syllable_index",
        "syllable_count",
        "syllable_start_time_s",
        "syllable_end_time_s",
        "syllable_duration_s",
        "alignment_score",
        "alignment_quality_status",
        "analysis_start_time_s",
        "analysis_end_time_s",
        "focus_region_start_s",
        "focus_region_end_s",
        "focus_rms",
        "unmasked_context_rms",
        "focused_context_rms",
        "raw_prediction",
        "final_label",
        "confidence",
        "prediction_status",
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

        for prediction in predictions:
            writer.writerow(
                {
                    field: prediction.get(
                        field
                    )
                    for field in csv_fields
                }
            )

    confident_count = sum(
        prediction[
            "prediction_status"
        ] == "confident"
        for prediction in predictions
    )

    uncertain_count = sum(
        prediction[
            "prediction_status"
        ] == "low_confidence"
        for prediction in predictions
    )

    rejected_count = sum(
        prediction[
            "prediction_status"
        ] in {
            "alignment_rejected",
            "near_silent_syllable",
        }
        for prediction in predictions
    )

    print(
        f"Syllables received: "
        f"{len(syllables)}"
    )

    print(
        f"Confident predictions: "
        f"{confident_count}"
    )

    print(
        f"Uncertain predictions: "
        f"{uncertain_count}"
    )

    print(
        f"Rejected predictions: "
        f"{rejected_count}"
    )

    print(
        "\nLocal-focus syllable predictions:"
    )

    for prediction in predictions:
        confidence = prediction.get(
            "confidence"
        )

        confidence_text = (
            f"{confidence:.3f}"
            if confidence is not None
            else "N/A"
        )

        final_label = (
            prediction.get(
                "final_label"
            )
            or "-"
        )

        print(
            f"{prediction['syllable_id']:<13} | "
            f"{prediction['word']:<9} | "
            f"{prediction['syllable']:<7} | "
            f"{final_label:<10} | "
            f"{confidence_text:<5} | "
            f"{prediction['prediction_status']}"
        )

    print(
        f"\nCreated: {OUTPUT_CSV}"
    )

    print(
        f"Created: {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()