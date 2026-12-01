from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from app.vocal_cnn import VocalTechniqueCNN
from app.vocalset_dataset import (
    HOP_LENGTH,
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    N_FFT,
    N_MELS,
    TARGET_SAMPLE_RATE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "separated"
    / "htdemucs"
    / "sample"
    / "vocals.wav"
)

SYLLABLE_ALIGNMENT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "whisperx_corrected"
    / "sample_syllable_alignment_qc.json"
)

BASELINE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "vocal_cnn_baseline_f1_0621.pt"
)

AUGMENTED_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "vocal_cnn_augmented_best.pt"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "vocal_classifier"
)

OUTPUT_CSV = (
    OUTPUT_DIRECTORY
    / "sample_syllable_techniques.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "sample_syllable_techniques.json"
)


# The model was trained with three-second audio examples.
MODEL_INPUT_DURATION_SECONDS = 3.0

BASELINE_WEIGHT = 0.4
AUGMENTED_WEIGHT = 0.6

CONFIDENCE_THRESHOLD = 0.45
MINIMUM_FOCUS_RMS = 0.002


def validate_files() -> None:
    required_files = [
        AUDIO_FILE,
        SYLLABLE_ALIGNMENT_FILE,
        BASELINE_CHECKPOINT,
        AUGMENTED_CHECKPOINT,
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


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> VocalTechniqueCNN:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = VocalTechniqueCNN(
        number_of_classes=len(LABEL_TO_INDEX)
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def load_syllables() -> list[dict[str, Any]]:
    alignment_data = json.loads(
        SYLLABLE_ALIGNMENT_FILE.read_text(
            encoding="utf-8"
        )
    )

    syllables = alignment_data.get(
        "syllables",
        [],
    )

    if not syllables:
        raise ValueError(
            "No syllables were found in "
            f"{SYLLABLE_ALIGNMENT_FILE}"
        )

    return syllables


def calculate_rms(
    audio_segment: np.ndarray,
) -> float:
    if len(audio_segment) == 0:
        return 0.0

    return float(
        np.sqrt(
            np.mean(
                np.square(audio_segment)
            )
        )
    )


def extract_exact_syllable_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_time_s: float,
    end_time_s: float,
) -> np.ndarray:
    start_sample = max(
        0,
        int(
            round(
                start_time_s * sample_rate
            )
        ),
    )

    end_sample = min(
        len(audio),
        int(
            round(
                end_time_s * sample_rate
            )
        ),
    )

    if end_sample <= start_sample:
        return np.empty(
            0,
            dtype=np.float32,
        )

    return audio[
        start_sample:end_sample
    ]


def extract_centered_context(
    audio: np.ndarray,
    sample_rate: int,
    syllable_start_s: float,
    syllable_end_s: float,
) -> tuple[
    np.ndarray,
    float,
    float,
    float,
    float,
]:
    expected_samples = int(
        MODEL_INPUT_DURATION_SECONDS
        * sample_rate
    )

    syllable_midpoint_s = (
        syllable_start_s
        + syllable_end_s
    ) / 2.0

    requested_start_sample = int(
        round(
            (
                syllable_midpoint_s
                - MODEL_INPUT_DURATION_SECONDS
                / 2.0
            )
            * sample_rate
        )
    )

    requested_end_sample = (
        requested_start_sample
        + expected_samples
    )

    source_start_sample = max(
        0,
        requested_start_sample,
    )

    source_end_sample = min(
        len(audio),
        requested_end_sample,
    )

    destination_start_sample = (
        source_start_sample
        - requested_start_sample
    )

    copied_sample_count = max(
        0,
        source_end_sample
        - source_start_sample,
    )

    context_audio = np.zeros(
        expected_samples,
        dtype=np.float32,
    )

    if copied_sample_count > 0:
        destination_end_sample = (
            destination_start_sample
            + copied_sample_count
        )

        context_audio[
            destination_start_sample:
            destination_end_sample
        ] = audio[
            source_start_sample:
            source_end_sample
        ]

    actual_audio_start_s = (
        source_start_sample
        / sample_rate
    )

    actual_audio_end_s = (
        source_end_sample
        / sample_rate
    )

    left_padding_s = (
        destination_start_sample
        / sample_rate
    )

    right_padding_samples = (
        expected_samples
        - destination_start_sample
        - copied_sample_count
    )

    right_padding_s = (
        right_padding_samples
        / sample_rate
    )

    return (
        context_audio,
        actual_audio_start_s,
        actual_audio_end_s,
        left_padding_s,
        right_padding_s,
    )


def create_log_mel(
    audio_segment: np.ndarray,
) -> torch.Tensor:
    expected_samples = int(
        TARGET_SAMPLE_RATE
        * MODEL_INPUT_DURATION_SECONDS
    )

    if len(audio_segment) < expected_samples:
        audio_segment = np.pad(
            audio_segment,
            (
                0,
                expected_samples
                - len(audio_segment),
            ),
        )

    audio_segment = audio_segment[
        :expected_samples
    ]

    peak = float(
        np.max(
            np.abs(audio_segment)
        )
    )

    if peak > 0:
        audio_segment = (
            audio_segment / peak
        )

    mel_spectrogram = (
        librosa.feature.melspectrogram(
            y=audio_segment,
            sr=TARGET_SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=60,
            fmax=10000,
            power=2.0,
        )
    )

    log_mel = librosa.power_to_db(
        mel_spectrogram,
        ref=np.max,
    )

    mean = float(
        np.mean(log_mel)
    )

    standard_deviation = float(
        np.std(log_mel)
    )

    if standard_deviation > 0:
        log_mel = (
            log_mel - mean
        ) / standard_deviation

    tensor = torch.from_numpy(
        log_mel.astype(
            np.float32
        )
    )

    return tensor.unsqueeze(
        0
    ).unsqueeze(
        0
    )


def classify_context(
    audio_context: np.ndarray,
    baseline_model: VocalTechniqueCNN,
    augmented_model: VocalTechniqueCNN,
    device: torch.device,
) -> dict[str, Any]:
    spectrogram = create_log_mel(
        audio_context
    ).to(device)

    with torch.no_grad():
        baseline_logits = baseline_model(
            spectrogram
        )

        augmented_logits = augmented_model(
            spectrogram
        )

        baseline_probabilities = (
            torch.softmax(
                baseline_logits,
                dim=1,
            )
        )

        augmented_probabilities = (
            torch.softmax(
                augmented_logits,
                dim=1,
            )
        )

        combined_probabilities = (
            BASELINE_WEIGHT
            * baseline_probabilities
            + AUGMENTED_WEIGHT
            * augmented_probabilities
        )

    predicted_index = int(
        torch.argmax(
            combined_probabilities,
            dim=1,
        ).item()
    )

    raw_label = INDEX_TO_LABEL[
        predicted_index
    ]

    confidence = float(
        combined_probabilities[
            0,
            predicted_index,
        ].item()
    )

    class_probabilities = {
        INDEX_TO_LABEL[index]: round(
            float(
                combined_probabilities[
                    0,
                    index,
                ].item()
            ),
            6,
        )
        for index in range(
            len(INDEX_TO_LABEL)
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
        "confidence": confidence,
        "prediction_status": (
            prediction_status
        ),
        "probabilities": (
            class_probabilities
        ),
    }


def create_rejected_prediction(
    syllable: dict[str, Any],
    reason: str,
    focus_rms: float,
    context_rms: float | None = None,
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
        "left_padding_s": None,
        "right_padding_s": None,
        "focus_rms": round(
            focus_rms,
            6,
        ),
        "context_rms": (
            round(context_rms, 6)
            if context_rms is not None
            else None
        ),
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

    baseline_model = load_model(
        BASELINE_CHECKPOINT,
        device,
    )

    augmented_model = load_model(
        AUGMENTED_CHECKPOINT,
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

    audio_duration_s = (
        len(audio) / sample_rate
    )

    syllables = load_syllables()

    predictions = []

    for syllable in syllables:
        syllable_start_s = float(
            syllable["start_time_s"]
        )

        syllable_end_s = float(
            syllable["end_time_s"]
        )

        exact_syllable_audio = (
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
            exact_syllable_audio
        )

        usable = bool(
            syllable.get(
                "usable_for_technique_analysis",
                False,
            )
        )

        if not usable:
            predictions.append(
                create_rejected_prediction(
                    syllable=syllable,
                    reason=(
                        "alignment_rejected"
                    ),
                    focus_rms=focus_rms,
                )
            )

            continue

        (
            context_audio,
            analysis_start_s,
            analysis_end_s,
            left_padding_s,
            right_padding_s,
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

        context_rms = calculate_rms(
            context_audio
        )

        if focus_rms < MINIMUM_FOCUS_RMS:
            predictions.append(
                create_rejected_prediction(
                    syllable=syllable,
                    reason=(
                        "near_silent_syllable"
                    ),
                    focus_rms=focus_rms,
                    context_rms=context_rms,
                )
            )

            continue

        classification = classify_context(
            audio_context=context_audio,
            baseline_model=baseline_model,
            augmented_model=augmented_model,
            device=device,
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
                "word": syllable["word"],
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
                "left_padding_s": round(
                    left_padding_s,
                    6,
                ),
                "right_padding_s": round(
                    right_padding_s,
                    6,
                ),
                "focus_rms": round(
                    focus_rms,
                    6,
                ),
                "context_rms": round(
                    context_rms,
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
        "audio_file": str(AUDIO_FILE),
        "syllable_alignment_file": str(
            SYLLABLE_ALIGNMENT_FILE
        ),
        "audio_duration_s": round(
            audio_duration_s,
            6,
        ),
        "target_sample_rate": (
            TARGET_SAMPLE_RATE
        ),
        "model_input_duration_s": (
            MODEL_INPUT_DURATION_SECONDS
        ),
        "context_strategy": (
            "three-second window centred on "
            "each aligned syllable"
        ),
        "confidence_threshold": (
            CONFIDENCE_THRESHOLD
        ),
        "minimum_focus_rms": (
            MINIMUM_FOCUS_RMS
        ),
        "baseline_checkpoint": (
            BASELINE_CHECKPOINT.name
        ),
        "augmented_checkpoint": (
            AUGMENTED_CHECKPOINT.name
        ),
        "baseline_weight": (
            BASELINE_WEIGHT
        ),
        "augmented_weight": (
            AUGMENTED_WEIGHT
        ),
        "prediction_count": len(
            predictions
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
        "left_padding_s",
        "right_padding_s",
        "focus_rms",
        "context_rms",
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
                    field: prediction.get(field)
                    for field in csv_fields
                }
            )

    confident_count = sum(
        prediction["prediction_status"]
        == "confident"
        for prediction in predictions
    )

    uncertain_count = sum(
        prediction["prediction_status"]
        == "low_confidence"
        for prediction in predictions
    )

    rejected_count = sum(
        prediction["prediction_status"]
        in {
            "alignment_rejected",
            "near_silent_syllable",
        }
        for prediction in predictions
    )

    print(
        f"Audio duration: "
        f"{audio_duration_s:.2f}s"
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
        "\nSyllable-level technique predictions:"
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

        label_text = (
            prediction.get(
                "final_label"
            )
            or "-"
        )

        print(
            f"{prediction['syllable_id']:<13} | "
            f"{prediction['word']:<9} | "
            f"{prediction['syllable']:<7} | "
            f"{prediction['syllable_start_time_s']:>7.3f}s"
            f" - "
            f"{prediction['syllable_end_time_s']:>7.3f}s"
            f" | "
            f"{label_text:<10}"
            f" | "
            f"{confidence_text:<5}"
            f" | "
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