import csv
import json
from pathlib import Path

import librosa
import numpy as np
import torch

from app.vocal_cnn import VocalTechniqueCNN
from app.vocalset_dataset import (
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    HOP_LENGTH,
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

OUTPUT_CSV = OUTPUT_DIRECTORY / "sample_techniques.csv"
OUTPUT_JSON = OUTPUT_DIRECTORY / "sample_techniques.json"

WINDOW_DURATION_SECONDS = 3.0
WINDOW_HOP_SECONDS = 1.5

BASELINE_WEIGHT = 0.4
AUGMENTED_WEIGHT = 0.6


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


def create_log_mel(
    audio_segment: np.ndarray,
) -> torch.Tensor:
    expected_samples = int(
        TARGET_SAMPLE_RATE
        * WINDOW_DURATION_SECONDS
    )

    if len(audio_segment) < expected_samples:
        audio_segment = np.pad(
            audio_segment,
            (
                0,
                expected_samples - len(audio_segment),
            ),
        )

    audio_segment = audio_segment[:expected_samples]

    peak = float(
        np.max(np.abs(audio_segment))
    )

    if peak > 0:
        audio_segment = (
            audio_segment / peak
        )

    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio_segment,
        sr=TARGET_SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=60,
        fmax=10000,
        power=2.0,
    )

    log_mel = librosa.power_to_db(
        mel_spectrogram,
        ref=np.max,
    )

    mean = float(np.mean(log_mel))
    standard_deviation = float(
        np.std(log_mel)
    )

    if standard_deviation > 0:
        log_mel = (
            log_mel - mean
        ) / standard_deviation

    tensor = torch.from_numpy(
        log_mel.astype(np.float32)
    )

    return tensor.unsqueeze(0).unsqueeze(0)


def calculate_rms(
    audio_segment: np.ndarray,
) -> float:
    if len(audio_segment) == 0:
        return 0.0

    return float(
        np.sqrt(
            np.mean(audio_segment ** 2)
        )
    )


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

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

    audio_duration = len(audio) / sample_rate

    window_samples = int(
        WINDOW_DURATION_SECONDS
        * sample_rate
    )

    hop_samples = int(
        WINDOW_HOP_SECONDS
        * sample_rate
    )

    predictions = []

    window_number = 1

    for start_sample in range(
        0,
        len(audio),
        hop_samples,
    ):
        end_sample = min(
            start_sample + window_samples,
            len(audio),
        )

        segment = audio[
            start_sample:end_sample
        ]

        start_time = (
            start_sample / sample_rate
        )

        end_time = (
            end_sample / sample_rate
        )

        rms = calculate_rms(segment)

        # Ignore near-silent trailing sections.
        if rms < 0.002:
            continue

        spectrogram = create_log_mel(
            segment
        ).to(device)

        with torch.no_grad():
            baseline_logits = baseline_model(
                spectrogram
            )

            augmented_logits = augmented_model(
                spectrogram
            )

            baseline_probabilities = torch.softmax(
                baseline_logits,
                dim=1,
            )

            augmented_probabilities = torch.softmax(
                augmented_logits,
                dim=1,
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

        predicted_label = INDEX_TO_LABEL[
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

        predictions.append(
            {
                "window_id": (
                    f"window_{window_number:03d}"
                ),
                "start_time_s": round(
                    start_time,
                    3,
                ),
                "end_time_s": round(
                    end_time,
                    3,
                ),
                "predicted_technique": (
                    predicted_label
                ),
                "confidence": round(
                    confidence,
                    6,
                ),
                "rms": round(rms, 6),
                "probabilities": (
                    class_probabilities
                ),
            }
        )

        window_number += 1

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "window_id",
                "start_time_s",
                "end_time_s",
                "predicted_technique",
                "confidence",
                "rms",
            ]
        )

        for prediction in predictions:
            writer.writerow(
                [
                    prediction["window_id"],
                    prediction["start_time_s"],
                    prediction["end_time_s"],
                    prediction[
                        "predicted_technique"
                    ],
                    prediction["confidence"],
                    prediction["rms"],
                ]
            )

    output_data = {
        "audio_file": AUDIO_FILE.name,
        "audio_duration_s": round(
            audio_duration,
            3,
        ),
        "window_duration_s": (
            WINDOW_DURATION_SECONDS
        ),
        "window_hop_s": (
            WINDOW_HOP_SECONDS
        ),
        "baseline_weight": (
            BASELINE_WEIGHT
        ),
        "augmented_weight": (
            AUGMENTED_WEIGHT
        ),
        "predictions": predictions,
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            output_data,
            indent=4,
        ),
        encoding="utf-8",
    )

    print(
        f"Audio duration: "
        f"{audio_duration:.2f}s"
    )

    print(
        f"Windows analysed: "
        f"{len(predictions)}"
    )

    print("\nTechnique predictions:")

    for prediction in predictions:
        print(
            f"{prediction['start_time_s']:>6.2f}s – "
            f"{prediction['end_time_s']:>6.2f}s | "
            f"{prediction['predicted_technique']:<10} | "
            f"Confidence: "
            f"{prediction['confidence']:.3f}"
        )

    print(f"\nCreated: {OUTPUT_CSV}")
    print(f"Created: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()