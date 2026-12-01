import csv
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "segments"
    / "vocalset_train_segments.csv"
)

TARGET_SAMPLE_RATE = 22050
SEGMENT_DURATION_SECONDS = 3.0

EXPECTED_SAMPLES = int(
    TARGET_SAMPLE_RATE
    * SEGMENT_DURATION_SECONDS
)

N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128

LABEL_TO_INDEX = {
    "belt": 0,
    "breathy": 1,
    "straight": 2,
    "vibrato": 3,
    "vocal_fry": 4,
}

INDEX_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_INDEX.items()
}


class VocalSetDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        augment: bool = False,
    ) -> None:
        self.manifest_path = manifest_path
        self.augment = augment
        self.rows = self._load_manifest()

    def _load_manifest(self) -> list[dict]:
        with self.manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return list(csv.DictReader(file))

    def __len__(self) -> int:
        return len(self.rows)

    def _choose_start_time(
        self,
        row: dict,
    ) -> float:
        base_start = float(
            row["start_time_s"]
        )

        if not self.augment:
            return base_start

        source_duration = float(
            row["source_duration_s"]
        )

        maximum_start = max(
            0.0,
            source_duration
            - SEGMENT_DURATION_SECONDS,
        )

        # Slightly move the training window on every epoch.
        jitter = float(
            np.random.uniform(
                -0.35,
                0.35,
            )
        )

        return float(
            np.clip(
                base_start + jitter,
                0.0,
                maximum_start,
            )
        )

    def _load_audio_segment(
        self,
        row: dict,
    ) -> np.ndarray:
        audio_path = (
            PROJECT_ROOT
            / row["file_path"]
        )

        start_time = self._choose_start_time(
            row
        )

        audio, _ = librosa.load(
            audio_path,
            sr=TARGET_SAMPLE_RATE,
            mono=True,
            offset=start_time,
            duration=SEGMENT_DURATION_SECONDS,
        )

        if len(audio) < EXPECTED_SAMPLES:
            audio = np.pad(
                audio,
                (
                    0,
                    EXPECTED_SAMPLES
                    - len(audio),
                ),
            )

        if len(audio) > EXPECTED_SAMPLES:
            audio = audio[
                :EXPECTED_SAMPLES
            ]

        audio = audio.astype(
            np.float32
        )

        peak = float(
            np.max(np.abs(audio))
        )

        if peak > 0:
            audio = audio / peak

        if self.augment:
            audio = self._augment_audio(
                audio
            )

        return audio.astype(
            np.float32
        )

    def _augment_audio(
        self,
        audio: np.ndarray,
    ) -> np.ndarray:
        augmented = audio.copy()

        # Add quiet noise to improve robustness to
        # source-separation residue and recording noise.
        if np.random.random() < 0.50:
            signal_rms = float(
                np.sqrt(
                    np.mean(
                        augmented ** 2
                    )
                    + 1e-8
                )
            )

            signal_to_noise_db = float(
                np.random.uniform(
                    25.0,
                    40.0,
                )
            )

            noise_rms = (
                signal_rms
                / (
                    10
                    ** (
                        signal_to_noise_db
                        / 20
                    )
                )
            )

            noise = np.random.normal(
                loc=0.0,
                scale=noise_rms,
                size=augmented.shape,
            ).astype(np.float32)

            augmented = augmented + noise

        return np.clip(
            augmented,
            -1.0,
            1.0,
        )

    def _create_log_mel(
        self,
        audio: np.ndarray,
    ) -> np.ndarray:
        mel_spectrogram = (
            librosa.feature.melspectrogram(
                y=audio,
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

        log_mel = log_mel.astype(
            np.float32
        )

        if self.augment:
            log_mel = (
                self._apply_spec_augment(
                    log_mel
                )
            )

        return log_mel

    def _apply_spec_augment(
        self,
        log_mel: np.ndarray,
    ) -> np.ndarray:
        augmented = log_mel.copy()

        frequency_bins = (
            augmented.shape[0]
        )

        time_frames = (
            augmented.shape[1]
        )

        # Hide a small frequency region.
        if np.random.random() < 0.75:
            mask_width = int(
                np.random.randint(
                    1,
                    9,
                )
            )

            mask_start = int(
                np.random.randint(
                    0,
                    max(
                        1,
                        frequency_bins
                        - mask_width,
                    ),
                )
            )

            augmented[
                mask_start:
                mask_start + mask_width,
                :,
            ] = 0.0

        # Hide a short time region.
        if np.random.random() < 0.75:
            mask_width = int(
                np.random.randint(
                    1,
                    21,
                )
            )

            mask_start = int(
                np.random.randint(
                    0,
                    max(
                        1,
                        time_frames
                        - mask_width,
                    ),
                )
            )

            augmented[
                :,
                mask_start:
                mask_start + mask_width,
            ] = 0.0

        return augmented.astype(
            np.float32
        )

    def __getitem__(
        self,
        index: int,
    ) -> dict:
        row = self.rows[index]

        audio = self._load_audio_segment(
            row
        )

        log_mel = self._create_log_mel(
            audio
        )

        spectrogram_tensor = (
            torch.from_numpy(
                log_mel
            ).unsqueeze(0)
        )

        label_name = row[
            "technique"
        ]

        label_index = (
            LABEL_TO_INDEX[
                label_name
            ]
        )

        return {
            "spectrogram": (
                spectrogram_tensor
            ),
            "label": torch.tensor(
                label_index,
                dtype=torch.long,
            ),
            "label_name": label_name,
            "segment_id": row[
                "segment_id"
            ],
            "singer_id": row[
                "singer_id"
            ],
        }


def main() -> None:
    dataset = VocalSetDataset(
        TRAIN_MANIFEST,
        augment=True,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    batch = next(
        iter(data_loader)
    )

    print(
        f"Dataset segments: "
        f"{len(dataset)}"
    )

    print(
        f"Augmentation enabled: "
        f"{dataset.augment}"
    )

    print(
        f"Spectrogram batch shape: "
        f"{batch['spectrogram'].shape}"
    )

    print(
        f"Label batch shape: "
        f"{batch['label'].shape}"
    )

    print(
        f"Data type: "
        f"{batch['spectrogram'].dtype}"
    )

    print(
        f"Minimum value: "
        f"{batch['spectrogram'].min().item():.3f}"
    )

    print(
        f"Maximum value: "
        f"{batch['spectrogram'].max().item():.3f}"
    )

    print("\nBatch samples:")

    for index in range(
        len(batch["label"])
    ):
        label_index = int(
            batch["label"][index]
        )

        print(
            f"{batch['segment_id'][index]} | "
            f"{batch['singer_id'][index]} | "
            f"{INDEX_TO_LABEL[label_index]}"
        )


if __name__ == "__main__":
    main()