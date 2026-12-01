"""PyTorch dataset for partially labelled VocalSet + GTSinger segments."""

from __future__ import annotations

import csv
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from app.technique_taxonomy import encode_partial_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_SAMPLE_RATE = 22050
SEGMENT_DURATION_SECONDS = 3.0
EXPECTED_SAMPLES = int(TARGET_SAMPLE_RATE * SEGMENT_DURATION_SECONDS)
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128


def split_labels(value: str) -> list[str]:
    return [label for label in value.split("|") if label]


class MultiDatasetTechniqueDataset(Dataset):
    def __init__(self, manifest_path: Path, augment: bool = False) -> None:
        self.manifest_path = manifest_path
        self.augment = augment
        with manifest_path.open("r", encoding="utf-8") as file:
            self.rows = list(csv.DictReader(file))

        missing = [row["file_path"] for row in self.rows if not self._path(row).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} training segments reference missing audio. "
                f"First missing file: {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _path(row: dict[str, str]) -> Path:
        path = Path(row["file_path"])
        return path if path.is_absolute() else PROJECT_ROOT / path

    def _start_time(self, row: dict[str, str]) -> float:
        start = float(row["start_time_s"])
        if not self.augment:
            return start

        maximum_start = max(
            0.0,
            float(row["source_duration_s"]) - SEGMENT_DURATION_SECONDS,
        )
        return float(np.clip(start + np.random.uniform(-0.25, 0.25), 0, maximum_start))

    def _load_audio(self, row: dict[str, str]) -> np.ndarray:
        audio, _ = librosa.load(
            self._path(row),
            sr=TARGET_SAMPLE_RATE,
            mono=True,
            offset=self._start_time(row),
            duration=SEGMENT_DURATION_SECONDS,
        )
        audio = np.pad(audio, (0, max(0, EXPECTED_SAMPLES - len(audio))))[:EXPECTED_SAMPLES]
        audio = audio.astype(np.float32)

        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio /= peak

        if self.augment and np.random.random() < 0.5:
            rms = float(np.sqrt(np.mean(audio**2) + 1e-8))
            snr_db = float(np.random.uniform(25.0, 40.0))
            noise = np.random.normal(
                0.0,
                rms / (10 ** (snr_db / 20)),
                audio.shape,
            ).astype(np.float32)
            audio = np.clip(audio + noise, -1.0, 1.0)

        return audio

    def _log_mel(self, audio: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=TARGET_SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=60,
            fmax=10000,
            power=2.0,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        standard_deviation = float(np.std(log_mel))
        if standard_deviation > 0:
            log_mel = (log_mel - float(np.mean(log_mel))) / standard_deviation

        if self.augment:
            if np.random.random() < 0.75:
                width = int(np.random.randint(1, 9))
                start = int(np.random.randint(0, max(1, log_mel.shape[0] - width)))
                log_mel[start : start + width, :] = 0
            if np.random.random() < 0.75:
                width = int(np.random.randint(1, 21))
                start = int(np.random.randint(0, max(1, log_mel.shape[1] - width)))
                log_mel[:, start : start + width] = 0

        return log_mel.astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        targets, known_mask = encode_partial_labels(
            split_labels(row["positive_labels"]),
            split_labels(row["known_labels"]),
        )
        return {
            "spectrogram": torch.from_numpy(self._log_mel(self._load_audio(row))).unsqueeze(0),
            "targets": torch.tensor(targets, dtype=torch.float32),
            "known_mask": torch.tensor(known_mask, dtype=torch.float32),
            "segment_id": row["segment_id"],
            "dataset": row["dataset"],
            "singer_id": row["singer_id"],
        }

