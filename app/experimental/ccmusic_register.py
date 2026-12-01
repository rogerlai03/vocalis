"""Experimental CCMUSIC chest/falsetto data and frozen-encoder model."""

from __future__ import annotations

import csv
from pathlib import Path
import random
from typing import Any

import librosa
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from app.multidataset_technique_dataset import (
    EXPECTED_SAMPLES,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    TARGET_SAMPLE_RATE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABEL_ORDER = ("chest", "falsetto")
FALSETTO_TARGET_INDEX = 1


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def exclude_duplicate_copies(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Keep one deterministic representative for every decoded PCM hash."""

    kept: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda item: (item["pcm_sha256"], item["source_id"])):
        digest = row["pcm_sha256"]
        if digest in seen:
            excluded.append(row)
        else:
            seen.add(digest)
            kept.append(row)
    return sorted(kept, key=lambda item: item["source_id"]), excluded


def deterministic_diagnostic_split(
    rows: list[dict[str, str]],
    validation_fraction: float = 0.20,
    seed: int = 20260715,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Stratify by register and gender; this is not singer-independent."""

    strata: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        strata.setdefault((row["register_label"], row["gender"]), []).append(row)

    train: list[dict[str, str]] = []
    validation: list[dict[str, str]] = []
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda item: item["source_id"])
        random.Random(f"{seed}:{key[0]}:{key[1]}").shuffle(items)
        count = max(1, min(len(items) - 1, round(len(items) * validation_fraction)))
        validation.extend(items[:count])
        train.extend(items[count:])

    train = sorted(train, key=lambda item: item["source_id"])
    validation = sorted(validation, key=lambda item: item["source_id"])
    train_hashes = {row["pcm_sha256"] for row in train}
    validation_hashes = {row["pcm_sha256"] for row in validation}
    if train_hashes & validation_hashes:
        raise ValueError("Duplicate PCM hashes cross diagnostic splits.")
    return train, validation


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_log_mel(audio: np.ndarray) -> torch.Tensor:
    audio = np.pad(audio, (0, max(0, EXPECTED_SAMPLES - len(audio))))[:EXPECTED_SAMPLES]
    audio = audio.astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio /= peak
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
    deviation = float(np.std(log_mel))
    if deviation > 0:
        log_mel = (log_mel - float(np.mean(log_mel))) / deviation
    return torch.from_numpy(log_mel.astype(np.float32)).unsqueeze(0)


class CCMusicRegisterDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        audio, _ = librosa.load(
            resolve_path(row["audio_path"]),
            sr=TARGET_SAMPLE_RATE,
            mono=True,
        )
        target = 1.0 if row["register_label"] == "falsetto" else 0.0
        return {
            "spectrogram": create_log_mel(audio),
            "target": torch.tensor(target, dtype=torch.float32),
            "source_id": row["source_id"],
            "true_label": row["register_label"],
            "original_label": row["original_label"],
            "gender": row["gender"],
            "duration_s": float(row["duration_s"]),
            "original_sample_rate": int(row["sample_rate_hz"]),
            "pcm_sha256": row["pcm_sha256"],
        }


class FrozenEncoderRegisterClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from app.vocal_cnn import VocalTechniqueCNN

        self.features = VocalTechniqueCNN(number_of_classes=9).features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.30),
            nn.Linear(128, 1),
        )

    def freeze_encoder(self) -> None:
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        self.features.eval()

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        features = self.features(spectrogram)
        return self.classifier(features).squeeze(-1)


def load_multidataset_encoder(
    model: FrozenEncoderRegisterClassifier,
    checkpoint_path: Path,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    feature_state = {
        key.removeprefix("features."): value
        for key, value in state.items()
        if key.startswith("features.")
    }
    model.features.load_state_dict(feature_state, strict=True)
    model.freeze_encoder()


def load_register_checkpoint(
    checkpoint_path: Path,
    device: torch.device | str = "cpu",
) -> tuple[FrozenEncoderRegisterClassifier, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if tuple(checkpoint.get("label_order", ())) != LABEL_ORDER:
        raise ValueError("Unexpected register checkpoint label order.")
    model = FrozenEncoderRegisterClassifier().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if checkpoint.get("frozen_encoder"):
        model.freeze_encoder()
    model.eval()
    return model, checkpoint


def probabilities_from_logits(logits: torch.Tensor) -> torch.Tensor:
    falsetto = torch.sigmoid(logits)
    return torch.stack((1.0 - falsetto, falsetto), dim=-1)
