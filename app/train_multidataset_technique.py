"""Train a multi-label technique model on VocalSet and English GTSinger."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from app.multidataset_technique_dataset import MultiDatasetTechniqueDataset, split_labels
from app.technique_taxonomy import LABEL_TO_INDEX, TECHNIQUE_LABELS, encode_partial_labels
from app.vocal_cnn import VocalTechniqueCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIRECTORY = PROJECT_ROOT / "data" / "manifests" / "multidataset"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "models" / "checkpoints" / "vocal_multidataset_best.pt"
)
DEFAULT_VOCALSET_CHECKPOINT = (
    PROJECT_ROOT / "models" / "checkpoints" / "vocal_cnn_augmented_best.pt"
)

LEGACY_LABEL_ALIASES = {
    "straight": "straight_tone",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known_mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=pos_weight,
    )
    denominator = known_mask.sum().clamp_min(1.0)
    return (losses * known_mask).sum() / denominator


def calculate_pos_weights(manifest_path: Path) -> torch.Tensor:
    positives = torch.zeros(len(TECHNIQUE_LABELS), dtype=torch.float64)
    known = torch.zeros(len(TECHNIQUE_LABELS), dtype=torch.float64)

    with manifest_path.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            target_values, mask_values = encode_partial_labels(
                split_labels(row["positive_labels"]),
                split_labels(row["known_labels"]),
            )
            positives += torch.tensor(target_values, dtype=torch.float64)
            known += torch.tensor(mask_values, dtype=torch.float64)

    negatives = known - positives
    weights = negatives / positives.clamp_min(1.0)
    return weights.clamp(0.25, 12.0).float()


def balanced_dataset_sampler(dataset: MultiDatasetTechniqueDataset) -> WeightedRandomSampler:
    counts = Counter(row["dataset"] for row in dataset.rows)
    weights = [1.0 / counts[row["dataset"]] for row in dataset.rows]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def initialize_from_vocalset_checkpoint(
    model: VocalTechniqueCNN,
    checkpoint_path: Path,
) -> None:
    """Reuse the trained VocalSet encoder and overlapping classifier rows."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Initial VocalSet checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = checkpoint["model_state_dict"]
    destination_state = model.state_dict()

    for key, value in source_state.items():
        if key.startswith("features.") and key in destination_state:
            if destination_state[key].shape == value.shape:
                destination_state[key] = value

    source_labels = checkpoint.get("label_to_index", {})
    source_weight = source_state.get("classifier.2.weight")
    source_bias = source_state.get("classifier.2.bias")
    if source_weight is not None and source_bias is not None:
        for source_label, source_index in source_labels.items():
            destination_label = LEGACY_LABEL_ALIASES.get(source_label, source_label)
            destination_index = LABEL_TO_INDEX.get(destination_label)
            if destination_index is None:
                continue
            destination_state["classifier.2.weight"][destination_index] = source_weight[
                int(source_index)
            ]
            destination_state["classifier.2.bias"][destination_index] = source_bias[
                int(source_index)
            ]

    model.load_state_dict(destination_state)


def metrics_from_tensors(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    known_mask: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[float, dict[str, float]]:
    predictions = probabilities >= threshold
    actual = targets >= 0.5
    known = known_mask >= 0.5
    per_class: dict[str, float] = {}

    for index, label in enumerate(TECHNIQUE_LABELS):
        class_known = known[:, index]
        predicted = predictions[:, index][class_known]
        expected = actual[:, index][class_known]
        if expected.numel() == 0 or int(expected.sum()) == 0:
            continue

        true_positive = int((predicted & expected).sum())
        false_positive = int((predicted & ~expected).sum())
        false_negative = int((~predicted & expected).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        per_class[label] = (2 * true_positive / denominator) if denominator else 0.0

    macro_f1 = sum(per_class.values()) / len(per_class) if per_class else 0.0
    return macro_f1, per_class


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    max_batches: int | None = None,
    phase_name: str = "epoch",
) -> tuple[float, float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_probabilities: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    processed_batches = 0

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        spectrograms = batch["spectrogram"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        known_mask = batch["known_mask"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(spectrograms)
            loss = masked_bce_loss(logits, targets, known_mask, pos_weight)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item())
        all_probabilities.append(torch.sigmoid(logits.detach()).cpu())
        all_targets.append(targets.detach().cpu())
        all_masks.append(known_mask.detach().cpu())
        processed_batches += 1

        if processed_batches % 25 == 0:
            maximum = min(len(loader), max_batches) if max_batches else len(loader)
            print(f"  {phase_name}: batch {processed_batches}/{maximum}", flush=True)

    if processed_batches == 0:
        raise RuntimeError("No batches were processed.")

    probabilities = torch.cat(all_probabilities)
    targets = torch.cat(all_targets)
    masks = torch.cat(all_masks)
    macro_f1, per_class = metrics_from_tensors(probabilities, targets, masks)
    return total_loss / processed_batches, macro_f1, per_class


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the VocalSet + English GTSinger multi-label classifier."
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=DEFAULT_VOCALSET_CHECKPOINT,
        help="VocalSet checkpoint used to initialize the shared encoder.",
    )
    parser.add_argument(
        "--no-pretrained-initialization",
        action="store_true",
        help="Train all weights from random initialization.",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-validation-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    arguments = parser.parse_args()

    set_seed(arguments.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_manifest = MANIFEST_DIRECTORY / "techniques_train.csv"
    validation_manifest = MANIFEST_DIRECTORY / "techniques_validation.csv"

    train_dataset = MultiDatasetTechniqueDataset(train_manifest, augment=True)
    validation_dataset = MultiDatasetTechniqueDataset(validation_manifest, augment=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=arguments.batch_size,
        sampler=balanced_dataset_sampler(train_dataset),
        num_workers=arguments.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=arguments.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = VocalTechniqueCNN(number_of_classes=len(TECHNIQUE_LABELS)).to(device)
    if not arguments.no_pretrained_initialization:
        initialize_from_vocalset_checkpoint(model, arguments.initial_checkpoint.resolve())
        print(f"Initialized from: {arguments.initial_checkpoint.resolve()}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=0.0001,
    )
    pos_weight = calculate_pos_weights(train_manifest).to(device)
    checkpoint_path = arguments.checkpoint.resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_macro_f1 = -1.0

    print(f"Device: {device}")
    print(f"Train segments: {len(train_dataset)}")
    print(f"Validation segments: {len(validation_dataset)}")
    print("Positive weights:")
    for label, index in LABEL_TO_INDEX.items():
        print(f"  {label:<14}: {float(pos_weight[index]):.3f}")

    for epoch in range(1, arguments.epochs + 1):
        train_loss, train_f1, _ = run_epoch(
            model,
            train_loader,
            device,
            pos_weight,
            optimizer,
            arguments.max_train_batches,
            "train",
        )
        validation_loss, validation_f1, per_class = run_epoch(
            model,
            validation_loader,
            device,
            pos_weight,
            None,
            arguments.max_validation_batches,
            "validation",
        )
        print(
            f"Epoch {epoch:02d} | train loss {train_loss:.4f} F1 {train_f1:.3f} | "
            f"validation loss {validation_loss:.4f} F1 {validation_f1:.3f}"
        )
        print(
            "  " + " | ".join(f"{label} {score:.3f}" for label, score in per_class.items())
        )

        if validation_f1 > best_macro_f1:
            best_macro_f1 = validation_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_macro_f1": validation_f1,
                    "label_to_index": LABEL_TO_INDEX,
                    "output_activation": "sigmoid",
                    "loss": "masked_binary_cross_entropy",
                    "datasets": ["VocalSet", "GTSinger-English"],
                    "initial_checkpoint": (
                        None
                        if arguments.no_pretrained_initialization
                        else arguments.initial_checkpoint.name
                    ),
                    "seed": arguments.seed,
                },
                checkpoint_path,
            )
            print(f"Saved: {checkpoint_path}")

    print(f"Best validation Macro-F1: {best_macro_f1:.3f}")


if __name__ == "__main__":
    main()
