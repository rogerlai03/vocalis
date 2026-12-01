from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app.vocal_cnn import VocalTechniqueCNN
from app.vocalset_dataset import LABEL_TO_INDEX, VocalSetDataset
from app.vocalset_local_dataset import VocalSetLocalFocusDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "segments"
    / "vocalset_train_segments.csv"
)

VALIDATION_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "segments"
    / "vocalset_validation_segments.csv"
)

SOURCE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "vocal_cnn_augmented_best.pt"
)

OUTPUT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "vocal_cnn_local_focus_best.pt"
)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_class_weights(
    manifest_path: Path,
) -> torch.Tensor:
    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))

    counts = Counter(
        row["technique"]
        for row in rows
    )

    total_samples = len(rows)
    number_of_classes = len(
        LABEL_TO_INDEX
    )

    weights: list[float] = []

    for label_name in LABEL_TO_INDEX:
        class_count = counts[
            label_name
        ]

        if class_count <= 0:
            raise ValueError(
                "No training samples found "
                f"for class: {label_name}"
            )

        weight = (
            total_samples
            / (
                number_of_classes
                * class_count
            )
        )

        weights.append(weight)

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


def calculate_metrics(
    confusion_matrix: torch.Tensor,
) -> tuple[float, float]:
    total_correct = (
        confusion_matrix
        .diag()
        .sum()
        .item()
    )

    total_samples = (
        confusion_matrix
        .sum()
        .item()
    )

    accuracy = (
        total_correct / total_samples
        if total_samples > 0
        else 0.0
    )

    class_f1_scores: list[float] = []

    for class_index in range(
        confusion_matrix.shape[0]
    ):
        true_positive = confusion_matrix[
            class_index,
            class_index,
        ].item()

        false_positive = (
            confusion_matrix[
                :,
                class_index,
            ].sum().item()
            - true_positive
        )

        false_negative = (
            confusion_matrix[
                class_index,
                :,
            ].sum().item()
            - true_positive
        )

        precision_denominator = (
            true_positive
            + false_positive
        )

        recall_denominator = (
            true_positive
            + false_negative
        )

        precision = (
            true_positive
            / precision_denominator
            if precision_denominator > 0
            else 0.0
        )

        recall = (
            true_positive
            / recall_denominator
            if recall_denominator > 0
            else 0.0
        )

        f1_score = (
            2.0
            * precision
            * recall
            / (
                precision
                + recall
            )
            if precision + recall > 0
            else 0.0
        )

        class_f1_scores.append(
            f1_score
        )

    macro_f1 = (
        sum(class_f1_scores)
        / len(class_f1_scores)
    )

    return accuracy, macro_f1


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: (
        torch.optim.Optimizer
        | None
    ),
    max_batches: int | None,
) -> tuple[float, float, float]:
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    processed_batches = 0

    confusion_matrix = torch.zeros(
        len(LABEL_TO_INDEX),
        len(LABEL_TO_INDEX),
        dtype=torch.long,
    )

    for batch_index, batch in enumerate(
        data_loader
    ):
        if (
            max_batches is not None
            and batch_index
            >= max_batches
        ):
            break

        spectrograms = batch[
            "spectrogram"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(
            training
        ):
            logits = model(
                spectrograms
            )

            loss = criterion(
                logits,
                labels,
            )

            if training:
                loss.backward()
                optimizer.step()

        predictions = torch.argmax(
            logits,
            dim=1,
        )

        for actual, predicted in zip(
            labels.detach().cpu(),
            predictions.detach().cpu(),
        ):
            confusion_matrix[
                int(actual),
                int(predicted),
            ] += 1

        running_loss += float(
            loss.item()
        )

        processed_batches += 1

        if (
            training
            and (
                batch_index + 1
            ) % 10 == 0
        ):
            print(
                "  Training batch "
                f"{batch_index + 1}"
            )

    if processed_batches == 0:
        raise RuntimeError(
            "No batches were processed."
        )

    average_loss = (
        running_loss
        / processed_batches
    )

    accuracy, macro_f1 = (
        calculate_metrics(
            confusion_matrix
        )
    )

    return (
        average_loss,
        accuracy,
        macro_f1,
    )


def load_source_checkpoint(
    model: VocalTechniqueCNN,
    device: torch.device,
) -> dict:
    if not SOURCE_CHECKPOINT.exists():
        raise FileNotFoundError(
            "Source checkpoint not found: "
            f"{SOURCE_CHECKPOINT}"
        )

    checkpoint = torch.load(
        SOURCE_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune the vocal-technique "
            "CNN using local-focus augmentation."
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-validation-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--focus-probability",
        type=float,
        default=0.75,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    arguments = parser.parse_args()

    set_random_seed(
        arguments.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    print(
        "Source checkpoint: "
        f"{SOURCE_CHECKPOINT.name}"
    )

    print(
        "Output checkpoint: "
        f"{OUTPUT_CHECKPOINT.name}"
    )

    train_dataset = (
        VocalSetLocalFocusDataset(
            manifest_path=(
                TRAIN_MANIFEST
            ),
            augment=True,
            local_focus_probability=(
                arguments
                .focus_probability
            ),
            minimum_focus_duration_s=0.40,
            maximum_focus_duration_s=1.20,
            minimum_outside_gain=0.05,
            maximum_outside_gain=0.25,
        )
    )

    validation_dataset = (
        VocalSetDataset(
            manifest_path=(
                VALIDATION_MANIFEST
            ),
            augment=False,
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=(
            arguments.batch_size
        ),
        shuffle=True,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=(
            arguments.batch_size
        ),
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    model = VocalTechniqueCNN(
        number_of_classes=len(
            LABEL_TO_INDEX
        )
    ).to(device)

    source_checkpoint = (
        load_source_checkpoint(
            model=model,
            device=device,
        )
    )

    source_epoch = (
        source_checkpoint.get(
            "epoch",
            "unknown",
        )
    )

    source_validation_f1 = (
        source_checkpoint.get(
            "validation_macro_f1",
            "unknown",
        )
    )

    print(
        "Loaded source checkpoint "
        "from epoch "
        f"{source_epoch}"
    )

    print(
        "Source validation Macro-F1: "
        f"{source_validation_f1}"
    )

    class_weights = (
        calculate_class_weights(
            TRAIN_MANIFEST
        ).to(device)
    )

    print(
        "\nClass weights:"
    )

    for label_name, label_index in (
        LABEL_TO_INDEX.items()
    ):
        weight_value = float(
            class_weights[
                label_index
            ].item()
        )

        print(
            f"  {label_name:<12}: "
            f"{weight_value:.3f}"
        )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=0.0001,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=1,
        )
    )

    OUTPUT_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_validation_f1 = -1.0

    for epoch in range(
        1,
        arguments.epochs + 1,
    ):
        print(
            f"\nEpoch {epoch}/"
            f"{arguments.epochs}"
        )

        (
            train_loss,
            train_accuracy,
            train_f1,
        ) = run_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            max_batches=(
                arguments
                .max_train_batches
            ),
        )

        (
            validation_loss,
            validation_accuracy,
            validation_f1,
        ) = run_epoch(
            model=model,
            data_loader=validation_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            max_batches=(
                arguments
                .max_validation_batches
            ),
        )

        scheduler.step(
            validation_f1
        )

        current_learning_rate = float(
            optimizer.param_groups[0][
                "lr"
            ]
        )

        print(
            "Train loss: "
            f"{train_loss:.4f} | "
            "Accuracy: "
            f"{train_accuracy:.3f} | "
            "Macro-F1: "
            f"{train_f1:.3f}"
        )

        print(
            "Validation loss: "
            f"{validation_loss:.4f} | "
            "Accuracy: "
            f"{validation_accuracy:.3f} | "
            "Macro-F1: "
            f"{validation_f1:.3f}"
        )

        print(
            "Learning rate: "
            f"{current_learning_rate:.7f}"
        )

        if (
            validation_f1
            > best_validation_f1
        ):
            best_validation_f1 = (
                validation_f1
            )

            checkpoint_data = {
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "epoch": epoch,
                "validation_macro_f1": (
                    validation_f1
                ),
                "validation_accuracy": (
                    validation_accuracy
                ),
                "label_to_index": (
                    LABEL_TO_INDEX
                ),
                "training_strategy": (
                    "local_focus_fine_tuning"
                ),
                "source_checkpoint": (
                    SOURCE_CHECKPOINT.name
                ),
                "focus_probability": (
                    arguments
                    .focus_probability
                ),
                "minimum_focus_duration_s": (
                    0.40
                ),
                "maximum_focus_duration_s": (
                    1.20
                ),
                "learning_rate": (
                    arguments
                    .learning_rate
                ),
                "seed": arguments.seed,
            }

            torch.save(
                checkpoint_data,
                OUTPUT_CHECKPOINT,
            )

            print(
                "Saved best local-focus "
                "checkpoint: "
                f"{OUTPUT_CHECKPOINT}"
            )

    print(
        "\nBest validation Macro-F1: "
        f"{best_validation_f1:.3f}"
    )


if __name__ == "__main__":
    main()