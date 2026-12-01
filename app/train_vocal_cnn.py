import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from app.vocal_cnn import VocalTechniqueCNN
from app.vocalset_dataset import (
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    VocalSetDataset,
)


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

CHECKPOINT_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
)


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
    number_of_classes = len(LABEL_TO_INDEX)

    weights = []

    for label_name in LABEL_TO_INDEX:
        class_count = counts[label_name]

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
    total_correct = confusion_matrix.diag().sum().item()
    total_samples = confusion_matrix.sum().item()

    accuracy = (
        total_correct / total_samples
        if total_samples > 0
        else 0.0
    )

    class_f1_scores = []

    for class_index in range(
        confusion_matrix.shape[0]
    ):
        true_positive = confusion_matrix[
            class_index,
            class_index,
        ].item()

        false_positive = (
            confusion_matrix[:, class_index].sum().item()
            - true_positive
        )

        false_negative = (
            confusion_matrix[class_index, :].sum().item()
            - true_positive
        )

        precision_denominator = (
            true_positive + false_positive
        )

        recall_denominator = (
            true_positive + false_negative
        )

        precision = (
            true_positive / precision_denominator
            if precision_denominator > 0
            else 0.0
        )

        recall = (
            true_positive / recall_denominator
            if recall_denominator > 0
            else 0.0
        )

        f1_denominator = precision + recall

        f1_score = (
            2 * precision * recall / f1_denominator
            if f1_denominator > 0
            else 0.0
        )

        class_f1_scores.append(f1_score)

    macro_f1 = sum(class_f1_scores) / len(
        class_f1_scores
    )

    return accuracy, macro_f1


def run_training_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None,
) -> tuple[float, float, float]:
    model.train()

    running_loss = 0.0
    processed_batches = 0

    confusion_matrix = torch.zeros(
        len(LABEL_TO_INDEX),
        len(LABEL_TO_INDEX),
        dtype=torch.long,
    )

    for batch_index, batch in enumerate(data_loader):
        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        spectrograms = batch[
            "spectrogram"
        ].to(device)

        labels = batch[
            "label"
        ].to(device)

        optimizer.zero_grad()

        logits = model(spectrograms)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        predictions = torch.argmax(
            logits,
            dim=1,
        )

        for actual, predicted in zip(
            labels.cpu(),
            predictions.cpu(),
        ):
            confusion_matrix[
                actual,
                predicted,
            ] += 1

        running_loss += loss.item()
        processed_batches += 1

        if (batch_index + 1) % 10 == 0:
            print(
                f"  Training batch "
                f"{batch_index + 1}"
            )

    average_loss = (
        running_loss / processed_batches
    )

    accuracy, macro_f1 = calculate_metrics(
        confusion_matrix
    )

    return (
        average_loss,
        accuracy,
        macro_f1,
    )


def run_validation_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None,
) -> tuple[float, float, float]:
    model.eval()

    running_loss = 0.0
    processed_batches = 0

    confusion_matrix = torch.zeros(
        len(LABEL_TO_INDEX),
        len(LABEL_TO_INDEX),
        dtype=torch.long,
    )

    with torch.no_grad():
        for batch_index, batch in enumerate(data_loader):
            if (
                max_batches is not None
                and batch_index >= max_batches
            ):
                break

            spectrograms = batch[
                "spectrogram"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)

            logits = model(spectrograms)
            loss = criterion(logits, labels)

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            for actual, predicted in zip(
                labels.cpu(),
                predictions.cpu(),
            ):
                confusion_matrix[
                    actual,
                    predicted,
                ] += 1

            running_loss += loss.item()
            processed_batches += 1

    average_loss = (
        running_loss / processed_batches
    )

    accuracy, macro_f1 = calculate_metrics(
        confusion_matrix
    )

    return (
        average_loss,
        accuracy,
        macro_f1,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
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

    arguments = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    train_dataset = VocalSetDataset(
    TRAIN_MANIFEST,
    augment=True,
)

    validation_dataset = VocalSetDataset(
    VALIDATION_MANIFEST,
    augment=False,
)

    train_loader = DataLoader(
        train_dataset,
        batch_size=arguments.batch_size,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = VocalTechniqueCNN(
        number_of_classes=len(
            LABEL_TO_INDEX
        )
    ).to(device)

    class_weights = calculate_class_weights(
        TRAIN_MANIFEST
    ).to(device)

    print("Class weights:")

    for label_name, label_index in (
        LABEL_TO_INDEX.items()
    ):
        print(
            f"  {label_name:<12}: "
            f"{class_weights[label_index].item():.3f}"
        )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    CHECKPOINT_DIRECTORY.mkdir(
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

        train_loss, train_accuracy, train_f1 = (
            run_training_epoch(
                model=model,
                data_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                max_batches=(
                    arguments.max_train_batches
                ),
            )
        )

        (
            validation_loss,
            validation_accuracy,
            validation_f1,
        ) = run_validation_epoch(
            model=model,
            data_loader=validation_loader,
            criterion=criterion,
            device=device,
            max_batches=(
                arguments.max_validation_batches
            ),
        )

        print(
            f"Train loss: {train_loss:.4f} | "
            f"Accuracy: {train_accuracy:.3f} | "
            f"Macro-F1: {train_f1:.3f}"
        )

        print(
            f"Validation loss: "
            f"{validation_loss:.4f} | "
            f"Accuracy: "
            f"{validation_accuracy:.3f} | "
            f"Macro-F1: "
            f"{validation_f1:.3f}"
        )

        if validation_f1 > best_validation_f1:
            best_validation_f1 = validation_f1

            checkpoint_path = (
                CHECKPOINT_DIRECTORY
                / "vocal_cnn_augmented_best.pt"
            )

            torch.save(
                {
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
                    "label_to_index": (
                        LABEL_TO_INDEX
                    ),
                },
                checkpoint_path,
            )

            print(
                f"Saved best checkpoint: "
                f"{checkpoint_path}"
            )

    print(
        f"\nBest validation Macro-F1: "
        f"{best_validation_f1:.3f}"
    )


if __name__ == "__main__":
    main()