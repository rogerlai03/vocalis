import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from app.vocal_cnn import VocalTechniqueCNN
from app.vocalset_dataset import (
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    VocalSetDataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALIDATION_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "segments"
    / "vocalset_validation_segments.csv"
)

CHECKPOINT_FILE = (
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

METRICS_FILE = (
    OUTPUT_DIRECTORY
    / "validation_metrics.json"
)

PREDICTIONS_FILE = (
    OUTPUT_DIRECTORY
    / "validation_predictions.csv"
)


def calculate_class_metrics(
    confusion_matrix: torch.Tensor,
) -> dict:
    results = {}

    for class_index in range(
        len(LABEL_TO_INDEX)
    ):
        label_name = INDEX_TO_LABEL[
            class_index
        ]

        true_positive = int(
            confusion_matrix[
                class_index,
                class_index,
            ].item()
        )

        false_positive = int(
            confusion_matrix[
                :,
                class_index,
            ].sum().item()
            - true_positive
        )

        false_negative = int(
            confusion_matrix[
                class_index,
                :,
            ].sum().item()
            - true_positive
        )

        support = int(
            confusion_matrix[
                class_index,
                :,
            ].sum().item()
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

        f1_denominator = (
            precision + recall
        )

        f1_score = (
            2
            * precision
            * recall
            / f1_denominator
            if f1_denominator > 0
            else 0.0
        )

        results[label_name] = {
            "precision": round(
                precision,
                4,
            ),
            "recall": round(
                recall,
                4,
            ),
            "f1_score": round(
                f1_score,
                4,
            ),
            "support": support,
            "true_positive": (
                true_positive
            ),
            "false_positive": (
                false_positive
            ),
            "false_negative": (
                false_negative
            ),
        }

    return results


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    dataset = VocalSetDataset(
        VALIDATION_MANIFEST
    )

    data_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False,
    )

    model = VocalTechniqueCNN(
        number_of_classes=len(
            LABEL_TO_INDEX
        )
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    confusion_matrix = torch.zeros(
        len(LABEL_TO_INDEX),
        len(LABEL_TO_INDEX),
        dtype=torch.long,
    )

    prediction_rows = []

    with torch.no_grad():
        for batch in data_loader:
            spectrograms = batch[
                "spectrogram"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)

            logits = model(
                spectrograms
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=1,
            )

            for index in range(
                len(labels)
            ):
                actual_index = int(
                    labels[index].item()
                )

                predicted_index = int(
                    predictions[
                        index
                    ].item()
                )

                confidence = float(
                    probabilities[
                        index,
                        predicted_index,
                    ].item()
                )

                confusion_matrix[
                    actual_index,
                    predicted_index,
                ] += 1

                prediction_rows.append(
                    {
                        "segment_id": (
                            batch[
                                "segment_id"
                            ][index]
                        ),
                        "singer_id": (
                            batch[
                                "singer_id"
                            ][index]
                        ),
                        "actual_label": (
                            INDEX_TO_LABEL[
                                actual_index
                            ]
                        ),
                        "predicted_label": (
                            INDEX_TO_LABEL[
                                predicted_index
                            ]
                        ),
                        "confidence": round(
                            confidence,
                            6,
                        ),
                        "correct": (
                            actual_index
                            == predicted_index
                        ),
                    }
                )

    correct_predictions = int(
        confusion_matrix.diag()
        .sum()
        .item()
    )

    total_predictions = int(
        confusion_matrix.sum()
        .item()
    )

    accuracy = (
        correct_predictions
        / total_predictions
    )

    class_metrics = (
        calculate_class_metrics(
            confusion_matrix
        )
    )

    macro_f1 = sum(
        metrics["f1_score"]
        for metrics
        in class_metrics.values()
    ) / len(class_metrics)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_data = {
        "checkpoint_epoch": (
            checkpoint["epoch"]
        ),
        "checkpoint_validation_macro_f1": (
            checkpoint[
                "validation_macro_f1"
            ]
        ),
        "validation_segments": (
            total_predictions
        ),
        "accuracy": round(
            accuracy,
            4,
        ),
        "macro_f1": round(
            macro_f1,
            4,
        ),
        "labels": [
            INDEX_TO_LABEL[index]
            for index in range(
                len(INDEX_TO_LABEL)
            )
        ],
        "confusion_matrix": (
            confusion_matrix.tolist()
        ),
        "class_metrics": (
            class_metrics
        ),
    }

    METRICS_FILE.write_text(
        json.dumps(
            output_data,
            indent=4,
        ),
        encoding="utf-8",
    )

    with PREDICTIONS_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "segment_id",
                "singer_id",
                "actual_label",
                "predicted_label",
                "confidence",
                "correct",
            ],
        )

        writer.writeheader()
        writer.writerows(
            prediction_rows
        )

    print(
        f"Checkpoint epoch: "
        f"{checkpoint['epoch']}"
    )

    print(
        f"Validation segments: "
        f"{total_predictions}"
    )

    print(
        f"Accuracy: "
        f"{accuracy:.3f}"
    )

    print(
        f"Macro-F1: "
        f"{macro_f1:.3f}"
    )

    print("\nPer-class results:")

    for label_name, metrics in (
        class_metrics.items()
    ):
        print(
            f"{label_name:<12} | "
            f"Precision: "
            f"{metrics['precision']:.3f} | "
            f"Recall: "
            f"{metrics['recall']:.3f} | "
            f"F1: "
            f"{metrics['f1_score']:.3f} | "
            f"Support: "
            f"{metrics['support']}"
        )

    print(
        "\nConfusion matrix"
        " (rows=actual, columns=predicted):"
    )

    label_header = "             " + " ".join(
        f"{INDEX_TO_LABEL[index][:5]:>6}"
        for index in range(
            len(INDEX_TO_LABEL)
        )
    )

    print(label_header)

    for row_index in range(
        len(INDEX_TO_LABEL)
    ):
        row_values = " ".join(
            f"{value:>6}"
            for value in confusion_matrix[
                row_index
            ].tolist()
        )

        print(
            f"{INDEX_TO_LABEL[row_index]:<12} "
            f"{row_values}"
        )

    print(f"\nCreated: {METRICS_FILE}")
    print(
        f"Created: "
        f"{PREDICTIONS_FILE}"
    )


if __name__ == "__main__":
    main()
