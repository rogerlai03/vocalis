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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "vocal_classifier"
    / "ensemble_validation_results.json"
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


def calculate_metrics(
    confusion_matrix: torch.Tensor,
) -> tuple[float, float, dict]:
    total_correct = int(
        confusion_matrix.diag().sum().item()
    )

    total_samples = int(
        confusion_matrix.sum().item()
    )

    accuracy = (
        total_correct / total_samples
        if total_samples > 0
        else 0.0
    )

    class_results = {}
    f1_scores = []

    for class_index in range(len(LABEL_TO_INDEX)):
        label_name = INDEX_TO_LABEL[class_index]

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

        precision = (
            true_positive
            / (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0.0
        )

        recall = (
            true_positive
            / (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0.0
        )

        f1_score = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        f1_scores.append(f1_score)

        class_results[label_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
            "support": support,
        }

    macro_f1 = sum(f1_scores) / len(f1_scores)

    return accuracy, macro_f1, class_results


def evaluate_weight(
    baseline_probabilities: torch.Tensor,
    augmented_probabilities: torch.Tensor,
    labels: torch.Tensor,
    baseline_weight: float,
) -> dict:
    augmented_weight = 1.0 - baseline_weight

    combined_probabilities = (
        baseline_weight * baseline_probabilities
        + augmented_weight * augmented_probabilities
    )

    predictions = torch.argmax(
        combined_probabilities,
        dim=1,
    )

    confusion_matrix = torch.zeros(
        len(LABEL_TO_INDEX),
        len(LABEL_TO_INDEX),
        dtype=torch.long,
    )

    for actual, predicted in zip(
        labels,
        predictions,
    ):
        confusion_matrix[
            int(actual.item()),
            int(predicted.item()),
        ] += 1

    accuracy, macro_f1, class_results = (
        calculate_metrics(confusion_matrix)
    )

    return {
        "baseline_weight": baseline_weight,
        "augmented_weight": augmented_weight,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "class_results": class_results,
        "confusion_matrix": confusion_matrix,
    }


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    dataset = VocalSetDataset(
        VALIDATION_MANIFEST,
        augment=False,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    baseline_model = load_model(
        BASELINE_CHECKPOINT,
        device,
    )

    augmented_model = load_model(
        AUGMENTED_CHECKPOINT,
        device,
    )

    all_baseline_probabilities = []
    all_augmented_probabilities = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            spectrograms = batch[
                "spectrogram"
            ].to(device)

            labels = batch["label"].cpu()

            baseline_logits = baseline_model(
                spectrograms
            )

            augmented_logits = augmented_model(
                spectrograms
            )

            baseline_probabilities = torch.softmax(
                baseline_logits,
                dim=1,
            ).cpu()

            augmented_probabilities = torch.softmax(
                augmented_logits,
                dim=1,
            ).cpu()

            all_baseline_probabilities.append(
                baseline_probabilities
            )

            all_augmented_probabilities.append(
                augmented_probabilities
            )

            all_labels.append(labels)

    baseline_probabilities = torch.cat(
        all_baseline_probabilities,
        dim=0,
    )

    augmented_probabilities = torch.cat(
        all_augmented_probabilities,
        dim=0,
    )

    labels = torch.cat(
        all_labels,
        dim=0,
    )

    results = []

    # Try different balances between both models.
    for baseline_weight_integer in range(11):
        baseline_weight = (
            baseline_weight_integer / 10
        )

        result = evaluate_weight(
            baseline_probabilities,
            augmented_probabilities,
            labels,
            baseline_weight,
        )

        results.append(result)

        print(
            f"Baseline: {baseline_weight:.1f} | "
            f"Augmented: {1.0 - baseline_weight:.1f} | "
            f"Accuracy: {result['accuracy']:.3f} | "
            f"Macro-F1: {result['macro_f1']:.3f}"
        )

    best_result = max(
        results,
        key=lambda result: result["macro_f1"],
    )

    print("\nBEST ENSEMBLE")

    print(
        f"Baseline weight: "
        f"{best_result['baseline_weight']:.1f}"
    )

    print(
        f"Augmented weight: "
        f"{best_result['augmented_weight']:.1f}"
    )

    print(
        f"Accuracy: "
        f"{best_result['accuracy']:.3f}"
    )

    print(
        f"Macro-F1: "
        f"{best_result['macro_f1']:.3f}"
    )

    print("\nPer-class results:")

    for label_name, metrics in (
        best_result["class_results"].items()
    ):
        print(
            f"{label_name:<12} | "
            f"Precision: {metrics['precision']:.3f} | "
            f"Recall: {metrics['recall']:.3f} | "
            f"F1: {metrics['f1_score']:.3f} | "
            f"Support: {metrics['support']}"
        )

    print(
        "\nConfusion matrix "
        "(rows=actual, columns=predicted):"
    )

    print(
        "             "
        + " ".join(
            f"{INDEX_TO_LABEL[index][:5]:>6}"
            for index in range(
                len(INDEX_TO_LABEL)
            )
        )
    )

    for row_index in range(
        len(INDEX_TO_LABEL)
    ):
        row_values = " ".join(
            f"{value:>6}"
            for value in best_result[
                "confusion_matrix"
            ][row_index].tolist()
        )

        print(
            f"{INDEX_TO_LABEL[row_index]:<12} "
            f"{row_values}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serializable_results = {
        "best_baseline_weight": (
            best_result["baseline_weight"]
        ),
        "best_augmented_weight": (
            best_result["augmented_weight"]
        ),
        "accuracy": round(
            best_result["accuracy"],
            4,
        ),
        "macro_f1": round(
            best_result["macro_f1"],
            4,
        ),
        "class_results": (
            best_result["class_results"]
        ),
        "confusion_matrix": (
            best_result[
                "confusion_matrix"
            ].tolist()
        ),
        "all_weight_results": [
            {
                "baseline_weight": result[
                    "baseline_weight"
                ],
                "augmented_weight": result[
                    "augmented_weight"
                ],
                "accuracy": round(
                    result["accuracy"],
                    4,
                ),
                "macro_f1": round(
                    result["macro_f1"],
                    4,
                ),
            }
            for result in results
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            serializable_results,
            indent=4,
        ),
        encoding="utf-8",
    )

    print(f"\nCreated: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()