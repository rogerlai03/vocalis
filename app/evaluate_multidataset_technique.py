"""Calibrate and evaluate the VocalSet + GTSinger technique classifier."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from app.multidataset_technique_dataset import MultiDatasetTechniqueDataset
from app.technique_taxonomy import LABEL_TO_INDEX, TECHNIQUE_LABELS
from app.vocal_cnn import VocalTechniqueCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIRECTORY = PROJECT_ROOT / "data" / "manifests" / "multidataset"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "models" / "checkpoints" / "vocal_multidataset_best.pt"
)
DEFAULT_CALIBRATED_CHECKPOINT = (
    PROJECT_ROOT / "models" / "checkpoints" / "vocal_multidataset_calibrated.pt"
)
DEFAULT_REPORT = (
    PROJECT_ROOT / "data" / "evaluation" / "multidataset_technique_evaluation.json"
)


def collect_predictions(
    model: VocalTechniqueCNN,
    dataset: MultiDatasetTechniqueDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    probabilities: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    dataset_names: list[str] = []

    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            logits = model(batch["spectrogram"].to(device, non_blocking=True))
            probabilities.append(torch.sigmoid(logits).cpu())
            targets.append(batch["targets"].cpu())
            masks.append(batch["known_mask"].cpu())
            dataset_names.extend(str(value) for value in batch["dataset"])
            if batch_index % 25 == 0:
                print(f"  evaluated batch {batch_index}/{len(loader)}", flush=True)

    return {
        "probabilities": torch.cat(probabilities),
        "targets": torch.cat(targets),
        "known_mask": torch.cat(masks),
        "datasets": dataset_names,
    }


def binary_f1(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
) -> float:
    predicted = probabilities >= threshold
    expected = targets >= 0.5
    true_positive = int((predicted & expected).sum())
    false_positive = int((predicted & ~expected).sum())
    false_negative = int((~predicted & expected).sum())
    denominator = 2 * true_positive + false_positive + false_negative
    return (2 * true_positive / denominator) if denominator else 0.0


def calibrate_thresholds(results: dict[str, Any]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    candidates = [round(value / 100, 2) for value in range(10, 91, 2)]

    for label, index in LABEL_TO_INDEX.items():
        known = results["known_mask"][:, index] >= 0.5
        probabilities = results["probabilities"][:, index][known]
        targets = results["targets"][:, index][known]
        if len(targets) == 0 or int((targets >= 0.5).sum()) == 0:
            thresholds[label] = 0.5
            continue
        thresholds[label] = max(
            candidates,
            key=lambda threshold: binary_f1(probabilities, targets, threshold),
        )
    return thresholds


def calibrate_precision_thresholds(
    results: dict[str, Any],
    target_precision: float = 0.65,
) -> dict[str, float]:
    """Choose conservative display thresholds using validation data only."""
    thresholds: dict[str, float] = {}
    candidates = [round(value / 100, 2) for value in range(10, 97, 2)]

    for label, index in LABEL_TO_INDEX.items():
        known = results["known_mask"][:, index] >= 0.5
        probabilities = results["probabilities"][:, index][known]
        expected = results["targets"][:, index][known] >= 0.5
        positive_support = int(expected.sum())
        if len(expected) == 0 or positive_support == 0:
            thresholds[label] = 0.96
            continue

        minimum_predictions = max(10, int(0.05 * positive_support))
        eligible: list[tuple[float, float]] = []
        for threshold in candidates:
            predicted = probabilities >= threshold
            predicted_count = int(predicted.sum())
            if predicted_count < minimum_predictions:
                continue
            true_positive = int((predicted & expected).sum())
            precision = true_positive / predicted_count
            recall = true_positive / positive_support
            if precision >= target_precision:
                eligible.append((recall, threshold))

        thresholds[label] = max(eligible)[1] if eligible else 0.96

    return thresholds


def calculate_report(
    results: dict[str, Any],
    thresholds: dict[str, float],
    dataset_name: str | None = None,
) -> dict[str, Any]:
    row_selector = torch.ones(len(results["datasets"]), dtype=torch.bool)
    if dataset_name is not None:
        row_selector = torch.tensor(
            [value == dataset_name for value in results["datasets"]],
            dtype=torch.bool,
        )

    per_class: dict[str, Any] = {}
    f1_values: list[float] = []
    for label, index in LABEL_TO_INDEX.items():
        known = (results["known_mask"][:, index] >= 0.5) & row_selector
        probabilities = results["probabilities"][:, index][known]
        expected = results["targets"][:, index][known] >= 0.5
        if len(expected) == 0 or int(expected.sum()) == 0:
            continue

        threshold = thresholds[label]
        predicted = probabilities >= threshold
        true_positive = int((predicted & expected).sum())
        false_positive = int((predicted & ~expected).sum())
        false_negative = int((~predicted & expected).sum())
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        f1_values.append(f1)
        per_class[label] = {
            "threshold": threshold,
            "positive_support": int(expected.sum()),
            "known_support": len(expected),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    return {
        "dataset": dataset_name or "combined",
        "segments": int(row_selector.sum()),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4) if f1_values else 0.0,
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate on validation singers and evaluate held-out test singers."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--calibrated-checkpoint", type=Path, default=DEFAULT_CALIBRATED_CHECKPOINT
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = arguments.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = VocalTechniqueCNN(number_of_classes=len(TECHNIQUE_LABELS)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Device: {device}")
    print("Collecting validation predictions...")
    validation = collect_predictions(
        model,
        MultiDatasetTechniqueDataset(
            MANIFEST_DIRECTORY / "techniques_validation.csv", augment=False
        ),
        device,
        arguments.batch_size,
        arguments.num_workers,
    )
    thresholds = calibrate_thresholds(validation)
    display_thresholds = calibrate_precision_thresholds(validation)

    print("Collecting untouched test predictions...")
    test = collect_predictions(
        model,
        MultiDatasetTechniqueDataset(
            MANIFEST_DIRECTORY / "techniques_test.csv", augment=False
        ),
        device,
        arguments.batch_size,
        arguments.num_workers,
    )

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_checkpoint": checkpoint_path.name,
        "validation_role": "per-class threshold calibration",
        "test_role": "untouched singer-independent final evaluation",
        "thresholds": thresholds,
        "display_thresholds": display_thresholds,
        "display_threshold_target_precision": 0.65,
        "validation": calculate_report(validation, thresholds),
        "validation_conservative": calculate_report(validation, display_thresholds),
        "test": calculate_report(test, thresholds),
        "test_conservative": calculate_report(test, display_thresholds),
        "test_by_dataset": {
            "vocalset": calculate_report(test, thresholds, "vocalset"),
            "gtsinger": calculate_report(test, thresholds, "gtsinger"),
        },
    }

    report_path = arguments.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    calibrated_checkpoint = dict(checkpoint)
    calibrated_checkpoint["calibrated_thresholds"] = thresholds
    calibrated_checkpoint["display_thresholds"] = display_thresholds
    calibrated_checkpoint["evaluation_report"] = str(report_path)
    calibrated_checkpoint["test_macro_f1"] = report["test"]["macro_f1"]
    calibrated_path = arguments.calibrated_checkpoint.resolve()
    calibrated_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calibrated_checkpoint, calibrated_path)

    print("Calibrated thresholds:")
    for label in TECHNIQUE_LABELS:
        print(f"  {label:<14}: {thresholds[label]:.2f}")
    print("Conservative display thresholds:")
    for label in TECHNIQUE_LABELS:
        print(f"  {label:<14}: {display_thresholds[label]:.2f}")
    print(f"Validation Macro-F1: {report['validation']['macro_f1']:.3f}")
    print(f"Test Macro-F1: {report['test']['macro_f1']:.3f}")
    print(
        "Conservative test Macro-F1: "
        f"{report['test_conservative']['macro_f1']:.3f}"
    )
    print(f"VocalSet test Macro-F1: {report['test_by_dataset']['vocalset']['macro_f1']:.3f}")
    print(f"GTSinger test Macro-F1: {report['test_by_dataset']['gtsinger']['macro_f1']:.3f}")
    print(f"Report: {report_path}")
    print(f"Calibrated checkpoint: {calibrated_path}")


if __name__ == "__main__":
    main()
