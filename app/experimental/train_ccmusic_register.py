"""Train the experimental frozen-encoder CCMUSIC chest/falsetto head."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.experimental.ccmusic_register import (
    CCMusicRegisterDataset,
    FrozenEncoderRegisterClassifier,
    LABEL_ORDER,
    deterministic_diagnostic_split,
    exclude_duplicate_copies,
    load_multidataset_encoder,
    probabilities_from_logits,
    read_manifest,
    write_manifest,
)
from app.multidataset_technique_dataset import TARGET_SAMPLE_RATE


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "ccmusic_register" / "metadata_inventory.csv"
TRAIN_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "ccmusic_register" / "diagnostic_train.csv"
VALIDATION_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "ccmusic_register" / "diagnostic_validation.csv"
SOURCE_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "vocal_multidataset_calibrated.pt"
OUTPUT_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "register_chest_falsetto_ccmusic.pt"
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "register_chest_falsetto_ccmusic_diagnostic.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "evaluation" / "register_chest_falsetto_ccmusic_validation_predictions.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def extract_embeddings(
    model: FrozenEncoderRegisterClassifier,
    dataset: CCMusicRegisterDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    embeddings: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    model.features.eval()
    with torch.no_grad():
        for batch in loader:
            encoded = model.features(batch["spectrogram"].to(device)).flatten(1)
            embeddings.append(encoded.cpu())
            targets.append(batch["target"].cpu())
            for index in range(len(batch["source_id"])):
                metadata.append(
                    {
                        "source_id": batch["source_id"][index],
                        "true_label": batch["true_label"][index],
                        "original_label": batch["original_label"][index],
                        "gender": batch["gender"][index],
                        "duration_s": float(batch["duration_s"][index]),
                        "original_sample_rate": int(batch["original_sample_rate"][index]),
                    }
                )
    return torch.cat(embeddings), torch.cat(targets), metadata


def expected_calibration_error(
    true: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> float:
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predicted == true
    error = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        selected = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def metric_report(true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(true, predicted)), 6),
        "macro_precision": round(float(np.mean(precision)), 6),
        "macro_recall": round(float(np.mean(recall)), 6),
        "macro_f1": round(float(np.mean(f1)), 6),
        "per_class": {
            label: {
                "precision": round(float(precision[index]), 6),
                "recall": round(float(recall[index]), 6),
                "f1": round(float(f1[index]), 6),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABEL_ORDER)
        },
        "confusion_matrix": confusion_matrix(true, predicted, labels=[0, 1]).tolist(),
        "roc_auc_falsetto": round(float(roc_auc_score(true, probabilities[:, 1])), 6),
        "expected_calibration_error_10_bins": round(
            expected_calibration_error(true, probabilities), 6
        ),
    }


def threshold_analysis(true: np.ndarray, probabilities: np.ndarray) -> list[dict[str, Any]]:
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    output = []
    for threshold in (0.50, 0.60, 0.70, 0.80, 0.90):
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        output.append(
            {
                "confidence_threshold": threshold,
                "uncertain_rate": round(1.0 - coverage, 6),
                "coverage": round(coverage, 6),
                "accepted_count": int(accepted.sum()),
                "accepted_prediction_accuracy": (
                    round(float((predicted[accepted] == true[accepted]).mean()), 6)
                    if accepted.any()
                    else None
                ),
            }
        )
    return output


def subgroup_metrics(
    true: np.ndarray,
    probabilities: np.ndarray,
    metadata: list[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    values = sorted({str(item[field]) for item in metadata})
    result = {}
    for value in values:
        indices = np.array([str(item[field]) == value for item in metadata])
        result[value] = metric_report(true[indices], probabilities[indices])
    return result


def evaluate_head(
    model: FrozenEncoderRegisterClassifier,
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    model.classifier.eval()
    with torch.no_grad():
        logits = model.classifier(embeddings.to(device)).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets.to(device))
        probabilities = probabilities_from_logits(logits).cpu().numpy()
    return float(loss.item()), probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260715)
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows = read_manifest(SOURCE_MANIFEST)
    unique_rows, excluded = exclude_duplicate_copies(rows)
    train_rows, validation_rows = deterministic_diagnostic_split(
        unique_rows, validation_fraction=0.20, seed=args.seed
    )
    write_manifest(TRAIN_MANIFEST, train_rows)
    write_manifest(VALIDATION_MANIFEST, validation_rows)
    print(f"Duplicate copies excluded: {len(excluded)}")
    print(f"Diagnostic train/validation: {len(train_rows)}/{len(validation_rows)}")

    model = FrozenEncoderRegisterClassifier().to(device)
    load_multidataset_encoder(model, SOURCE_CHECKPOINT)
    if any(parameter.requires_grad for parameter in model.features.parameters()):
        raise RuntimeError("Encoder was expected to remain frozen.")

    started = time.perf_counter()
    train_embeddings, train_targets, _ = extract_embeddings(
        model, CCMusicRegisterDataset(train_rows), device, args.batch_size
    )
    validation_embeddings, validation_targets, validation_metadata = extract_embeddings(
        model, CCMusicRegisterDataset(validation_rows), device, args.batch_size
    )

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(train_embeddings, train_targets),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    criterion = nn.BCEWithLogitsLoss()
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.classifier.train()
        losses = []
        for embeddings, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model.classifier(embeddings.to(device)).squeeze(-1)
            loss = criterion(logits, targets.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        validation_loss, validation_probabilities = evaluate_head(
            model, validation_embeddings, validation_targets, device
        )
        metrics = metric_report(validation_targets.numpy().astype(int), validation_probabilities)
        scheduler.step(metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(np.mean(losses)), 6),
                "validation_loss": round(validation_loss, 6),
                "validation_macro_f1": metrics["macro_f1"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        improved = metrics["macro_f1"] > best_f1 + 1e-8 or (
            abs(metrics["macro_f1"] - best_f1) <= 1e-8 and validation_loss < best_loss
        )
        if improved:
            best_f1 = metrics["macro_f1"]
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
        print(
            f"Epoch {epoch:02d} | train {np.mean(losses):.4f} | "
            f"val {validation_loss:.4f} | macro-F1 {metrics['macro_f1']:.4f}"
        )
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint state.")
    model.load_state_dict(best_state)
    model.freeze_encoder()
    validation_loss, probabilities = evaluate_head(
        model, validation_embeddings, validation_targets, device
    )
    training_seconds = time.perf_counter() - started
    true = validation_targets.numpy().astype(int)
    metrics = metric_report(true, probabilities)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    # Full-model inference timing includes spectrogram-to-encoder-to-head work.
    inference_loader = DataLoader(
        CCMusicRegisterDataset(validation_rows), batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    model.eval()
    inference_started = time.perf_counter()
    with torch.no_grad():
        for batch in inference_loader:
            model(batch["spectrogram"].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    peak_memory_mib = (
        torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
    )

    results_by_gender = subgroup_metrics(true, probabilities, validation_metadata, "gender")
    results_by_sample_rate = subgroup_metrics(
        true, probabilities, validation_metadata, "original_sample_rate"
    )
    thresholds = threshold_analysis(true, probabilities)
    duration_errors = {
        "below_0_5_s": int(
            sum(
                predictions[index] != true[index] and item["duration_s"] < 0.5
                for index, item in enumerate(validation_metadata)
            )
        ),
        "at_least_0_5_s": int(
            sum(
                predictions[index] != true[index] and item["duration_s"] >= 0.5
                for index, item in enumerate(validation_metadata)
            )
        ),
    }

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = (
            "source_id", "true_label", "predicted_label", "chest_probability",
            "falsetto_probability", "gender", "duration_s", "original_sample_rate",
            "correct", "confidence",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, item in enumerate(validation_metadata):
            writer.writerow(
                {
                    "source_id": item["source_id"],
                    "true_label": item["true_label"],
                    "predicted_label": LABEL_ORDER[int(predictions[index])],
                    "chest_probability": f"{probabilities[index, 0]:.6f}",
                    "falsetto_probability": f"{probabilities[index, 1]:.6f}",
                    "gender": item["gender"],
                    "duration_s": f"{item['duration_s']:.6f}",
                    "original_sample_rate": item["original_sample_rate"],
                    "correct": str(bool(predictions[index] == true[index])).lower(),
                    "confidence": f"{confidence[index]:.6f}",
                }
            )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "source_encoder_checkpoint": SOURCE_CHECKPOINT.name,
        "source_dataset": "CCMUSIC chest/falsetto default subset",
        "dataset_license": "CC BY-NC-ND 4.0",
        "training_sample_count": len(train_rows),
        "validation_sample_count": len(validation_rows),
        "duplicate_copies_excluded": len(excluded),
        "sample_rate": TARGET_SAMPLE_RATE,
        "architecture": "VocalTechniqueCNN frozen 128-d encoder + dropout + binary linear head",
        "frozen_encoder": True,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_metric": {"name": "diagnostic_macro_f1", "value": metrics["macro_f1"]},
        "label_order": list(LABEL_ORDER),
        "seed": args.seed,
        "limitations": [
            "CCMUSIC singer identities are unavailable; validation is not singer-independent.",
            "The model predicts falsetto, not true head voice.",
            "The source consists of approximately 0.5-second isolated tones, not commercial-song phrases.",
            "This checkpoint is experimental and must not replace production inference.",
        ],
    }
    OUTPUT_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, OUTPUT_CHECKPOINT)

    evaluation = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evaluation_status": "diagnostic_only_not_singer_independent",
        "checkpoint": str(OUTPUT_CHECKPOINT.relative_to(PROJECT_ROOT).as_posix()),
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "duplicate_copies_excluded": len(excluded),
        "encoder_frozen": True,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation_loss": round(validation_loss, 6),
        "metrics": metrics,
        "results_by_gender": results_by_gender,
        "results_by_original_sample_rate": results_by_sample_rate,
        "confidence_threshold_analysis": thresholds,
        "error_concentration": {
            "by_duration": duration_errors,
            "by_gender_error_count": {
                gender: int(round((1.0 - report["accuracy"]) * sum(item["gender"] == gender for item in validation_metadata)))
                for gender, report in results_by_gender.items()
            },
            "by_original_sample_rate_error_count": {
                rate: int(round((1.0 - report["accuracy"]) * sum(str(item["original_sample_rate"]) == rate for item in validation_metadata)))
                for rate, report in results_by_sample_rate.items()
            },
        },
        "training_time_seconds": round(training_seconds, 4),
        "peak_gpu_memory_mib": round(float(peak_memory_mib), 3),
        "full_model_inference_seconds": round(inference_seconds, 6),
        "inference_ms_per_clip": round(inference_seconds * 1000 / len(validation_rows), 6),
        "history": history,
        "prediction_csv": str(PREDICTIONS_PATH.relative_to(PROJECT_ROOT).as_posix()),
        "limitations": checkpoint["limitations"],
    }
    EVALUATION_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(f"Best epoch: {best_epoch}")
    print(f"Diagnostic accuracy: {metrics['accuracy']:.4f}")
    print(f"Diagnostic macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")
    print(f"Checkpoint: {OUTPUT_CHECKPOINT}")
    print(f"Evaluation: {EVALUATION_PATH}")
    print(f"Predictions: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
