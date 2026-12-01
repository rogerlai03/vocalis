"""Conservative experimental phrase-level register evidence fusion."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from app.experimental.ccmusic_register import (
    TARGET_SAMPLE_RATE,
    create_log_mel,
    load_register_checkpoint,
    probabilities_from_logits,
)
from app.ingest_project_audio import (
    PROJECTS_DIRECTORY,
    load_project,
    resolve_project_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHEST_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "register_chest_falsetto_ccmusic.pt"

REGISTER_LABELS = (
    "chest",
    "mixed",
    "head_or_falsetto_dominant",
    "uncertain",
)

CHEST_STRONG_THRESHOLD = 0.60
MIXED_STRONG_THRESHOLD = 0.54
FALSETTO_STRONG_THRESHOLD = 0.96
FALSETTO_CONFLICT_THRESHOLD = 0.74
WINDOW_SECONDS = 3.0
WINDOW_HOP_SECONDS = 1.5


def phrase_window_starts(duration: float) -> list[float]:
    if duration <= WINDOW_SECONDS:
        return [0.0]
    maximum = duration - WINDOW_SECONDS
    starts = list(np.arange(0.0, maximum + 1e-8, WINDOW_HOP_SECONDS))
    if not starts or maximum - starts[-1] > 1e-6:
        starts.append(maximum)
    return [float(value) for value in starts]


def chest_probability_for_phrase(
    model: torch.nn.Module,
    audio: np.ndarray,
    start_time: float,
    end_time: float,
    device: torch.device,
) -> tuple[float, list[float]]:
    start_sample = max(0, int(start_time * TARGET_SAMPLE_RATE))
    end_sample = min(len(audio), int(end_time * TARGET_SAMPLE_RATE))
    phrase_audio = audio[start_sample:end_sample]
    duration = len(phrase_audio) / TARGET_SAMPLE_RATE
    probabilities: list[float] = []
    with torch.no_grad():
        for relative_start in phrase_window_starts(duration):
            offset = int(relative_start * TARGET_SAMPLE_RATE)
            segment = phrase_audio[offset : offset + int(WINDOW_SECONDS * TARGET_SAMPLE_RATE)]
            tensor = create_log_mel(segment).unsqueeze(0).to(device)
            logits = model(tensor)
            probabilities.append(float(probabilities_from_logits(logits)[0, 0].cpu()))
    return (float(np.mean(probabilities)) if probabilities else 0.5), probabilities


def decide_register(
    chest_probability: float,
    mixed_probability: float,
    falsetto_probability: float,
    source_phrase_status: str = "",
) -> dict[str, Any]:
    evidence_values = [chest_probability, mixed_probability, falsetto_probability]
    ranked_evidence = sorted(evidence_values, reverse=True)
    weak_evidence_score = max(0.0, 1.0 - ranked_evidence[0])
    ambiguity_score = (
        ranked_evidence[1] / ranked_evidence[0]
        if ranked_evidence[0] > 0.0
        else 1.0
    )
    uncertain_score = max(weak_evidence_score, ambiguity_score if ranked_evidence[1] >= 0.50 else 0.0)
    probabilities = {
        "chest": round(chest_probability, 4),
        "mixed": round(mixed_probability, 4),
        "head_or_falsetto_dominant": round(falsetto_probability, 4),
        "uncertain": round(min(1.0, uncertain_score), 4),
    }
    chest_strong = chest_probability >= CHEST_STRONG_THRESHOLD
    mixed_strong = mixed_probability >= MIXED_STRONG_THRESHOLD
    falsetto_strong = falsetto_probability >= FALSETTO_STRONG_THRESHOLD
    strong = [
        label
        for label, active in (
            ("chest", chest_strong),
            ("mixed", mixed_strong),
            ("head_or_falsetto_dominant", falsetto_strong),
        )
        if active
    ]

    predicted = "uncertain"
    confidence = 0.0
    reason = "No register source exceeded its conservative acceptance threshold."
    conflict = False
    if len(strong) > 1:
        conflict = True
        reason = "Conflicting register sources exceeded their acceptance thresholds: " + ", ".join(strong) + "."
    elif chest_strong:
        if mixed_probability < MIXED_STRONG_THRESHOLD and falsetto_probability < FALSETTO_CONFLICT_THRESHOLD:
            predicted = "chest"
            confidence = chest_probability
            reason = "Positive CCMUSIC chest evidence is strong while mixed and falsetto evidence remain below conflict thresholds."
        else:
            conflict = True
            reason = "Chest evidence conflicts with mixed or falsetto evidence; chest is not inferred from absence."
    elif mixed_strong:
        if falsetto_probability < FALSETTO_CONFLICT_THRESHOLD and not chest_strong:
            predicted = "mixed"
            confidence = mixed_probability
            reason = "The existing calibrated mixed-voice evidence is strong without strong chest or falsetto conflict."
        else:
            conflict = True
            reason = "Mixed evidence conflicts with chest or falsetto evidence."
    elif falsetto_strong:
        if not mixed_strong and not chest_strong:
            predicted = "head_or_falsetto_dominant"
            confidence = falsetto_probability
            reason = "The existing calibrated falsetto evidence is strong; the product label does not equate falsetto with true head voice."
        else:
            conflict = True
            reason = "Falsetto evidence conflicts with mixed or chest evidence."

    review = (
        predicted in {"uncertain", "chest"}
        or conflict
        or source_phrase_status == "review_required"
        or (predicted != "uncertain" and confidence < 0.65)
    )
    if predicted == "uncertain":
        confidence = min(1.0, uncertain_score)
    return {
        "predicted_register": predicted,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
        "decision_reason": reason,
        "manual_review_recommended": review,
        "conflict_detected": conflict,
        "probability_note": "Chest, mixed and head_or_falsetto_dominant are independent model evidence, not a mutually exclusive distribution. The uncertain value is a derived decision score from weak or ambiguous evidence and is not a calibrated model probability.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    parser.add_argument("--chest-checkpoint", type=Path, default=CHEST_CHECKPOINT)
    args = parser.parse_args()

    project_directory, _, metadata = load_project(args.project_id)
    technique_value = metadata.get("outputs", {}).get("technique_analysis")
    vocals_value = metadata.get("outputs", {}).get("vocals")
    if not technique_value or not vocals_value:
        raise RuntimeError("Technique analysis and vocal separation must already be complete.")
    technique_path = resolve_project_path(technique_value)
    technique = json.loads(technique_path.read_text(encoding="utf-8"))
    phrases = technique.get("phrase_mappings", [])
    if not phrases:
        raise RuntimeError("No phrase mappings were found in technique analysis.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chest_model, chest_metadata = load_register_checkpoint(args.chest_checkpoint.resolve(), device)
    audio, _ = librosa.load(resolve_project_path(vocals_value), sr=TARGET_SAMPLE_RATE, mono=True)
    predictions = []
    for phrase in phrases:
        start = float(phrase["start_time_s"])
        end = float(phrase["end_time_s"])
        chest_probability, chest_windows = chest_probability_for_phrase(
            chest_model, audio, start, end, device
        )
        source_probabilities = phrase.get("probabilities", {})
        decision = decide_register(
            chest_probability=chest_probability,
            mixed_probability=float(source_probabilities.get("mixed_voice", 0.0)),
            falsetto_probability=float(source_probabilities.get("falsetto", 0.0)),
            source_phrase_status=str(phrase.get("status", "")),
        )
        predictions.append(
            {
                "phrase_id": phrase["phrase_id"],
                "lyrics": phrase.get("text", ""),
                "start_time_s": start,
                "end_time_s": end,
                **decision,
                "evidence": {
                    "chest_checkpoint": args.chest_checkpoint.name,
                    "chest_window_probabilities": [round(value, 4) for value in chest_windows],
                    "mixed_falsetto_checkpoint": technique.get("checkpoint"),
                    "source_phrase_status": phrase.get("status"),
                    "thresholds": {
                        "chest": CHEST_STRONG_THRESHOLD,
                        "mixed": MIXED_STRONG_THRESHOLD,
                        "falsetto": FALSETTO_STRONG_THRESHOLD,
                        "falsetto_conflict": FALSETTO_CONFLICT_THRESHOLD,
                    },
                },
            }
        )

    output_directory = project_directory / "working" / "analysis" / "registers"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "register_analysis_experimental.json"
    result = {
        "schema_version": 1,
        "status": "experimental_not_production",
        "project_id": args.project_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "supported_labels": list(REGISTER_LABELS),
        "terminology_limitation": "head_or_falsetto_dominant uses falsetto-labelled public evidence and does not claim that head voice and falsetto are identical.",
        "chest_evidence_limitation": chest_metadata["limitations"],
        "production_impact": "none; no project.json outputs or production defaults are modified",
        "phrases": predictions,
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for item in predictions:
        label = item["predicted_register"]
        counts[label] = counts.get(label, 0) + 1
    print(f"Experimental register phrases: {len(predictions)}")
    print(f"Predictions: {counts}")
    print(f"Manual review recommended: {sum(item['manual_review_recommended'] for item in predictions)}")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
