"""Experimental contextual English lyric-emotion inference using GoEmotions."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from app.ingest_project_audio import load_project


MODEL_NAME = "SamLowe/roberta-base-go_emotions"
MODEL_LICENSE = "MIT"
os.environ.setdefault("USE_TF", "0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NORMALIZED_LABELS = (
    "sadness", "joy", "anger", "fear", "tenderness", "hope",
    "loneliness", "regret", "confidence", "neutral_or_ambiguous",
)

# An original label may support more than one normalized construct.  Weights are
# semantic mapping strengths, not learned probabilities.
LABEL_MAPPING: dict[str, dict[str, float]] = {
    "admiration": {"tenderness": 0.65, "confidence": 0.25},
    "amusement": {"joy": 1.0},
    "anger": {"anger": 1.0},
    "annoyance": {"anger": 0.75},
    "approval": {"confidence": 0.65},
    "caring": {"tenderness": 1.0},
    "confusion": {"neutral_or_ambiguous": 0.75},
    "curiosity": {"hope": 0.35, "neutral_or_ambiguous": 0.35},
    "desire": {"hope": 0.70, "tenderness": 0.25},
    "disappointment": {"sadness": 0.75, "regret": 0.50},
    "disapproval": {"anger": 0.60},
    "disgust": {"anger": 0.80},
    "embarrassment": {"regret": 0.65},
    "excitement": {"joy": 0.90, "hope": 0.45},
    "fear": {"fear": 1.0},
    "gratitude": {"joy": 0.65, "tenderness": 0.55},
    "grief": {"sadness": 1.0, "loneliness": 0.55},
    "joy": {"joy": 1.0},
    "love": {"tenderness": 1.0, "joy": 0.45},
    "nervousness": {"fear": 0.80},
    "optimism": {"hope": 1.0, "confidence": 0.30},
    "pride": {"confidence": 1.0, "joy": 0.30},
    "realization": {"neutral_or_ambiguous": 0.40},
    "relief": {"joy": 0.55, "hope": 0.45},
    "remorse": {"regret": 1.0, "sadness": 0.50},
    "sadness": {"sadness": 1.0, "loneliness": 0.30},
    "surprise": {"neutral_or_ambiguous": 0.45},
    "neutral": {"neutral_or_ambiguous": 1.0},
}

# Transparent semantic VAD lookup in [0, 1]. GoEmotions does not directly
# predict VAD; these values are an experimental mapping and require validation.
LABEL_VAD: dict[str, tuple[float, float]] = {
    "admiration": (0.80, 0.45), "amusement": (0.82, 0.68),
    "anger": (0.12, 0.82), "annoyance": (0.25, 0.65),
    "approval": (0.70, 0.40), "caring": (0.78, 0.35),
    "confusion": (0.42, 0.52), "curiosity": (0.60, 0.58),
    "desire": (0.70, 0.67), "disappointment": (0.20, 0.40),
    "disapproval": (0.25, 0.58), "disgust": (0.08, 0.68),
    "embarrassment": (0.25, 0.60), "excitement": (0.88, 0.88),
    "fear": (0.12, 0.88), "gratitude": (0.86, 0.45),
    "grief": (0.05, 0.62), "joy": (0.90, 0.72),
    "love": (0.90, 0.58), "nervousness": (0.25, 0.82),
    "optimism": (0.85, 0.60), "pride": (0.82, 0.66),
    "realization": (0.55, 0.45), "relief": (0.78, 0.30),
    "remorse": (0.15, 0.50), "sadness": (0.10, 0.35),
    "surprise": (0.55, 0.82), "neutral": (0.50, 0.20),
}


def normalize_scores(original_scores: dict[str, float]) -> dict[str, float]:
    scores = {label: 0.0 for label in NORMALIZED_LABELS}
    complements = {label: 1.0 for label in NORMALIZED_LABELS}
    for original_label, probability in original_scores.items():
        for normalized_label, weight in LABEL_MAPPING.get(original_label, {}).items():
            complements[normalized_label] *= 1.0 - min(1.0, probability * weight)
    for label in NORMALIZED_LABELS:
        scores[label] = round(1.0 - complements[label], 6)
    return scores


def derive_vad(original_scores: dict[str, float]) -> tuple[float, float, float]:
    weighted = [(score, LABEL_VAD[label]) for label, score in original_scores.items() if label in LABEL_VAD]
    total = sum(score for score, _ in weighted)
    if total <= 0:
        return 0.5, 0.2, 0.0
    valence = sum(score * vad[0] for score, vad in weighted) / total
    arousal = sum(score * vad[1] for score, vad in weighted) / total
    non_neutral = max((score for label, score in original_scores.items() if label != "neutral"), default=0.0)
    intensity = non_neutral * (0.5 + 0.5 * arousal)
    return tuple(round(min(1.0, max(0.0, value)), 4) for value in (valence, arousal, intensity))


def choose_labels(normalized_scores: dict[str, float]) -> dict[str, Any]:
    emotional = [(label, score) for label, score in normalized_scores.items() if label != "neutral_or_ambiguous"]
    emotional.sort(key=lambda item: item[1], reverse=True)
    neutral_score = normalized_scores["neutral_or_ambiguous"]
    top_label, top_score = emotional[0]
    second_score = emotional[1][1]
    ambiguous = top_score < 0.30 or neutral_score >= top_score or (top_score - second_score < 0.05 and second_score >= 0.25)
    primary = "ambiguous" if ambiguous else top_label
    secondary = [
        {"emotion": label, "score": round(score, 4)}
        for label, score in emotional
        if label != primary and score >= 0.20 and score >= top_score * 0.55
    ][:3]
    confidence = neutral_score if primary == "ambiguous" and neutral_score >= top_score else top_score
    return {
        "primary_emotion": primary,
        "secondary_emotions": secondary,
        "confidence": round(confidence, 4),
        "uncertainty_status": "uncertain_or_ambiguous" if ambiguous or confidence < 0.40 else "accepted_experimental",
    }


def position_bucket(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value < 0.33:
        return "early"
    if value < 0.67:
        return "middle"
    return "late"


def contextual_text(record: dict[str, Any], masked_word_index: int | None = None, mask_token: str = "<mask>") -> str:
    current_words = [
        item.get("analysis_word") or item["word"]
        for item in record.get("aligned_words", [])
    ]
    if current_words and masked_word_index is not None and 0 <= masked_word_index < len(current_words):
        current_words[masked_word_index] = mask_token
    current = (
        " ".join(current_words)
        if current_words
        else record.get("analysis_lyrics") or record["lyrics"]
    )
    context = record.get("analysis_text_context") or record["text_context"]
    # Plain RoBERTa separators avoid verbose prompting. The current phrase is
    # deliberately first and remains the unit being classified; neighbouring
    # lyrics and coarse song position provide bounded context without applying
    # a hand-authored emotion prior.
    position = position_bucket(record["song_context"].get("normalized_song_position"))
    parts = [
        current,
        context.get("previous_phrase") or "",
        context.get("next_phrase") or "",
        f"{position} song section",
    ]
    return " </s> ".join(parts)


class EmotionModel:
    def __init__(self, model_name: str, device: torch.device) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.labels = [self.model.config.id2label[index] for index in range(self.model.config.num_labels)]
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def predict(self, texts: list[str], batch_size: int = 16) -> list[dict[str, float]]:
        results = []
        with torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                encoded = self.tokenizer(
                    texts[offset : offset + batch_size], padding=True, truncation=True,
                    max_length=256, return_tensors="pt",
                ).to(self.device)
                probabilities = torch.sigmoid(self.model(**encoded).logits).cpu().numpy()
                for row in probabilities:
                    results.append({label: float(score) for label, score in zip(self.labels, row)})
        return results


def salient_words(
    model: EmotionModel,
    record: dict[str, Any],
    baseline_normalized: dict[str, float],
    associated_emotion: str,
) -> list[dict[str, Any]]:
    words = record.get("aligned_words", [])
    if not words or associated_emotion == "ambiguous":
        return []
    masked_texts = [contextual_text(record, index, model.tokenizer.mask_token or "<mask>") for index in range(len(words))]
    masked_original = model.predict(masked_texts)
    evidence = []
    baseline = baseline_normalized.get(associated_emotion, 0.0)
    for word, masked_scores in zip(words, masked_original):
        masked_value = normalize_scores(masked_scores).get(associated_emotion, 0.0)
        salience = max(0.0, baseline - masked_value)
        if salience > 0.002:
            evidence.append(
                {
                    "word": word["word"],
                    "word_index": word["word_index"],
                    "start_time_s": word.get("start_time_s"),
                    "end_time_s": word.get("end_time_s"),
                    "salience_score": round(salience, 4),
                    "associated_emotion": associated_emotion,
                    "explanation": "Masking this aligned word reduced the normalized emotion score; this is perturbation evidence, not a causal guarantee.",
                }
            )
    return sorted(evidence, key=lambda item: item["salience_score"], reverse=True)[:5]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    project_directory, _, _ = load_project(args.project_id)
    context_path = project_directory / "working" / "analysis" / "emotion" / "contextual_english_phrase_inputs.json"
    if not context_path.exists():
        raise FileNotFoundError("Run app.experimental.prepare_project_emotion_context first.")
    context = json.loads(context_path.read_text(encoding="utf-8"))
    if context.get("language") != "en":
        raise ValueError("This experimental model supports English context only.")

    quality_path = context_path.parent / "lyric_quality_gate.json"
    if not quality_path.exists():
        raise FileNotFoundError("Run app.experimental.assess_project_lyric_quality before emotion inference.")
    quality_data = json.loads(quality_path.read_text(encoding="utf-8"))
    quality_by_phrase = {item["phrase_id"]: item for item in quality_data.get("phrases", [])}

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model = EmotionModel(args.model, device)
    records = context["phrases"]
    original_predictions = model.predict([contextual_text(record) for record in records])
    results = []
    for record, original in zip(records, original_predictions):
        quality = quality_by_phrase.get(record["phrase_id"])
        if quality is None:
            raise RuntimeError(f"Lyric-quality result missing for {record['phrase_id']}.")
        normalized = normalize_scores(original)
        decision = choose_labels(normalized)
        valence, arousal, intensity = derive_vad(original)
        blocked = quality["emotion_status"] == "blocked"
        salient = [] if blocked else salient_words(model, record, normalized, decision["primary_emotion"])
        top_original = sorted(original.items(), key=lambda item: item[1], reverse=True)[:5]
        results.append(
            {
                "phrase_id": record["phrase_id"],
                "start_time_s": record["start_time_s"],
                "end_time_s": record["end_time_s"],
                "phrase_duration_s": record["phrase_duration_s"],
                "lyrics": record["lyrics"],
                "analysis_lyrics": (
                    record.get("analysis_lyrics") or record["lyrics"]
                ),
                "lyric_normalization": record.get("lyric_normalization"),
                "lyrics_source": quality["lyrics_source"],
                "transcript_quality_status": quality["transcript_quality_status"],
                "transcript_quality_score": quality["transcript_quality_score"],
                "review_reasons": quality["review_reasons"],
                "emotion_status": quality["emotion_status"],
                "recommendation_allowed": quality["recommendation_allowed"],
                "model_name": args.model,
                "model_checkpoint_revision": model.revision,
                "original_model_labels": {} if blocked else {key: round(value, 4) for key, value in sorted(original.items(), key=lambda item: item[1], reverse=True)},
                "normalized_emotion_scores": {} if blocked else {key: round(value, 4) for key, value in normalized.items()},
                "primary_emotion": None if blocked else decision["primary_emotion"],
                "secondary_emotions": [] if blocked else decision["secondary_emotions"],
                "confidence": 0.0 if blocked else decision["confidence"],
                "uncertainty_status": "blocked_by_lyric_quality" if blocked else decision["uncertainty_status"],
                "valence": None if blocked else valence,
                "arousal": None if blocked else arousal,
                "emotional_intensity": None if blocked else intensity,
                "salient_words": salient,
                "contextual_input": record["text_context"] | {
                    "song_position": record["song_context"],
                    "normalized_analysis": (
                        record.get("analysis_text_context")
                        or record["text_context"]
                    ),
                },
                "aligned_words": record["aligned_words"],
                "preserved_non_nlp_context": {
                    "musical": record["musical_context"],
                    "register": record["register_context"],
                    "technique": record["technique_context"],
                },
                "supporting_evidence": (
                    "Emotion inference was blocked because the lyric-quality gate marked this phrase unusable."
                    if blocked else
                    f"Top source labels were {', '.join(f'{label} ({score:.2f})' for label, score in top_original[:3])}. The normalized label is produced by the documented GoEmotions mapping; VAD values are mapped rather than directly predicted."
                ),
            }
        )
    elapsed = time.perf_counter() - started
    peak_gpu_mb = round(torch.cuda.max_memory_allocated(device) / 1024**2, 2) if device.type == "cuda" else 0.0
    distribution = Counter(item["primary_emotion"] or "blocked" for item in results)
    output = {
        "schema_version": 1,
        "status": "experimental_not_production",
        "project_id": args.project_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "name": args.model, "revision": model.revision, "license": MODEL_LICENSE,
            "original_taxonomy": model.labels, "normalized_taxonomy": list(NORMALIZED_LABELS),
            "multi_label": True, "vad_prediction": "derived_semantic_mapping_not_direct_model_output",
        },
        "runtime": {
            "device": str(device), "seconds": round(elapsed, 3),
            "seconds_per_phrase": round(elapsed / len(results), 4) if results else None,
            "peak_gpu_memory_mb": peak_gpu_mb,
        },
        "emotion_distribution": dict(sorted(distribution.items())),
        "lyric_quality_distribution": quality_data.get("quality_distribution", {}),
        "phrases": results,
        "limitations": [
            "GoEmotions was trained on Reddit comments rather than song lyrics.",
            "Normalized taxonomy and VAD values are transparent semantic mappings, not learned lyric-specific outputs.",
            "Masking salience is perturbation evidence and can be affected by context and tokenization.",
            "Accuracy cannot be claimed before expert annotation evaluation.",
        ],
        "production_impact": "none; project.json and production defaults are not modified",
    }
    output_path = context_path.parent / "emotion_analysis_goemotions_experimental.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phrases analysed: {len(results)}")
    print(f"Distribution: {dict(distribution)}")
    print(f"Low-confidence/ambiguous: {sum(item['uncertainty_status'] != 'accepted_experimental' for item in results)}")
    print(f"Runtime: {elapsed:.3f}s on {device}; peak GPU memory: {peak_gpu_mb:.2f} MB")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
