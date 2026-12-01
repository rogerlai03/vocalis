"""Assess phrase-level lyric reliability before emotion or recommendation use."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from statistics import mean
from typing import Any

from app.ingest_project_audio import load_project, resolve_project_path
from app.lyric_text_normalization import (
    analysis_tokens,
    comparison_variants,
    display_units,
    normalization_record,
    numeric_units,
)


MEDIA_META_TERMS = {
    "subscribe", "subscribed", "channel", "video", "watching", "caption",
    "captions", "comment", "comments", "notification", "notifications",
    "share", "stream", "streaming", "livestream", "copyright",
}
TRANSCRIPT_QUALITY_STATUSES = ("verified", "likely_correct", "needs_review", "unusable")


def words(text: str) -> list[str]:
    return analysis_tokens(text)


def text_similarity(left: str, right: str) -> float:
    left_variants = comparison_variants(left) or [""]
    right_variants = comparison_variants(right) or [""]
    return max(
        SequenceMatcher(None, left_value, right_value).ratio()
        for left_value in left_variants
        for right_value in right_variants
    )


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def candidate_phrase_evidence(
    candidate: dict[str, Any], start: float, end: float
) -> dict[str, Any]:
    selected_words = []
    no_speech_values = []
    for segment in candidate.get("segments", []):
        segment_start = float(segment.get("start_s", 0.0))
        segment_end = float(segment.get("end_s", segment_start))
        if overlap(start, end, segment_start, segment_end) <= 0:
            continue
        if segment.get("no_speech_probability") is not None:
            no_speech_values.append(float(segment["no_speech_probability"]))
        for word in segment.get("words", []):
            word_start = float(word.get("start_s", segment_start))
            word_end = float(word.get("end_s", word_start))
            if overlap(start, end, word_start, word_end) > 0:
                selected_words.append(word)
    probabilities = [float(word["probability"]) for word in selected_words if word.get("probability") is not None]
    text = " ".join(
        str(word.get("text", "")).strip() for word in selected_words
    ).strip()
    return {
        "source": candidate.get("source", "unknown"),
        "text": text,
        "normalization": normalization_record(text),
        "word_count": len(selected_words),
        "mean_word_probability": round(mean(probabilities), 4) if probabilities else None,
        "maximum_no_speech_probability": round(max(no_speech_values), 4) if no_speech_values else None,
    }


def suspicious_repetition(text: str) -> bool:
    tokens = words(text)
    run = 1
    for index in range(1, len(tokens)):
        run = run + 1 if tokens[index] == tokens[index - 1] else 1
        if run >= 3:
            return True
    return len(tokens) >= 8 and len(set(tokens)) / len(tokens) < 0.35


def assess_phrase(
    record: dict[str, Any],
    lyrics_source: str,
    candidate_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    aligned_words = record.get("aligned_words", [])
    display_text = record.get("lyrics", "")
    expected_units = display_units(display_text)
    word_count = max(1, len(expected_units))
    # A low-confidence timestamp is still an aligned word; confidence is scored
    # separately. Only missing timestamps count as unaligned coverage.
    aligned_count = sum(
        word.get("start_time_s") is not None and word.get("end_time_s") is not None
        for word in aligned_words
    )
    alignment_coverage = min(1.0, aligned_count / word_count)
    alignment_scores = [
        float(word["alignment_score"])
        for word in aligned_words
        if word.get("alignment_score") is not None
    ]
    mean_alignment = mean(alignment_scores) if alignment_scores else 0.0
    auto_probabilities = [
        item["mean_word_probability"]
        for item in candidate_evidence
        if item["mean_word_probability"] is not None
    ]
    auto_confidence = max(auto_probabilities) if auto_probabilities else None
    source_texts = [item["text"] for item in candidate_evidence if item["text"]]
    source_agreement = (
        min(text_similarity(left, right) for index, left in enumerate(source_texts) for right in source_texts[index + 1 :])
        if len(source_texts) >= 2 else None
    )
    reference_agreement = (
        max(text_similarity(display_text, text) for text in source_texts)
        if source_texts
        else None
    )
    no_speech = max(
        (item["maximum_no_speech_probability"] for item in candidate_evidence if item["maximum_no_speech_probability"] is not None),
        default=None,
    )

    tokens = words(display_text)
    number_evidence = numeric_units(display_text)
    numeric_ambiguity = any(
        item["pronunciation_ambiguous"] for item in number_evidence
    )
    meta_terms = sorted(set(tokens) & MEDIA_META_TERMS)
    repetition = suspicious_repetition(record.get("lyrics", ""))
    context = record.get("text_context", {})
    neighbour_text = " ".join(
        text for text in (context.get("previous_phrase"), context.get("next_phrase")) if text
    )
    neighbour_overlap = len(set(tokens) & set(words(neighbour_text))) / max(1, len(set(tokens)))
    semantic_context_warning = bool(meta_terms and neighbour_text and neighbour_overlap == 0.0)

    review_reasons = []
    severe_reasons = []
    if alignment_coverage < 0.80:
        review_reasons.append("low_word_alignment_coverage")
    if alignment_coverage < 0.40:
        severe_reasons.append("insufficient_aligned_words")
    if mean_alignment < 0.45:
        review_reasons.append("low_mean_alignment_confidence")
    if auto_confidence is not None and auto_confidence < 0.55:
        review_reasons.append("low_automatic_transcription_confidence")
    if source_agreement is not None and source_agreement < 0.65:
        review_reasons.append("local_transcription_source_disagreement")
    if source_agreement is not None and source_agreement < 0.20 and lyrics_source == "automatic":
        severe_reasons.append("extreme_transcription_source_disagreement")
    if no_speech is not None and no_speech >= 0.65:
        review_reasons.append("high_no_speech_probability")
    if no_speech is not None and no_speech >= 0.90 and lyrics_source == "automatic":
        severe_reasons.append("probable_non_vocal_region")
    if repetition:
        review_reasons.append("suspicious_within_phrase_repetition")
    if meta_terms:
        review_reasons.append("possible_video_or_caption_language:" + ",".join(meta_terms))
    if semantic_context_warning:
        review_reasons.append("possible_semantic_inconsistency_with_neighbouring_lyrics")
    if meta_terms and no_speech is not None and no_speech >= 0.65:
        severe_reasons.append("probable_non_lyric_media_or_caption_speech")

    score = 0.20 if lyrics_source == "corrected" else 0.0
    score += 0.30 * alignment_coverage + 0.20 * mean_alignment
    score += 0.15 * (auto_confidence if auto_confidence is not None else 0.5)
    score += 0.15 * (source_agreement if source_agreement is not None else 0.5)
    score -= 0.18 if repetition else 0.0
    score -= 0.22 if meta_terms else 0.0
    score -= 0.12 if semantic_context_warning else 0.0
    score -= 0.18 if no_speech is not None and no_speech >= 0.65 else 0.0
    score = round(min(1.0, max(0.0, score)), 4)

    gating_review_reasons = list(review_reasons)
    advisory_reasons = (
        ["numeric_pronunciation_ambiguous"] if numeric_ambiguity else []
    )
    all_reasons = list(
        dict.fromkeys(review_reasons + severe_reasons + advisory_reasons)
    )
    if severe_reasons or not tokens:
        status = "unusable"
    elif (
        lyrics_source == "corrected"
        and score >= 0.72
        and not gating_review_reasons
    ):
        status = "verified"
    elif score >= 0.65 and not gating_review_reasons:
        status = "likely_correct"
    else:
        status = "needs_review"
    emotion_status = "final" if status == "verified" else ("blocked" if status == "unusable" else "provisional")
    return {
        "phrase_id": record["phrase_id"],
        "lyrics": record.get("lyrics", ""),
        "normalized_analysis_text": normalization_record(display_text),
        "start_time_s": record["start_time_s"],
        "end_time_s": record["end_time_s"],
        "lyrics_source": lyrics_source,
        "transcript_quality_status": status,
        "transcript_quality_score": score,
        "review_reasons": all_reasons,
        "emotion_status": emotion_status,
        "recommendation_allowed": status != "unusable",
        "evidence": {
            "alignment_coverage": round(alignment_coverage, 4),
            "unaligned_word_count": max(0, word_count - aligned_count),
            "mean_alignment_confidence": round(mean_alignment, 4),
            "automatic_transcription_confidence": round(auto_confidence, 4) if auto_confidence is not None else None,
            "local_source_agreement": round(source_agreement, 4) if source_agreement is not None else None,
            "confirmed_to_transcript_agreement": (
                round(reference_agreement, 4)
                if reference_agreement is not None
                else None
            ),
            "maximum_no_speech_probability": no_speech,
            "candidate_sources": candidate_evidence,
            "suspicious_repetition": repetition,
            "media_meta_terms": meta_terms,
            "neighbour_lexical_overlap": round(neighbour_overlap, 4),
            "numeric_pronunciation_ambiguous": numeric_ambiguity,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    args = parser.parse_args()
    project_directory, _, metadata = load_project(args.project_id)
    emotion_directory = project_directory / "working" / "analysis" / "emotion"
    context_path = emotion_directory / "contextual_english_phrase_inputs.json"
    if not context_path.exists():
        raise FileNotFoundError("Run prepare_project_emotion_context first.")
    context = json.loads(context_path.read_text(encoding="utf-8"))
    automatic_value = metadata.get("outputs", {}).get("automatic_transcript")
    automatic = json.loads(resolve_project_path(automatic_value).read_text(encoding="utf-8")) if automatic_value else {}
    corrected_value = metadata.get("outputs", {}).get("corrected_lyrics")
    corrected_path = resolve_project_path(corrected_value) if corrected_value else None
    correction_stage = metadata.get("stages", {}).get("lyrics_correction", {}).get("status")
    has_corrected = bool(corrected_path and corrected_path.exists() and corrected_path.read_text(encoding="utf-8").strip())
    lyrics_source = "corrected" if has_corrected and correction_stage == "completed" else "automatic"

    phrases = []
    for record in context.get("phrases", []):
        candidates = [
            candidate_phrase_evidence(candidate, float(record["start_time_s"]), float(record["end_time_s"]))
            for candidate in automatic.get("candidates", [])
        ]
        phrases.append(assess_phrase(record, lyrics_source, candidates))
    counts = {status: sum(item["transcript_quality_status"] == status for item in phrases) for status in TRANSCRIPT_QUALITY_STATUSES}
    result = {
        "schema_version": 1,
        "status": "experimental_quality_gate",
        "project_id": args.project_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lyrics_source": lyrics_source,
        "quality_distribution": counts,
        "policy": {
            "corrected_lyrics_authoritative": True,
            "verified_emotion_status": "final",
            "likely_correct_or_needs_review_emotion_status": "provisional",
            "unusable_emotion_status": "blocked",
            "unusable_recommendation_allowed": False,
        },
        "phrases": phrases,
    }
    output_path = emotion_directory / "lyric_quality_gate.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Lyrics source: {lyrics_source}")
    print(f"Quality distribution: {counts}")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
