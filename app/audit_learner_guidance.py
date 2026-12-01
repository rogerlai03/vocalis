"""Aggregate Stage 5F learner-guidance quality diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from app.generate_learner_guidance import load_json, normalized_text, word_count
from app.project_workflow import PROJECT_ROOT, atomic_write_json, utc_now


DEFAULT_PROJECTS = (
    "2002_143138",
    "alan_walker_alone_demo",
    "bruno_mars_count_on_me_official_lyric_video_104046",
    "bruno_mars_talking_to_the_moon_official_lyric_video_144222",
    "can_t_help_falling_in_love_elvis_presley_boyce_avenue_acoust_144045",
)
ARTIFACT_RELATIVE_PATH = Path(
    "working/analysis/guidance/learner_v1/learner_guidance_v1.json"
)
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/evaluation/stage5f_learner_guidance_quality_audit.json"
)


def audit_documents(documents: list[dict[str, Any]]) -> dict[str, Any]:
    phrases = [
        {**phrase, "project_id": document["project_id"]}
        for document in documents
        for phrase in document.get("phrases", [])
    ]
    intention_counts = Counter(
        phrase["emotional_intention"] for phrase in phrases
    )
    detected = [
        phrase
        for phrase in phrases
        if phrase["detected_vocal_approach"].get("model_label")
    ]
    recommended = [
        phrase for phrase in phrases if phrase.get("recommendation")
    ]
    fallback = [
        phrase
        for phrase in phrases
        if phrase["overall_confidence"] == "insufficient_evidence"
    ]
    repeated = [
        phrase
        for phrase in phrases
        if phrase["repeat"].get("repeated_from_phrase_id")
    ]
    consistent = [
        phrase
        for phrase in repeated
        if phrase["repeat"].get("same_core_guidance")
    ]
    unsupported_claims = [
        {
            "project_id": phrase["project_id"],
            "phrase_id": phrase["phrase_id"],
            "reason": "important_word_absent_from_context",
            "word": word,
        }
        for phrase in phrases
        for word in phrase["important_words"]
        if normalized_text(word) not in normalized_text(
            " ".join(
                filter(
                    None,
                    [
                        phrase.get("previous_phrase"),
                        phrase.get("lyric_text"),
                        phrase.get("next_phrase"),
                    ],
                )
            )
        )
    ]
    lengths = [
        sum(word_count(item) for item in phrase["suggested_approach"])
        + word_count(phrase["why_this_fits"])
        for phrase in phrases
    ]
    instructions = Counter(
        instruction
        for phrase in phrases
        for instruction in phrase["suggested_approach"]
    )
    examples: list[dict[str, Any]] = []
    seen_examples: set[tuple[str, str]] = set()
    example_groups = (
        [phrase for phrase in phrases if phrase["important_words"]],
        detected,
        recommended,
        [phrase for phrase in phrases if phrase["short_vocalisation"]],
        fallback,
        phrases,
    )
    for group in example_groups:
        for phrase in group:
            key = (phrase["project_id"], phrase["phrase_id"])
            if key in seen_examples:
                continue
            seen_examples.add(key)
            examples.append(
                {
                    "project_id": phrase["project_id"],
                    "phrase_id": phrase["phrase_id"],
                    "lyric_text": phrase["lyric_text"],
                    "emotional_intention": phrase[
                        "emotional_intention"
                    ],
                    "important_words": phrase["important_words"],
                    "detected_vocal_approach": phrase[
                        "detected_vocal_approach"
                    ]["label"],
                    "suggested_approach": phrase[
                        "suggested_approach"
                    ],
                    "why_this_fits": phrase["why_this_fits"],
                    "overall_confidence": phrase[
                        "overall_confidence"
                    ],
                }
            )
            if len(examples) == 10:
                break
        if len(examples) == 10:
            break
    return {
        "schema_version": 1,
        "audit_id": "stage5f_learner_guidance_quality_audit_v1",
        "created_at_utc": utc_now(),
        "project_ids": [document["project_id"] for document in documents],
        "project_count": len(documents),
        "phrase_count": len(phrases),
        "emotional_intention_distribution": dict(intention_counts),
        "phrases_with_detected_techniques": len(detected),
        "phrases_with_optional_recommendations": len(recommended),
        "phrases_using_insufficient_evidence_fallback": len(fallback),
        "repeated_phrase_count": len(repeated),
        "repeated_phrase_consistent_count": len(consistent),
        "repeated_phrase_consistency_rate": round(
            len(consistent) / len(repeated), 4
        ) if repeated else 1.0,
        "unsupported_claim_count": len(unsupported_claims),
        "unsupported_claims": unsupported_claims,
        "average_guidance_word_count": round(
            sum(lengths) / len(lengths), 2
        ) if lengths else 0.0,
        "representative_examples": examples[:10],
        "repetitive_wording": [
            {"text": text, "count": count}
            for text, count in instructions.most_common(12)
            if count > 1
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_ids", nargs="*", default=DEFAULT_PROJECTS)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    arguments = parser.parse_args()
    documents = []
    for project_id in arguments.project_ids:
        path = PROJECT_ROOT / "data/projects" / project_id / ARTIFACT_RELATIVE_PATH
        documents.append(load_json(path))
    report = audit_documents(documents)
    atomic_write_json(arguments.output, report)
    print(f"Projects: {report['project_count']}")
    print(f"Phrases: {report['phrase_count']}")
    print(f"Unsupported claims: {report['unsupported_claim_count']}")
    print(f"Created: {arguments.output}")


if __name__ == "__main__":
    main()
