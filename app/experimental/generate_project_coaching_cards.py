from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "app" / "config" / "coaching_explanations.json"
SOURCE_FILENAME = "technique_recommendations_stage5b1_experimental.json"
OUTPUT_FILENAME = "coaching_cards_stage5c_experimental.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def words(text: str) -> list[str]:
    return text.split()


def enforce_word_limit(text: str, limit: int) -> str:
    tokens = words(text.strip())
    if len(tokens) <= limit:
        return " ".join(tokens)
    return " ".join(tokens[:limit]).rstrip(".,;:") + "…"


def lexical_tokens(text: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z']+", text)]


def nonlexical_evidence(
    phrase: dict[str, Any], recommendations: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    rule = config["nonlexical_vocalisations"]
    tokens = lexical_tokens(str(phrase.get("lyrics", "")))
    vocabulary = set(rule["tokens"])
    ratio = sum(token in vocabulary for token in tokens) / len(tokens) if tokens else 1.0
    predominant = ratio >= float(rule["predominant_ratio"])
    musical = recommendations[0].get("musical_evidence", {}) if recommendations else {}
    duration = float(musical.get("phrase_duration_s") or 0.0)
    coverage = float(musical.get("note_coverage_ratio") or 0.0)
    best_score = max(
        (float(item.get("final_suitability_score") or 0.0) for item in recommendations),
        default=0.0,
    )
    meaningful = (
        duration >= float(rule["minimum_phrase_duration_s"])
        and coverage >= float(rule["minimum_note_coverage_ratio"])
        and best_score >= float(rule["minimum_source_recommendation_score"])
    )
    return {
        "predominantly_nonlexical": predominant,
        "nonlexical_ratio": round(ratio, 4),
        "meaningful_evidence": meaningful,
        "phrase_duration_s": duration,
        "note_coverage_ratio": coverage,
        "best_source_recommendation_score": best_score,
    }


def display_emotion(emotion_evidence: dict[str, Any]) -> str:
    value = str(emotion_evidence.get("primary_emotion") or "ambiguous")
    return value.replace("neutral_or_ambiguous", "ambiguous").replace("_", " ")


def target_label(recommendation: dict[str, Any]) -> str:
    target_type = str(recommendation.get("target_type") or "phrase")
    target_text = str(recommendation.get("target") or "the phrase").strip()
    if target_type == "word":
        return f'the word “{target_text}”'
    if target_type == "syllable":
        return f'the syllable “{target_text}”'
    if target_type == "note":
        return f'the note {target_text}'
    excerpt = " ".join(target_text.split()[:4])
    return f'the phrase beginning “{excerpt}”'


def why_template_key(recommendation: dict[str, Any]) -> str:
    technique = str(recommendation.get("technique_id") or "")
    requirement = str((recommendation.get("musical_evidence") or {}).get("requirement") or "")
    target_type = str(recommendation.get("target_type") or "")
    if technique in {"crescendo", "decrescendo"}:
        return "dynamic_shape"
    if technique == "portamento_glide":
        return "pitch_movement"
    if target_type == "word" and "onset" in technique:
        return "word_onset"
    if target_type == "note" or requirement == "sustained_note":
        return "sustained_note"
    if target_type == "phrase":
        return "phrase"
    return "default"


def interpretation_basis(phrase: dict[str, Any], recommendation: dict[str, Any]) -> dict[str, Any]:
    semantic = recommendation.get("semantic_evidence") or {}
    lyrics = str(phrase.get("lyrics") or "")
    cues = semantic.get("matched_semantic_cues") or {}
    return {
        "framing": "plausible_reading_not_author_intent",
        "primary_emotion": (recommendation.get("emotion_evidence") or {}).get("primary_emotion"),
        "secondary_emotions": (recommendation.get("emotion_evidence") or {}).get("secondary_emotions", []),
        "salient_words": recommendation.get("salient_word_evidence", []),
        "semantic_cues": cues,
        "rhetorical_question": "?" in lyrics,
        "contrast_present": bool(cues.get("contrast")),
        "repetition_present": bool(cues.get("repetition")),
    }


def build_text(
    phrase: dict[str, Any], recommendation: dict[str, Any], config: dict[str, Any], nonlexical: bool
) -> dict[str, str]:
    evidence = recommendation.get("emotion_evidence") or {}
    emotion_key = str(evidence.get("primary_emotion") or "default")
    emotion = display_emotion(evidence)
    emotion_wording = config.get("emotion_wording", {}).get(
        emotion_key, config.get("emotion_wording", {}).get("default", emotion)
    )
    limits = config["word_limits"]
    if nonlexical:
        feeling = config["nonlexical_templates"]["feeling"]
        image = config["nonlexical_templates"]["image"]
    else:
        feeling = config["feeling_templates"].get(
            emotion_key, config["feeling_templates"]["default"]
        )
        image = config["image_templates"].get(
            emotion_key, config["image_templates"]["default"]
        )
    technique_id = str(recommendation["technique_id"])
    technique_name = str(recommendation["user_facing_technique_name"])
    instruction = config["technique_instructions"].get(
        technique_id,
        "Use {technique} on {target}, applying it gently without changing the written pitch or rhythm.",
    )
    try_text = instruction.format(technique=technique_name, target=target_label(recommendation))
    musical = recommendation.get("musical_evidence") or {}
    why_template = config["why_templates"].get(
        why_template_key(recommendation), config["why_templates"]["default"]
    )
    why_text = why_template.format(
        emotion=emotion_wording,
        technique=technique_name,
        phrase_duration_s=f"{float(musical.get('phrase_duration_s') or 0.0):.2f}",
        maximum_note_duration_s=f"{float(musical.get('maximum_note_duration_s') or 0.0):.2f}",
        pitch_range_semitones=int(round(float(musical.get("pitch_range_semitones") or 0.0))),
    )
    return {
        "feeling": enforce_word_limit(feeling, int(limits["feeling"])),
        "image": enforce_word_limit(image, int(limits["image"])),
        "try": enforce_word_limit(try_text, int(limits["try"])),
        "why": enforce_word_limit(why_text, int(limits["why"])),
    }


def nested_technique(
    phrase: dict[str, Any], recommendation: dict[str, Any], config: dict[str, Any], kind: str
) -> dict[str, Any]:
    text = build_text(phrase, recommendation, config, nonlexical=False)
    result = {
        "technique_id": recommendation["technique_id"],
        "technique_name": recommendation["user_facing_technique_name"],
        "recommendation_rank": recommendation["rank"],
        "relationship": recommendation["relationship"],
        "target_type": recommendation.get("target_type"),
        "target_text": recommendation.get("target"),
        "try": text["try"],
        "why": text["why"],
        "source_recommendation_score": recommendation["final_suitability_score"],
    }
    if kind == "alternative":
        result["combination_instruction"] = "Use this as an alternative, not simultaneously with the primary technique."
    else:
        reason = str(recommendation.get("combination_reason") or "")
        mode = "sequential" if "follow" in reason.lower() or "then" in reason.lower() else "simultaneous"
        result["combination_mode"] = mode
        adverb = "sequentially" if mode == "sequential" else "simultaneously"
        result["combination_instruction"] = (
            f"Combine {adverb}: {reason}"
            if reason
            else f"Combine {adverb} with the primary technique."
        )
    return result


def build_card(
    project_id: str,
    phrase: dict[str, Any],
    recommendation: dict[str, Any],
    config: dict[str, Any],
    nonlexical: bool,
) -> dict[str, Any]:
    text = build_text(phrase, recommendation, config, nonlexical)
    return {
        "project_id": project_id,
        "phrase_id": phrase["phrase_id"],
        "lyrics": phrase["lyrics"],
        "technique_id": recommendation["technique_id"],
        "technique_name": recommendation["user_facing_technique_name"],
        "recommendation_rank": recommendation["rank"],
        "relationship": recommendation["relationship"],
        "target_type": recommendation.get("target_type"),
        "target_text": recommendation.get("target"),
        "target_start_time_s": recommendation.get("target_start_time_s"),
        "target_end_time_s": recommendation.get("target_end_time_s"),
        **text,
        "alternative": None,
        "compatible_addition": None,
        "interpretation_basis": interpretation_basis(phrase, recommendation),
        "emotion_evidence": copy.deepcopy(recommendation.get("emotion_evidence") or {}),
        "musical_evidence": copy.deepcopy(recommendation.get("musical_evidence") or {}),
        "source_recommendation_score": recommendation["final_suitability_score"],
        "provisional": bool(recommendation.get("provisional") or phrase.get("provisional")),
        "manual_review_recommended": bool(
            recommendation.get("provisional")
            or phrase.get("provisional")
            or phrase.get("transcript_quality_status") not in {"verified", "likely_correct"}
            or phrase.get("emotion_status") not in {"final", "provisional"}
        ),
    }


def source_evidence(recommendations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "technique_id": item.get("technique_id"),
            "technique_name": item.get("user_facing_technique_name"),
            "recommendation_rank": item.get("rank"),
            "relationship": item.get("relationship"),
            "target_type": item.get("target_type"),
            "target": item.get("target"),
            "target_start_time_s": item.get("target_start_time_s"),
            "target_end_time_s": item.get("target_end_time_s"),
            "source_recommendation_score": item.get("final_suitability_score"),
            "alternative_to": item.get("alternative_to"),
            "can_combine": item.get("can_combine"),
            "combination_reason": item.get("combination_reason"),
        }
        for item in recommendations
    ]


def condense_phrase(
    project_id: str, phrase: dict[str, Any], config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recommendations = sorted(
        list(phrase.get("recommendations") or []), key=lambda item: int(item.get("rank") or 999)
    )
    diagnostic = {
        "source_recommendation_count": len(recommendations),
        "visible_technique_count": 0,
        "condensed": False,
        "suppression_reason": None,
        "nonlexical_evidence": nonlexical_evidence(phrase, recommendations, config),
    }
    if (
        not phrase.get("recommendation_allowed", False)
        or phrase.get("emotion_status") == "blocked"
        or phrase.get("transcript_quality_status") == "unusable"
    ):
        diagnostic["suppression_reason"] = "recommendations_blocked_or_unusable"
        return [], diagnostic
    if not recommendations:
        diagnostic["suppression_reason"] = "no_stage5b1_recommendations"
        return [], diagnostic
    nonlexical = diagnostic["nonlexical_evidence"]
    if nonlexical["predominantly_nonlexical"] and not nonlexical["meaningful_evidence"]:
        diagnostic["suppression_reason"] = "weak_nonlexical_phrase"
        return [], diagnostic

    primary = [item for item in recommendations if item.get("relationship") == "primary"]
    alternatives = [item for item in recommendations if item.get("relationship") == "alternative"]
    compatible = [item for item in recommendations if item.get("relationship") == "compatible"]
    anchors = primary[: int(config["presentation"]["maximum_primary_cards_per_phrase"])]
    if not anchors:
        anchors = recommendations[:1]
    cards = [
        build_card(project_id, phrase, item, config, nonlexical["predominantly_nonlexical"])
        for item in anchors
    ]

    visible = len(cards)
    if cards and visible < int(config["presentation"]["maximum_visible_techniques_per_phrase"]):
        addition: dict[str, Any] | None = None
        addition_kind = ""
        if compatible:
            addition, addition_kind = compatible[0], "compatible"
        elif alternatives:
            addition, addition_kind = alternatives[0], "alternative"
        if addition is not None:
            field = "compatible_addition" if addition_kind == "compatible" else "alternative"
            cards[0][field] = nested_technique(phrase, addition, config, addition_kind)
            visible += 1

    diagnostic["visible_technique_count"] = visible
    diagnostic["condensed"] = len(recommendations) > visible
    return cards, diagnostic


def generate_document(
    source: dict[str, Any], source_path: Path, config: dict[str, Any]
) -> dict[str, Any]:
    started = time.perf_counter()
    project_id = str(source["project_id"])
    phrase_outputs: list[dict[str, Any]] = []
    all_cards: list[dict[str, Any]] = []
    suppressed = Counter()
    relationships = Counter()
    targets = Counter()
    condensed_count = 0
    for phrase in source.get("phrases", []):
        cards, diagnostic = condense_phrase(project_id, phrase, config)
        if diagnostic["suppression_reason"]:
            suppressed[diagnostic["suppression_reason"]] += 1
        condensed_count += int(diagnostic["condensed"])
        for card in cards:
            relationships["primary"] += 1
            targets[str(card.get("target_type") or "unknown")] += 1
            if card.get("alternative"):
                relationships["alternative"] += 1
            if card.get("compatible_addition"):
                relationships["compatible"] += 1
        all_cards.extend(cards)
        phrase_outputs.append(
            {
                "phrase_id": phrase.get("phrase_id"),
                "lyrics": phrase.get("lyrics"),
                "transcript_quality_status": phrase.get("transcript_quality_status"),
                "emotion_status": phrase.get("emotion_status"),
                "source_recommendations": source_evidence(phrase.get("recommendations") or []),
                "coaching_cards": cards,
                "presentation_diagnostic": diagnostic,
            }
        )
    return {
        "schema_version": 1,
        "status": "experimental",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "generation": {
            "method": config["generation_method"],
            "template_version": config["template_version"],
            "configuration_id": config["configuration_id"],
            "configuration_path": relative_path(CONFIG_PATH),
            "source_stage5b1_output_path": relative_path(source_path),
            "source_stage5b1_sha256": sha256_file(source_path),
        },
        "summary": {
            "phrase_count": len(source.get("phrases", [])),
            "phrases_with_coaching_cards": sum(bool(item["coaching_cards"]) for item in phrase_outputs),
            "primary_card_count": relationships["primary"],
            "alternative_count": relationships["alternative"],
            "compatible_addition_count": relationships["compatible"],
            "target_distribution": dict(sorted(targets.items())),
            "suppression_reasons": dict(sorted(suppressed.items())),
            "condensed_phrase_count": condensed_count,
            "source_recommendation_count": sum(
                len(item["source_recommendations"]) for item in phrase_outputs
            ),
            "visible_technique_count": sum(
                item["presentation_diagnostic"]["visible_technique_count"] for item in phrase_outputs
            ),
        },
        "runtime_seconds": round(time.perf_counter() - started, 4),
        "phrases": phrase_outputs,
        "cards": all_cards,
        "limitations": [
            "The cards are deterministic explanations of frozen Stage 5B.1 selections, not pedagogical ground truth.",
            "Interpretations are plausible readings and do not assert songwriter intent.",
            "No user range, skill, or detailed safety profile is considered at this stage.",
        ],
    }


def resolve_source(project_id: str) -> Path:
    path = (
        PROJECT_ROOT
        / "data"
        / "projects"
        / project_id
        / "working"
        / "analysis"
        / "recommendations"
        / SOURCE_FILENAME
    )
    if not path.exists():
        raise FileNotFoundError(f"Stage 5B.1 source not found: {path}")
    return path


def run(project_id: str, output_path: Path | None = None) -> Path:
    source_path = resolve_source(project_id)
    source_hash_before = sha256_file(source_path)
    project_json = PROJECT_ROOT / "data" / "projects" / project_id / "project.json"
    project_hash_before = sha256_file(project_json) if project_json.exists() else None
    config = load_json(CONFIG_PATH)
    document = generate_document(load_json(source_path), source_path, config)
    output = output_path or (
        source_path.parent / "coaching" / OUTPUT_FILENAME
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if sha256_file(source_path) != source_hash_before:
        raise RuntimeError("Frozen Stage 5B.1 source changed during coaching-card generation.")
    if project_hash_before and sha256_file(project_json) != project_hash_before:
        raise RuntimeError("Production project.json changed during coaching-card generation.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Stage 5C coaching cards.")
    parser.add_argument("project_id")
    arguments = parser.parse_args()
    output = run(arguments.project_id)
    document = load_json(output)
    summary = document["summary"]
    print(f"Project: {document['project_id']}")
    print(f"Phrases with cards: {summary['phrases_with_coaching_cards']}")
    print(f"Primary cards: {summary['primary_card_count']}")
    print(f"Alternatives: {summary['alternative_count']}")
    print(f"Compatible additions: {summary['compatible_addition_count']}")
    print(f"Condensed phrases: {summary['condensed_phrase_count']}")
    print(f"Suppression reasons: {summary['suppression_reasons']}")
    print(f"Runtime: {document['runtime_seconds']:.4f}s")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
