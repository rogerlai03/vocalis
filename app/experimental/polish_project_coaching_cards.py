from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from app.experimental.generate_project_coaching_cards import enforce_word_limit
from app.learner_why_explanations import (
    grounded_target_text,
    learner_why_explanation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "app" / "config" / "coaching_presentation.json"
TAXONOMY_PATH = PROJECT_ROOT / "app" / "config" / "recommendation_techniques.json"
STAGE5B1_FILENAME = "technique_recommendations_stage5b1_experimental.json"
STAGE5C_FILENAME = "coaching_cards_stage5c_experimental.json"
OUTPUT_FILENAME = "coaching_cards_stage5c1_presentation.json"
REPORT_FILENAME = "wording_quality_report_stage5c1.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_lyrics(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def midi_to_note_name(midi_value: int) -> str:
    names = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
    return f"{names[midi_value % 12]}{midi_value // 12 - 1}"


def overlap_duration(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def aligned_target_word(
    recommendation: dict[str, Any], emotion_phrase: dict[str, Any]
) -> dict[str, Any] | None:
    start = recommendation.get("target_start_time_s")
    end = recommendation.get("target_end_time_s")
    if start is None or end is None:
        return None
    candidates = []
    for word in emotion_phrase.get("aligned_words", []):
        word_start = word.get("start_time_s")
        word_end = word.get("end_time_s")
        if word_start is None or word_end is None:
            continue
        overlap = overlap_duration(float(start), float(end), float(word_start), float(word_end))
        if overlap > 0:
            candidates.append((overlap, float(word.get("alignment_score") or 0.0), word))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def short_excerpt(text: str, maximum_words: int = 6) -> str:
    tokens = text.strip().split()
    excerpt = " ".join(tokens[:maximum_words])
    return excerpt + ("…" if len(tokens) > maximum_words else "")


def readable_target(
    recommendation: dict[str, Any], emotion_phrase: dict[str, Any]
) -> dict[str, Any]:
    target_type = str(recommendation.get("target_type") or "phrase")
    raw_target = str(recommendation.get("target") or "").strip()
    if target_type in {"word", "syllable"} and raw_target:
        return {
            "label": raw_target,
            "spoken_label": f"“{raw_target}”",
            "source": f"aligned_{target_type}",
        }
    if target_type == "note":
        word = aligned_target_word(recommendation, emotion_phrase)
        if word:
            label = str(word["word"])
            return {
                "label": label,
                "spoken_label": f"“{label}”",
                "source": "overlapping_aligned_word",
            }
        match = re.search(r"MIDI\s+(\d+)", raw_target, re.IGNORECASE)
        if match:
            note_name = midi_to_note_name(int(match.group(1)))
            return {
                "label": note_name,
                "spoken_label": f"the sustained {note_name}",
                "source": "musical_note_name",
            }
    lyrics = str(emotion_phrase.get("lyrics") or "")
    if lyrics:
        excerpt = short_excerpt(lyrics)
        return {
            "label": excerpt,
            "spoken_label": f"the line “{excerpt}”",
            "source": "short_lyric_excerpt",
        }
    start = float(recommendation.get("target_start_time_s") or 0.0)
    end = float(recommendation.get("target_end_time_s") or start)
    label = f"{start:.1f}–{end:.1f} seconds"
    return {
        "label": label,
        "spoken_label": f"the phrase around {label}",
        "source": "phrase_timestamp",
    }


def taxonomy_index(taxonomy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["internal_id"]: item for item in taxonomy["techniques"]}


def mutually_compatible(
    first_id: str, second_id: str, techniques: dict[str, dict[str, Any]]
) -> bool:
    first = techniques.get(first_id, {})
    second = techniques.get(second_id, {})
    return (
        second_id in first.get("compatible_techniques", [])
        and first_id in second.get("compatible_techniques", [])
        and second_id not in first.get("conflicting_techniques", [])
        and first_id not in second.get("conflicting_techniques", [])
    )


def explicitly_conflicting(
    first_id: str, second_id: str, techniques: dict[str, dict[str, Any]]
) -> bool:
    first = techniques.get(first_id, {})
    second = techniques.get(second_id, {})
    return (
        second_id in first.get("conflicting_techniques", [])
        or first_id in second.get("conflicting_techniques", [])
    )


def semantic_cue(recommendation: dict[str, Any]) -> str | None:
    cues = (recommendation.get("semantic_evidence") or {}).get("matched_semantic_cues") or {}
    for cue in (
        "longing",
        "distance",
        "vulnerability",
        "contrast",
        "certainty",
        "negation",
        "intensity",
    ):
        if cues.get(cue):
            return cue
    return None


def salient_word(recommendation: dict[str, Any]) -> str | None:
    items = recommendation.get("salient_word_evidence") or []
    if not items:
        return None
    strongest = max(items, key=lambda item: float(item.get("salience_score") or 0.0))
    return str(strongest.get("word") or "").strip() or None


def improved_interpretation(
    phrase: dict[str, Any],
    recommendation: dict[str, Any],
    config: dict[str, Any],
    repeated_unchanged: bool,
) -> tuple[str, str, dict[str, Any]]:
    lyrics = str(phrase.get("lyrics") or "")
    cue = semantic_cue(recommendation)
    salient = salient_word(recommendation)
    contextual = phrase.get("contextual_input") or {}
    basis = {
        "question": "?" in lyrics,
        "semantic_cue": cue,
        "salient_word": salient,
        "previous_phrase": contextual.get("previous_phrase"),
        "next_phrase": contextual.get("next_phrase"),
        "repeated_core_guidance": repeated_unchanged,
    }
    if repeated_unchanged:
        feeling = config["repeat_templates"]["feeling"]
        image = config["repeat_templates"]["image"]
    elif "?" in lyrics:
        feeling = config["question_templates"]["feeling"]
        image = config["question_templates"]["image"]
    elif cue and cue in config["semantic_cue_feelings"]:
        feeling = config["semantic_cue_feelings"][cue]
        image = config["semantic_cue_images"][cue]
    elif salient:
        feeling = f"The line may suggest emotion gathering around “{salient}”."
        image = f"One possible image is pausing on “{salient}” as the thought becomes clearer."
    else:
        feeling = str(phrase.get("base_card", {}).get("feeling") or "")
        image = str(phrase.get("base_card", {}).get("image") or "")
    limits = config["word_limits"]
    return (
        enforce_word_limit(feeling, int(limits["feeling"])),
        enforce_word_limit(image, int(limits["image"])),
        basis,
    )


def musical_reason(
    recommendation: dict[str, Any], target: dict[str, Any], config: dict[str, Any]
) -> str:
    emotion = (
        (recommendation.get("emotion_evidence") or {}).get("primary_emotion")
        or "ambiguous"
    )
    text = learner_why_explanation(
        emotion_label=emotion,
        technique_name=recommendation["user_facing_technique_name"],
        target_text=grounded_target_text(target),
    )
    return enforce_word_limit(text, int(config["word_limits"]["why"]))


def primary_display_card(
    phrase: dict[str, Any],
    recommendation: dict[str, Any],
    emotion_phrase: dict[str, Any],
    config: dict[str, Any],
    repeated_unchanged: bool,
) -> dict[str, Any]:
    target = readable_target(recommendation, emotion_phrase)
    phrase_with_base = dict(emotion_phrase)
    phrase_with_base["base_card"] = phrase.get("base_card") or {}
    feeling, image, interpretation = improved_interpretation(
        phrase_with_base, recommendation, config, repeated_unchanged
    )
    template = config["technique_try_templates"].get(
        recommendation["technique_id"],
        "Use {technique} on {target}, keeping the written pitch and rhythm clear.",
    )
    try_text = template.format(
        technique=recommendation["user_facing_technique_name"],
        target=target["spoken_label"],
    )
    why_text = musical_reason(recommendation, target, config)
    if repeated_unchanged:
        try_text = (
            f"Repeat the earlier {recommendation['user_facing_technique_name']} "
            f"approach on {target['spoken_label']}."
        )
        emotion = (
            (recommendation.get("emotion_evidence") or {}).get("primary_emotion")
            or "ambiguous"
        )
        why_text = learner_why_explanation(
            emotion_label=emotion,
            technique_name=recommendation["user_facing_technique_name"],
            target_text=grounded_target_text(target),
        )
    return {
        "target": target["label"],
        "target_source": target["source"],
        "technique": recommendation["user_facing_technique_name"],
        "feeling": feeling,
        "image": image,
        "try": enforce_word_limit(try_text, int(config["word_limits"]["try"])),
        "why": enforce_word_limit(why_text, int(config["word_limits"]["why"])),
        "alternative": None,
        "compatible_addition": None,
        "interpretation_basis": interpretation,
    }


def combination_instruction(
    primary: dict[str, Any],
    addition: dict[str, Any],
    target: dict[str, Any],
    config: dict[str, Any],
) -> str:
    pair = f"{primary['technique_id']}+{addition['technique_id']}"
    template = config["combination_templates"].get(pair)
    if template:
        return template.format(target=target["spoken_label"])
    return (
        f"Maintain {primary['user_facing_technique_name']} while adding "
        f"{addition['user_facing_technique_name']} through {target['spoken_label']}."
    )


def alternative_instruction(
    recommendation: dict[str, Any], target: dict[str, Any], config: dict[str, Any]
) -> str:
    template = config["alternative_templates"].get(
        recommendation["technique_id"], config["alternative_templates"]["default"]
    )
    return template.format(
        technique=recommendation["user_facing_technique_name"],
        target=target["spoken_label"],
    )


def context_changed(
    current: dict[str, Any], earlier: dict[str, Any], config: dict[str, Any]
) -> bool:
    repeat_config = config["repeat_detection"]
    if current.get("technique_id") != earlier.get("technique_id"):
        return True
    current_emotion = (current.get("emotion_evidence") or {}).get("primary_emotion")
    earlier_emotion = (earlier.get("emotion_evidence") or {}).get("primary_emotion")
    if current_emotion != earlier_emotion:
        return True
    current_music = current.get("musical_evidence") or {}
    earlier_music = earlier.get("musical_evidence") or {}
    duration = float(current_music.get("phrase_duration_s") or 0.0)
    earlier_duration = float(earlier_music.get("phrase_duration_s") or 0.0)
    relative_change = abs(duration - earlier_duration) / max(earlier_duration, 0.001)
    if relative_change > float(repeat_config["maximum_duration_relative_change"]):
        return True
    note_change = abs(
        float(current_music.get("maximum_note_duration_s") or 0.0)
        - float(earlier_music.get("maximum_note_duration_s") or 0.0)
    )
    if note_change > float(repeat_config["maximum_note_duration_change_s"]):
        return True
    pitch_change = abs(
        float(current_music.get("pitch_range_semitones") or 0.0)
        - float(earlier_music.get("pitch_range_semitones") or 0.0)
    )
    return pitch_change > float(repeat_config["maximum_pitch_range_change_semitones"])


def selected_recommendations(phrase: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        list(phrase.get("recommendations") or []),
        key=lambda item: (
            int(item.get("rank") or 999),
            -float(item.get("final_suitability_score") or 0.0),
        ),
    )


def find_repeat(
    lyrics: str, prior: list[dict[str, Any]], minimum_similarity: float
) -> dict[str, Any] | None:
    normalized = normalize_lyrics(lyrics)
    if not normalized:
        return None
    best = None
    best_score = 0.0
    for item in prior:
        score = SequenceMatcher(None, normalized, item["normalized_lyrics"]).ratio()
        if score >= minimum_similarity and score > best_score:
            best, best_score = item, score
    if best:
        return {**best, "similarity": round(best_score, 4)}
    return None


def user_facing_strings(display: dict[str, Any]) -> list[str]:
    values = [
        display.get("target"),
        display.get("technique"),
        display.get("feeling"),
        display.get("image"),
        display.get("try"),
        display.get("why"),
    ]
    for field in ("alternative", "compatible_addition"):
        nested = display.get(field)
        if nested:
            values.extend([nested.get("technique"), nested.get("instruction")])
    return [str(value) for value in values if value]


def wording_quality_report(
    project_id: str,
    phrases: list[dict[str, Any]],
    techniques: dict[str, dict[str, Any]],
    source_paths: dict[str, str],
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    sentence_counts: Counter[str] = Counter()
    full_card_counts: Counter[str] = Counter()
    for phrase in phrases:
        display = phrase.get("display_card")
        if not display:
            continue
        strings = user_facing_strings(display)
        joined = " ".join(strings)
        for field in ("feeling", "image", "try", "why"):
            sentence_counts[str(display.get(field) or "")] += 1
        signature = json.dumps(
            {key: display.get(key) for key in ("feeling", "image", "try", "why")},
            sort_keys=True,
        )
        full_card_counts[signature] += 1
        if re.search(r"\bMIDI\s*\d+\b", joined, re.IGNORECASE):
            issues.append({"phrase_id": phrase["phrase_id"], "type": "raw_midi_in_display"})
        if re.search(r"\b(?:note|line|phrase)_\d+\b", joined, re.IGNORECASE):
            issues.append({"phrase_id": phrase["phrase_id"], "type": "internal_id_in_display"})
        if re.search(
            r"\b(?:normalized_emotion_scores|observed_probability|final_suitability_score)\b",
            joined,
            re.IGNORECASE,
        ):
            issues.append(
                {"phrase_id": phrase["phrase_id"], "type": "raw_probability_name_in_display"}
            )
        if display["target"].lower() not in display["try"].lower():
            issues.append({"phrase_id": phrase["phrase_id"], "type": "missing_target_reference"})
        if display["technique"].lower() not in display["try"].lower():
            issues.append({"phrase_id": phrase["phrase_id"], "type": "vague_try_instruction"})
        compatible = display.get("compatible_addition")
        if compatible:
            primary_id = phrase["displayed_primary"]["technique_id"]
            addition_id = compatible["technique_id"]
            if not mutually_compatible(primary_id, addition_id, techniques):
                issues.append(
                    {
                        "phrase_id": phrase["phrase_id"],
                        "type": "incompatible_simultaneous_instruction",
                        "techniques": [primary_id, addition_id],
                    }
                )
        alternative = display.get("alternative")
        if alternative and "option" not in alternative["instruction"].lower():
            issues.append({"phrase_id": phrase["phrase_id"], "type": "alternative_not_optional"})
    duplicate_sentences = [
        {"text": text, "count": count}
        for text, count in sentence_counts.most_common()
        if text and count >= 3
    ]
    repeated_full_cards = [
        {"signature": signature, "count": count}
        for signature, count in full_card_counts.items()
        if count > 1
    ]
    issues.extend(
        {"type": "excessive_duplicate_wording", **item} for item in duplicate_sentences
    )
    issues.extend(
        {"type": "repeated_full_card", **item} for item in repeated_full_cards
    )
    return {
        "schema_version": 1,
        "status": "experimental",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "source_paths": source_paths,
        "summary": {
            "display_card_count": sum(bool(item.get("display_card")) for item in phrases),
            "issue_count": len(issues),
            "raw_midi_issue_count": sum(item["type"] == "raw_midi_in_display" for item in issues),
            "internal_id_issue_count": sum(item["type"] == "internal_id_in_display" for item in issues),
            "raw_probability_name_issue_count": sum(
                item["type"] == "raw_probability_name_in_display" for item in issues
            ),
            "duplicate_sentence_count": len(duplicate_sentences),
            "repeated_full_card_count": len(repeated_full_cards),
        },
        "duplicate_sentences": duplicate_sentences,
        "repeated_full_cards": repeated_full_cards,
        "issues": issues,
    }


def generate(project_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    recommendation_directory = (
        PROJECT_ROOT
        / "data"
        / "projects"
        / project_id
        / "working"
        / "analysis"
        / "recommendations"
    )
    stage5b1_path = recommendation_directory / STAGE5B1_FILENAME
    stage5c_path = recommendation_directory / "coaching" / STAGE5C_FILENAME
    project_json = PROJECT_ROOT / "data" / "projects" / project_id / "project.json"
    config = load_json(CONFIG_PATH)
    taxonomy = load_json(TAXONOMY_PATH)
    techniques = taxonomy_index(taxonomy)
    stage5b1 = load_json(stage5b1_path)
    stage5c = load_json(stage5c_path)
    emotion_path = PROJECT_ROOT / Path(stage5b1["source_paths"]["emotion"])
    emotion = load_json(emotion_path)
    emotion_by_phrase = {item["phrase_id"]: item for item in emotion["phrases"]}
    stage5c_by_phrase = {item["phrase_id"]: item for item in stage5c["phrases"]}
    prior_repeats: list[dict[str, Any]] = []
    phrase_outputs: list[dict[str, Any]] = []
    converted_targets = 0
    rewritten_compatible = 0
    rewritten_alternatives = 0
    condensed = 0
    reused = 0

    for source_phrase in stage5b1["phrases"]:
        phrase_id = source_phrase["phrase_id"]
        recommendations = selected_recommendations(source_phrase)
        emotion_phrase = emotion_by_phrase.get(phrase_id, {"lyrics": source_phrase["lyrics"]})
        base_phrase = stage5c_by_phrase.get(phrase_id, {})
        repeat = find_repeat(
            source_phrase["lyrics"],
            prior_repeats,
            float(config["repeat_detection"]["minimum_text_similarity"]),
        )
        primary = recommendations[0] if recommendations else None
        changed_context = True
        repeated_unchanged = False
        if repeat and primary and repeat.get("primary"):
            changed_context = context_changed(primary, repeat["primary"], config)
            repeated_unchanged = not changed_context
            reused += int(repeated_unchanged)

        display = None
        stage5c_cards = base_phrase.get("coaching_cards") or []
        if (
            primary
            and source_phrase.get("recommendation_allowed", False)
            and stage5c_cards
        ):
            phrase_for_display = dict(emotion_phrase)
            phrase_for_display["base_card"] = (
                base_phrase.get("coaching_cards") or [{}]
            )[0]
            display = primary_display_card(
                phrase_for_display,
                primary,
                emotion_phrase,
                config,
                repeated_unchanged,
            )
            target = readable_target(primary, emotion_phrase)
            converted_targets += int(primary.get("target_type") == "note")
            remaining = recommendations[1:]
            compatible = next(
                (
                    item
                    for item in remaining
                    if item.get("relationship") == "compatible"
                    and mutually_compatible(primary["technique_id"], item["technique_id"], techniques)
                ),
                None,
            )
            alternative = next(
                (
                    item
                    for item in remaining
                    if item.get("relationship") == "alternative"
                    or explicitly_conflicting(
                        primary["technique_id"], item["technique_id"], techniques
                    )
                ),
                None,
            )
            if compatible:
                compatible_target = readable_target(compatible, emotion_phrase)
                display["compatible_addition"] = {
                    "technique_id": compatible["technique_id"],
                    "technique": compatible["user_facing_technique_name"],
                    "instruction": enforce_word_limit(
                        combination_instruction(
                            primary, compatible, compatible_target, config
                        ),
                        25,
                    ),
                    "relationship_evidence": "mutual_taxonomy_compatibility_and_stage5b1_compatible",
                }
                rewritten_compatible += 1
            if alternative:
                alternative_target = readable_target(alternative, emotion_phrase)
                display["alternative"] = {
                    "technique_id": alternative["technique_id"],
                    "technique": alternative["user_facing_technique_name"],
                    "instruction": enforce_word_limit(
                        alternative_instruction(alternative, alternative_target, config),
                        25,
                    ),
                    "relationship_evidence": (
                        "stage5b1_alternative"
                        if alternative.get("relationship") == "alternative"
                        else "taxonomy_conflict"
                    ),
                }
                rewritten_alternatives += 1
            condensed += int(len(recommendations) > 1)

        phrase_output = {
            "project_id": project_id,
            "phrase_id": phrase_id,
            "lyrics": source_phrase["lyrics"],
            "start_time_s": source_phrase.get("start_time_s"),
            "end_time_s": source_phrase.get("end_time_s"),
            "repeated_from_phrase_id": repeat.get("phrase_id") if repeat else None,
            "repeat_similarity": repeat.get("similarity") if repeat else None,
            "same_core_guidance": repeated_unchanged,
            "changed_musical_context": changed_context if repeat else None,
            "displayed_primary": (
                {
                    "technique_id": primary["technique_id"],
                    "rank": primary["rank"],
                    "score": primary["final_suitability_score"],
                }
                if primary and display
                else None
            ),
            "display_card": display,
            "source_recommendations": copy.deepcopy(recommendations),
            "stage5c_evidence": copy.deepcopy(base_phrase),
        }
        phrase_outputs.append(phrase_output)
        prior_repeats.append(
            {
                "phrase_id": phrase_id,
                "normalized_lyrics": normalize_lyrics(source_phrase["lyrics"]),
                "primary": primary,
            }
        )

    source_paths = {
        "stage5b1": relative_path(stage5b1_path),
        "stage5c": relative_path(stage5c_path),
        "emotion": relative_path(emotion_path),
        "taxonomy": relative_path(TAXONOMY_PATH),
        "configuration": relative_path(CONFIG_PATH),
    }
    document = {
        "schema_version": 1,
        "status": "experimental",
        "project_id": project_id,
        "created_at_utc": utc_now(),
        "generation": {
            "method": "deterministic_stage5c1_presentation_polish",
            "presentation_version": config["presentation_version"],
            "configuration_id": config["configuration_id"],
            "source_paths": source_paths,
            "source_hashes": {
                "stage5b1": file_hash(stage5b1_path),
                "stage5c": file_hash(stage5c_path),
            },
        },
        "summary": {
            "display_card_count": sum(bool(item["display_card"]) for item in phrase_outputs),
            "phrases_condensed_to_one_primary": condensed,
            "repeated_phrases_reusing_core_guidance": reused,
            "technical_targets_converted": converted_targets,
            "compatible_instructions_rewritten": rewritten_compatible,
            "alternative_instructions_rewritten": rewritten_alternatives,
        },
        "runtime_seconds": round(time.perf_counter() - started, 4),
        "phrases": phrase_outputs,
        "limitations": [
            "This presentation layer does not change Stage 5B.1 selection, rank, or score.",
            "User-facing wording remains deterministic and has not been expert-evaluated.",
            "Repeated guidance is reused only when emotion, technique, duration, sustain, and pitch range remain similar.",
        ],
    }
    report = wording_quality_report(project_id, phrase_outputs, techniques, source_paths)
    return document, report


def run(project_id: str) -> tuple[Path, Path]:
    project_directory = PROJECT_ROOT / "data" / "projects" / project_id
    recommendation_directory = (
        project_directory / "working" / "analysis" / "recommendations"
    )
    protected = [
        project_directory / "project.json",
        recommendation_directory / STAGE5B1_FILENAME,
        recommendation_directory / "coaching" / STAGE5C_FILENAME,
    ]
    before = {path: file_hash(path) for path in protected}
    document, report = generate(project_id)
    output_directory = recommendation_directory / "coaching" / "stage5c1"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / OUTPUT_FILENAME
    report_path = output_directory / REPORT_FILENAME
    output_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    after = {path: file_hash(path) for path in protected}
    if before != after:
        raise RuntimeError("A protected Stage 5B.1, Stage 5C, or production file changed.")
    # Stage 5D is a presentation-only side artifact. Running it here keeps
    # future guidance workflows layered without adding or changing workflow
    # states, model predictions, or the frozen Stage 5C.1 output.
    from app.experimental.generate_layered_vocal_guidance import (
        run as run_layered_guidance,
    )

    run_layered_guidance(project_id)
    return output_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polish frozen Stage 5C cards into Stage 5C.1 display output."
    )
    parser.add_argument("project_id")
    arguments = parser.parse_args()
    output_path, report_path = run(arguments.project_id)
    document = load_json(output_path)
    summary = document["summary"]
    print(f"Project: {document['project_id']}")
    print(f"Display cards: {summary['display_card_count']}")
    print(f"Condensed phrases: {summary['phrases_condensed_to_one_primary']}")
    print(
        "Repeated guidance reused: "
        f"{summary['repeated_phrases_reusing_core_guidance']}"
    )
    print(f"Technical targets converted: {summary['technical_targets_converted']}")
    print(
        "Compatible instructions rewritten: "
        f"{summary['compatible_instructions_rewritten']}"
    )
    print(
        "Alternative instructions rewritten: "
        f"{summary['alternative_instructions_rewritten']}"
    )
    print(f"Output: {output_path}")
    print(f"Quality report: {report_path}")


if __name__ == "__main__":
    main()
