"""Run an isolated, grounded Stage 5E.1 local semantic prototype.

This module is deliberately disconnected from project.json and the production
workflow. It reads existing evidence, calls a local GGUF model, validates the
result, and writes only to data/evaluation/stage5e1_semantic_generation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "app/config/semantic_generation_prototype.json"
DEFAULT_CASES = PROJECT_ROOT / "data/evaluation/stage5e1_cases.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/evaluation/stage5e1_semantic_generation"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word_count(text: str | None) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text or "", re.UNICODE))


def normalized_text(text: str | None) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'")))


def phrase_index(document: dict[str, Any], key: str = "phrase_id") -> dict[str, dict[str, Any]]:
    return {
        str(item.get(key)): item
        for item in document.get("phrases", [])
        if item.get(key)
    }


def song_schema(valid_phrase_ids: list[str]) -> dict[str, Any]:
    evidence = {
        "type": "array",
        "items": {"type": "string", "enum": valid_phrase_ids},
        "minItems": 1,
        "uniqueItems": True,
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "central_situation": {"type": "string", "maxLength": 360},
            "themes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "theme": {"type": "string", "maxLength": 60},
                        "evidence_phrase_ids": evidence,
                    },
                    "required": ["theme", "evidence_phrase_ids"],
                },
                "maxItems": 3,
            },
            "imagery": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "image": {"type": "string", "maxLength": 100},
                        "possible_meaning": {"type": "string", "maxLength": 180},
                        "evidence_phrase_ids": evidence,
                    },
                    "required": ["image", "possible_meaning", "evidence_phrase_ids"],
                },
                "maxItems": 2,
            },
            "emotional_journey": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "stage": {"type": "string", "maxLength": 50},
                        "description": {"type": "string", "maxLength": 180},
                        "evidence_phrase_ids": evidence,
                    },
                    "required": ["stage", "description", "evidence_phrase_ids"],
                },
                "minItems": 1,
                "maxItems": 3,
            },
            "uncertainties": {
                "type": "array",
                "items": {"type": "string", "maxLength": 120},
                "maxItems": 2,
            },
        },
        "required": [
            "central_situation",
            "themes",
            "imagery",
            "emotional_journey",
            "uncertainties",
        ],
    }


def phrase_schema(valid_phrase_ids: list[str], required_phrase_id: str) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "phrase_id": {"type": "string", "const": required_phrase_id},
            "simple_lyric_meaning": {"type": "string", "maxLength": 220},
            "imagined_situation": {"type": "string", "maxLength": 260},
            "emotional_intention": {"type": "string", "maxLength": 90},
            "supporting_phrase_ids": {
                "type": "array",
                "items": {"type": "string", "enum": valid_phrase_ids},
                "minItems": 1,
                "maxItems": 5,
                "uniqueItems": True,
            },
            "supporting_lyric_quotes": {
                "type": "array",
                "items": {"type": "string", "maxLength": 180},
                "minItems": 1,
                "maxItems": 4,
            },
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "uncertainty_note": {
                "anyOf": [
                    {"type": "string", "maxLength": 140},
                    {"type": "null"}
                ]
            },
        },
        "required": [
            "phrase_id",
            "simple_lyric_meaning",
            "imagined_situation",
            "emotional_intention",
            "supporting_phrase_ids",
            "supporting_lyric_quotes",
            "confidence",
            "uncertainty_note",
        ],
    }


def collect_evidence_ids(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "evidence_phrase_ids" and isinstance(item, list):
                found.extend(str(identifier) for identifier in item)
            else:
                found.extend(collect_evidence_ids(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(collect_evidence_ids(item))
    return found


def validate_song_output(
    output: dict[str, Any], lines_by_id: dict[str, str], limits: dict[str, int]
) -> list[str]:
    errors: list[str] = []
    required = {"central_situation", "themes", "imagery", "emotional_journey", "uncertainties"}
    if set(output) != required:
        errors.append("song_output_keys_do_not_match_schema")
    if word_count(output.get("central_situation")) > limits["central_situation"]:
        errors.append("central_situation_word_limit")
    invalid_ids = sorted(set(collect_evidence_ids(output)) - set(lines_by_id))
    if invalid_ids:
        errors.append("unsupported_evidence_phrase_ids:" + ",".join(invalid_ids))
    for item in output.get("themes", []):
        if word_count(item.get("theme")) > limits["theme"]:
            errors.append("theme_word_limit")
    for item in output.get("imagery", []):
        if word_count(item.get("possible_meaning")) > limits["imagery_meaning"]:
            errors.append("imagery_meaning_word_limit")
    for item in output.get("emotional_journey", []):
        if word_count(item.get("description")) > limits["journey_stage"]:
            errors.append("journey_stage_word_limit")
    return errors


def quote_is_grounded(quote: str, lines_by_id: dict[str, str], supporting_ids: list[str]) -> bool:
    quote_normalized = normalized_text(quote)
    if not quote_normalized:
        return False
    for phrase_id in supporting_ids:
        lyric = normalized_text(lines_by_id.get(phrase_id))
        if quote_normalized == lyric or quote_normalized in lyric:
            return True
    return False


def validate_phrase_output(
    output: dict[str, Any],
    required_phrase_id: str,
    lines_by_id: dict[str, str],
    limits: dict[str, int],
) -> list[str]:
    errors: list[str] = []
    required = {
        "phrase_id",
        "simple_lyric_meaning",
        "imagined_situation",
        "emotional_intention",
        "supporting_phrase_ids",
        "supporting_lyric_quotes",
        "confidence",
        "uncertainty_note",
    }
    if set(output) != required:
        errors.append("phrase_output_keys_do_not_match_schema")
    if output.get("phrase_id") != required_phrase_id:
        errors.append("phrase_id_changed")
    supporting = [str(value) for value in output.get("supporting_phrase_ids", [])]
    if required_phrase_id not in supporting:
        errors.append("current_phrase_missing_from_evidence")
    invalid_ids = sorted(set(supporting) - set(lines_by_id))
    if invalid_ids:
        errors.append("unsupported_evidence_phrase_ids:" + ",".join(invalid_ids))
    if word_count(output.get("simple_lyric_meaning")) > limits["simple_lyric_meaning"]:
        errors.append("simple_meaning_word_limit")
    if word_count(output.get("imagined_situation")) > limits["imagined_situation"]:
        errors.append("imagined_situation_word_limit")
    if word_count(output.get("emotional_intention")) > limits["emotional_intention"]:
        errors.append("emotional_intention_word_limit")
    uncertainty = output.get("uncertainty_note")
    if uncertainty and word_count(str(uncertainty)) > limits["uncertainty_note"]:
        errors.append("uncertainty_note_word_limit")
    if not all(
        quote_is_grounded(str(quote), lines_by_id, supporting)
        for quote in output.get("supporting_lyric_quotes", [])
    ):
        errors.append("unsupported_lyric_quote")
    confidence = output.get("confidence")
    if not isinstance(confidence, (float, int)) or not 0 <= float(confidence) <= 1:
        errors.append("confidence_out_of_bounds")
    serialized_keys = " ".join(output.keys()).lower()
    for prohibited in ("technique", "register", "recommendation", "musicxml", "midi"):
        if prohibited in serialized_keys:
            errors.append("prohibited_output_field:" + prohibited)
    return errors


def load_project_bundle(project_id: str) -> dict[str, Any]:
    project = PROJECT_ROOT / "data/projects" / project_id
    paths = {
        "alignment": project / "working/lyrics/word_alignment.json",
        "quality": project / "working/analysis/emotion/lyric_quality_gate.json",
        "emotion": project / "working/analysis/emotion/emotion_analysis_goemotions_experimental.json",
        "stage5d": project / "working/analysis/guidance/stage5d/layered_guidance_experimental.json",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing prototype evidence: " + ", ".join(missing))
    alignment = load_json(paths["alignment"])
    quality = load_json(paths["quality"])
    emotion = load_json(paths["emotion"])
    stage5d = load_json(paths["stage5d"])
    quality_by_id = phrase_index(quality)
    emotion_by_id = phrase_index(emotion)
    stage5d_by_id = phrase_index(stage5d)
    lines = [
        {
            "phrase_id": str(line["line_id"]),
            "lyrics": str(line.get("text") or ""),
            "start_time_s": line.get("start_s"),
            "end_time_s": line.get("end_s"),
            "quality": {
                "status": quality_by_id.get(str(line["line_id"]), {}).get(
                    "transcript_quality_status"
                ),
                "source": quality_by_id.get(str(line["line_id"]), {}).get("lyrics_source"),
            },
        }
        for line in alignment.get("lines", [])
    ]
    return {
        "project_id": project_id,
        "paths": paths,
        "lines": lines,
        "lines_by_id": {line["phrase_id"]: line["lyrics"] for line in lines},
        "quality_by_id": quality_by_id,
        "emotion_by_id": emotion_by_id,
        "stage5d": stage5d,
        "stage5d_by_id": stage5d_by_id,
    }


def song_prompt(bundle: dict[str, Any]) -> str:
    supplied = [
        {
            "phrase_id": line["phrase_id"],
            "lyrics": line["lyrics"],
            "quality_status": line["quality"]["status"],
        }
        for line in bundle["lines"]
        if line["quality"]["status"] not in {"unusable", "blocked"}
    ]
    return (
        "Analyse the supplied confirmed English song lyrics as one complete text. "
        "Return only the required JSON. Treat every interpretation as one plausible reading, "
        "not the songwriter's biography. Use only supplied lyric evidence. Do not discuss singing "
        "techniques, registers, scores, recommendations, artists, or facts outside the lyrics. "
        "Do not turn ordinary pronouns into invented named characters. Be concise: "
        "write at most 45 words for the central situation, three short themes, two short "
        "images, three short journey stages, and two short uncertainty notes. Every image "
        "must come from a literal image or object in the supplied lyrics; return an empty "
        "imagery list rather than inventing a landscape, room, ocean, relationship type, "
        "event, or character.\n\n"
        + json.dumps({"ordered_lyrics": supplied}, ensure_ascii=False)
    )


def phrase_prompt(
    bundle: dict[str, Any], phrase_id: str, song_analysis: dict[str, Any]
) -> str:
    lines = bundle["lines"]
    position = next(index for index, line in enumerate(lines) if line["phrase_id"] == phrase_id)
    current = lines[position]
    previous = lines[position - 1] if position else None
    following = lines[position + 1] if position + 1 < len(lines) else None
    emotion = bundle["emotion_by_id"].get(phrase_id, {})
    payload = {
        "song_analysis": song_analysis,
        "phrase": current,
        "previous_phrase": previous,
        "next_phrase": following,
        "position": {"index": position + 1, "count": len(lines)},
        "advisory_emotion_evidence": {
            "primary": emotion.get("primary_emotion"),
            "secondary": emotion.get("secondary_emotions"),
            "scores": emotion.get("normalized_emotion_scores"),
            "uncertain": emotion.get("uncertainty_status") == "uncertain_or_ambiguous",
        },
    }
    return (
        "Interpret the current lyric phrase in the supplied full-song analysis and immediate context. "
        "Return only the required JSON. The simple meaning must clarify this phrase in context. "
        "The imagined situation should be concrete enough to help a singer immerse emotionally but "
        "must remain supported by the lyrics. The emotional intention must be a concise performance "
        "direction, not a vocal technique. Frame uncertain poetry as a possible reading. Cite exact "
        f"supplied lyric text and valid phrase IDs. supporting_phrase_ids MUST include the current "
        f"phrase ID {phrase_id}. Every supporting_lyric_quote MUST be a verbatim substring of a "
        "supplied lyric line, never text copied from the generated song analysis. The imagined "
        "situation may describe a general act of speaking or feeling, but must not invent a location, "
        "object, event, relationship type, or character absent from the lyrics. Do not output or "
        "suggest any singing technique, "
        "register, pitch, score, recommendation, artist biography, or invented event.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


class LocalSemanticModel:
    def __init__(self, config: dict[str, Any]) -> None:
        from llama_cpp import Llama, llama_supports_gpu_offload

        settings = config["inference"]
        model_path = PROJECT_ROOT / config["model"]["local_path"]
        if not model_path.exists():
            raise FileNotFoundError(f"Local semantic checkpoint not found: {model_path}")
        self.gpu_offload_supported = bool(llama_supports_gpu_offload())
        self.model_path = model_path
        self.model = Llama(
            model_path=str(model_path),
            n_ctx=int(settings["context_tokens"]),
            n_gpu_layers=int(settings["gpu_layers"]),
            n_threads=int(settings["threads"]),
            n_batch=int(settings["batch_size"]),
            seed=int(settings["seed"]),
            verbose=False,
        )
        self.temperature = float(settings["temperature"])

    def generate(self, prompt: str, schema: dict[str, Any], max_tokens: int) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        response = self.model.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a grounded lyric interpretation assistant. "
                        "Obey the JSON schema and use only supplied evidence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object", "schema": schema},
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        elapsed = time.perf_counter() - started
        content = response["choices"][0]["message"]["content"]
        try:
            return json.loads(content), elapsed
        except json.JSONDecodeError as error:
            finish_reason = response["choices"][0].get("finish_reason")
            raise RuntimeError(
                "Local model returned invalid or truncated JSON "
                f"(finish_reason={finish_reason}, characters={len(content)})."
            ) from error


def duplicate_summary(texts: list[str]) -> dict[str, Any]:
    counts = Counter(normalized_text(text) for text in texts if text)
    duplicated = sum(count for count in counts.values() if count > 1)
    total = sum(counts.values())
    return {
        "total": total,
        "unique": len(counts),
        "phrases_in_exact_duplicate_groups": duplicated,
        "duplicate_group_share": round(duplicated / total, 4) if total else 0.0,
        "most_common": counts.most_common(5),
    }


def run_project(
    model: LocalSemanticModel,
    config: dict[str, Any],
    project_id: str,
    phrase_ids: list[str],
) -> dict[str, Any]:
    print(f"Analysing song context: {project_id}", flush=True)
    bundle = load_project_bundle(project_id)
    valid_ids = list(bundle["lines_by_id"])
    missing = sorted(set(phrase_ids) - set(valid_ids))
    if missing:
        raise ValueError(f"Unknown phrase IDs for {project_id}: {missing}")
    song_output, song_runtime = model.generate(
        song_prompt(bundle),
        song_schema(valid_ids),
        int(config["inference"]["song_max_tokens"]),
    )
    song_errors = validate_song_output(song_output, bundle["lines_by_id"], config["word_limits"])
    phrase_results = []
    for phrase_id in phrase_ids:
        print(f"  Interpreting {phrase_id}", flush=True)
        generated, runtime = model.generate(
            phrase_prompt(bundle, phrase_id, song_output),
            phrase_schema(valid_ids, phrase_id),
            int(config["inference"]["phrase_max_tokens"]),
        )
        errors = validate_phrase_output(
            generated,
            phrase_id,
            bundle["lines_by_id"],
            config["word_limits"],
        )
        current = bundle["stage5d_by_id"].get(phrase_id, {})
        phrase_results.append(
            {
                "phrase_id": phrase_id,
                "display_lyrics": bundle["lines_by_id"][phrase_id],
                "generated": generated,
                "validation": {"valid": not errors, "errors": errors},
                "runtime_seconds": round(runtime, 4),
                "locked_upstream_snapshot": {
                    "lyric_status": current.get("lyric_status"),
                    "emotion_status": current.get("emotion_status"),
                    "register": current.get("register"),
                    "technique": current.get("optional_technique"),
                },
                "deterministic_stage5d": {
                    "imagined_situation": current.get("imagined_situation"),
                    "simple_lyric_meaning": current.get("simple_lyric_meaning"),
                    "emotional_direction": current.get("emotional_direction"),
                },
            }
        )
    return {
        "project_id": project_id,
        "song_analysis": song_output,
        "song_validation": {"valid": not song_errors, "errors": song_errors},
        "song_runtime_seconds": round(song_runtime, 4),
        "phrases": phrase_results,
        "source_hashes": {
            name: file_hash(path) for name, path in bundle["paths"].items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    config = load_json(args.config)
    cases = load_json(args.cases)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    print(f"Loading local model: {config['model']['repo_id']}", flush=True)
    model = LocalSemanticModel(config)
    projects = []
    for case in cases["cases"]:
        project = run_project(
            model,
            config,
            str(case["project_id"]),
            list(case["phrase_ids"]),
        )
        projects.append(project)
        partial_path = output_dir / f"{project['project_id']}_qwen2_5_1_5b.json"
        partial_path.write_text(
            json.dumps(project, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  Saved project checkpoint: {partial_path}", flush=True)
    phrase_records = [phrase for project in projects for phrase in project["phrases"]]
    generated_imagines = [item["generated"]["imagined_situation"] for item in phrase_records]
    deterministic_imagines = [
        item["deterministic_stage5d"]["imagined_situation"] for item in phrase_records
    ]
    generated_meanings = [item["generated"]["simple_lyric_meaning"] for item in phrase_records]
    deterministic_meanings = [
        item["deterministic_stage5d"]["simple_lyric_meaning"] for item in phrase_records
    ]
    result = {
        "schema_version": 1,
        "status": "experimental_comparison_only",
        "created_at_utc": utc_now(),
        "model": config["model"],
        "runtime": {
            "framework": "llama-cpp-python",
            "framework_version": __import__("llama_cpp").__version__,
            "gpu_offload_supported": model.gpu_offload_supported,
            "total_seconds": round(time.perf_counter() - started, 4),
            "phrase_count": len(phrase_records),
        },
        "immutability": {
            "production_generator_replaced": False,
            "project_json_modified": False,
            "project_outputs_modified": False,
            "model_was_allowed_to_select_technique_or_register": False,
        },
        "validation_summary": {
            "song_outputs_valid": sum(project["song_validation"]["valid"] for project in projects),
            "song_output_count": len(projects),
            "phrase_outputs_valid": sum(item["validation"]["valid"] for item in phrase_records),
            "phrase_output_count": len(phrase_records),
            "errors": [
                {"project_id": project["project_id"], "phrase_id": item["phrase_id"], "errors": item["validation"]["errors"]}
                for project in projects
                for item in project["phrases"]
                if item["validation"]["errors"]
            ],
        },
        "repetition_comparison": {
            "generated_imagined_situations": duplicate_summary(generated_imagines),
            "deterministic_imagined_situations": duplicate_summary(deterministic_imagines),
            "generated_simple_meanings": duplicate_summary(generated_meanings),
            "deterministic_simple_meanings": duplicate_summary(deterministic_meanings),
        },
        "projects": projects,
    }
    output_path = output_dir / "qwen2_5_1_5b_q4_k_m_comparison.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Projects: {len(projects)}")
    print(f"Phrases: {len(phrase_records)}")
    print(
        "Valid phrase outputs: "
        f"{result['validation_summary']['phrase_outputs_valid']}/"
        f"{result['validation_summary']['phrase_output_count']}"
    )
    print(f"GPU offload supported: {model.gpu_offload_supported}")
    print(f"Runtime: {result['runtime']['total_seconds']:.2f}s")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
