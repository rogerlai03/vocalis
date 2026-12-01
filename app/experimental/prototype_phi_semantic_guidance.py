"""Run the isolated Stage 5E.1 Phi-4 Mini ONNX comparison."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from app.experimental.prototype_local_semantic_guidance import (
    DEFAULT_CASES,
    DEFAULT_OUTPUT,
    PROJECT_ROOT,
    duplicate_summary,
    load_json,
    run_project,
)


DEFAULT_CONFIG = PROJECT_ROOT / "app/config/semantic_generation_phi_prototype.json"


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise RuntimeError("Phi output did not contain a complete JSON object.")
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"Phi output contained invalid JSON at character {error.pos}."
        ) from error
    if not isinstance(value, dict):
        raise RuntimeError("Phi output JSON was not an object.")
    return value


class PhiSemanticModel:
    def __init__(self, config: dict[str, Any]) -> None:
        import onnxruntime_genai as og

        self.og = og
        self.model_path = PROJECT_ROOT / config["model"]["local_path"]
        if not self.model_path.exists():
            raise FileNotFoundError(f"Phi ONNX checkpoint not found: {self.model_path}")
        self.cuda_available = bool(og.is_cuda_available())
        self.model = og.Model(str(self.model_path))
        self.tokenizer = og.Tokenizer(self.model)
        self.temperature = float(config["inference"]["temperature"])

    def generate(
        self, prompt: str, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any], float]:
        schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        chat_prompt = (
            "<|system|>\n"
            "You are a grounded lyric interpretation assistant. Use only supplied evidence. "
            "Return one complete JSON object matching the schema exactly, without markdown."
            "<|end|>\n<|user|>\n"
            f"{prompt}\n\nRequired JSON schema:\n{schema_text}"
            "<|end|>\n<|assistant|>\n"
        )
        input_ids = self.tokenizer.encode(chat_prompt)
        params = self.og.GeneratorParams(self.model)
        params.set_search_options(
            max_length=len(input_ids) + int(max_tokens),
            do_sample=False,
            temperature=self.temperature,
            early_stopping=True,
        )
        generator = self.og.Generator(self.model, params)
        generator.append_tokens(np.asarray(input_ids, dtype=np.int32))
        started = time.perf_counter()
        while not generator.is_done():
            generator.generate_next_token()
        elapsed = time.perf_counter() - started
        sequence = generator.get_sequence(0)
        generated_tokens = sequence[len(input_ids) :]
        text = self.tokenizer.decode(generated_tokens)
        return extract_json_object(text), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--project-limit", type=int, default=None)
    args = parser.parse_args()
    config = load_json(args.config)
    cases = load_json(args.cases)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading local model: {config['model']['repo_id']}", flush=True)
    started = time.perf_counter()
    model = PhiSemanticModel(config)
    projects = []
    selected_cases = cases["cases"]
    if args.project_limit is not None:
        selected_cases = selected_cases[: args.project_limit]
    for case in selected_cases:
        project = run_project(
            model,
            config,
            str(case["project_id"]),
            list(case["phrase_ids"]),
        )
        projects.append(project)
        partial_path = output_dir / f"{project['project_id']}_phi4_mini_int4.json"
        partial_path.write_text(
            json.dumps(project, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"  Saved project checkpoint: {partial_path}", flush=True)

    phrase_records = [phrase for project in projects for phrase in project["phrases"]]
    result = {
        "schema_version": 1,
        "status": "experimental_comparison_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": config["model"],
        "runtime": {
            "framework": "onnxruntime-genai-cuda",
            "framework_version": __import__("onnxruntime_genai").__version__,
            "cuda_runtime_available": model.cuda_available,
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
                {
                    "project_id": project["project_id"],
                    "phrase_id": item["phrase_id"],
                    "errors": item["validation"]["errors"],
                }
                for project in projects
                for item in project["phrases"]
                if item["validation"]["errors"]
            ],
        },
        "repetition_comparison": {
            "generated_imagined_situations": duplicate_summary(
                [item["generated"]["imagined_situation"] for item in phrase_records]
            ),
            "deterministic_imagined_situations": duplicate_summary(
                [item["deterministic_stage5d"]["imagined_situation"] for item in phrase_records]
            ),
            "generated_simple_meanings": duplicate_summary(
                [item["generated"]["simple_lyric_meaning"] for item in phrase_records]
            ),
            "deterministic_simple_meanings": duplicate_summary(
                [item["deterministic_stage5d"]["simple_lyric_meaning"] for item in phrase_records]
            ),
        },
        "projects": projects,
    }
    output_path = output_dir / "phi4_mini_int4_comparison.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Projects: {len(projects)}")
    print(f"Phrases: {len(phrase_records)}")
    print(
        "Valid phrase outputs: "
        f"{result['validation_summary']['phrase_outputs_valid']}/"
        f"{result['validation_summary']['phrase_output_count']}"
    )
    print(f"CUDA runtime available: {model.cuda_available}")
    print(f"Runtime: {result['runtime']['total_seconds']:.2f}s")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
