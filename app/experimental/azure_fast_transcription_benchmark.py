"""Credential-safe Azure Speech fast-transcription benchmark."""

from __future__ import annotations

import argparse
import json
import os
import time
import wave
from pathlib import Path
from typing import Any

import requests

from app.experimental.lyrics_benchmark_utils import evaluate_text
from app.ingest_project_audio import load_project, relative_to_project_root, resolve_project_path


DEFAULT_USD_PER_AUDIO_HOUR = 1.00
API_VERSION = "2024-11-15"


def require_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing {name}. Keep credentials outside the repository and set it in the shell environment."
        )
    return value


def extract_transcript(payload: dict[str, Any]) -> str:
    combined = payload.get("combinedPhrases", [])
    if combined:
        return " ".join(str(item.get("text", "")).strip() for item in combined).strip()
    phrases = payload.get("phrases", [])
    return " ".join(str(item.get("text", "")).strip() for item in phrases).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Azure Speech fast transcription.")
    parser.add_argument("project_id")
    parser.add_argument("--locale", default="en-US")
    parser.add_argument("--timeout", type=float, default=900.0)
    arguments = parser.parse_args()
    key = require_environment("AZURE_SPEECH_KEY")
    region = require_environment("AZURE_SPEECH_REGION")
    project_directory, _, project = load_project(arguments.project_id)
    vocals = resolve_project_path(project["outputs"]["vocals"])
    endpoint = (
        f"https://{region}.api.cognitive.microsoft.com/"
        f"speechtotext/transcriptions:transcribe?api-version={API_VERSION}"
    )
    definition = {
        "locales": [arguments.locale],
        "profanityFilterMode": "None",
        "channels": [0, 1],
    }
    started = time.perf_counter()
    with vocals.open("rb") as audio_file:
        response = requests.post(
            endpoint,
            headers={"Ocp-Apim-Subscription-Key": key},
            files={
                "audio": (vocals.name, audio_file, "audio/wav"),
                "definition": (None, json.dumps(definition), "application/json"),
            },
            timeout=arguments.timeout,
        )
    runtime = time.perf_counter() - started
    if not response.ok:
        safe_message = response.text[:1000]
        raise RuntimeError(f"Azure fast transcription failed ({response.status_code}): {safe_message}")
    payload = response.json()
    transcript = extract_transcript(payload)
    reference_path = project_directory / "working" / "lyrics" / "corrected_lyrics.txt"
    evaluation = evaluate_text(reference_path.read_text(encoding="utf-8"), transcript)
    with wave.open(str(vocals), "rb") as source:
        duration_s = source.getnframes() / source.getframerate()
    rate = float(os.environ.get("AZURE_STT_USD_PER_AUDIO_HOUR", DEFAULT_USD_PER_AUDIO_HOUR))
    output_dir = project_directory / "working" / "lyrics" / "benchmarks" / "azure_fast"
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcript.txt"
    result_path = output_dir / "result.json"
    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    result = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "project_id": arguments.project_id,
        "backend": "azure_fast",
        "model": "Azure Speech fast transcription",
        "settings": {
            "api_version": API_VERSION,
            "region": region,
            "locale": arguments.locale,
            "credentials_source": "AZURE_SPEECH_KEY environment variable",
        },
        "transcript": transcript,
        "evaluation_against_corrected_lyrics": evaluation,
        "performance": {"inference_runtime_s": runtime, "audio_duration_s": duration_s},
        "estimated_cost": {
            "currency": "USD",
            "amount": duration_s / 3600.0 * rate,
            "rate_usd_per_audio_hour": rate,
            "rate_override_environment": "AZURE_STT_USD_PER_AUDIO_HOUR",
            "pricing_source": "https://azure.microsoft.com/pricing/details/cognitive-services/speech-services/",
        },
        "provider_response": payload,
        "outputs": {
            "transcript": relative_to_project_root(transcript_path),
            "details": relative_to_project_root(result_path),
        },
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Azure fast transcription completed: {result_path}")
    if evaluation:
        print(f"WER: {evaluation['word_error_rate'] * 100:.1f}% | CER: {evaluation['character_error_rate'] * 100:.1f}%")
    print(f"Estimated cost: ${result['estimated_cost']['amount']:.4f}")


if __name__ == "__main__":
    main()
