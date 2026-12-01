"""Credential-safe Google Cloud Speech-to-Text V2 Chirp 3 benchmark."""

from __future__ import annotations

import argparse
import io
import json
import os
import time
import wave
from pathlib import Path
from typing import Any

from google.api_core.client_options import ClientOptions
from google.cloud import speech_v2
from google.cloud.speech_v2.types import cloud_speech

from app.experimental.lyrics_benchmark_utils import evaluate_text
from app.ingest_project_audio import load_project, relative_to_project_root, resolve_project_path


DEFAULT_USD_PER_MINUTE = 0.016


def require_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing {name}. Keep credentials outside the repository and set it in the shell environment."
        )
    return value


def endpoint_for(location: str) -> str:
    return "speech.googleapis.com" if location == "global" else f"{location}-speech.googleapis.com"


def transcribe_chunks(
    audio_path: Path,
    project_id: str,
    location: str,
    language: str,
    chunk_seconds: float,
) -> tuple[str, list[dict[str, Any]], float]:
    project_name = require_environment("GOOGLE_CLOUD_PROJECT")
    client = speech_v2.SpeechClient(
        client_options=ClientOptions(api_endpoint=endpoint_for(location))
    )
    recognizer = f"projects/{project_name}/locations/{location}/recognizers/_"
    config = cloud_speech.RecognitionConfig(
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        language_codes=[language],
        model="chirp_3",
        features=cloud_speech.RecognitionFeatures(
            enable_word_time_offsets=True,
            enable_word_confidence=True,
            enable_automatic_punctuation=True,
        ),
    )
    chunks: list[dict[str, Any]] = []
    transcripts: list[str] = []
    started = time.perf_counter()
    with wave.open(str(audio_path), "rb") as source:
        sample_rate = source.getframerate()
        total_frames = source.getnframes()
        params = source.getparams()
        samples_per_chunk = int(chunk_seconds * sample_rate)
        raw_chunks: list[tuple[int, int, bytes]] = []
        for start in range(0, total_frames, samples_per_chunk):
            source.setpos(start)
            end = min(total_frames, start + samples_per_chunk)
            raw_chunks.append((start, end, source.readframes(end - start)))
    for index, (start, end, raw_audio) in enumerate(raw_chunks, start=1):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as chunk_file:
            chunk_file.setparams(params)
            chunk_file.writeframes(raw_audio)
        response = client.recognize(
            request=cloud_speech.RecognizeRequest(
                recognizer=recognizer,
                config=config,
                content=buffer.getvalue(),
            )
        )
        text_parts: list[str] = []
        alternatives: list[dict[str, Any]] = []
        for result in response.results:
            if not result.alternatives:
                continue
            alternative = result.alternatives[0]
            text_parts.append(alternative.transcript.strip())
            alternatives.append(
                {
                    "transcript": alternative.transcript,
                    "confidence": alternative.confidence,
                    "words": [
                        {
                            "word": word.word,
                            "start_s": word.start_offset.total_seconds() + start / sample_rate,
                            "end_s": word.end_offset.total_seconds() + start / sample_rate,
                            "confidence": word.confidence,
                        }
                        for word in alternative.words
                    ],
                }
            )
        chunk_text = " ".join(filter(None, text_parts))
        transcripts.append(chunk_text)
        chunks.append(
            {
                "chunk_index": index,
                "start_s": start / sample_rate,
                "end_s": end / sample_rate,
                "transcript": chunk_text,
                "alternatives": alternatives,
            }
        )
    return " ".join(filter(None, transcripts)).strip(), chunks, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Google Chirp 3 on a separated vocal stem.")
    parser.add_argument("project_id")
    parser.add_argument("--language", default="en-US")
    parser.add_argument("--chunk-seconds", type=float, default=50.0)
    arguments = parser.parse_args()
    require_environment("GOOGLE_APPLICATION_CREDENTIALS")
    location = require_environment("GOOGLE_CLOUD_LOCATION")
    project_directory, _, project = load_project(arguments.project_id)
    vocals = resolve_project_path(project["outputs"]["vocals"])
    transcript, chunks, runtime = transcribe_chunks(
        vocals, arguments.project_id, location, arguments.language, arguments.chunk_seconds
    )
    reference_path = project_directory / "working" / "lyrics" / "corrected_lyrics.txt"
    reference = reference_path.read_text(encoding="utf-8")
    evaluation = evaluate_text(reference, transcript)
    with wave.open(str(vocals), "rb") as source:
        duration_s = source.getnframes() / source.getframerate()
    rate = float(os.environ.get("GOOGLE_STT_USD_PER_MINUTE", DEFAULT_USD_PER_MINUTE))
    output_dir = project_directory / "working" / "lyrics" / "benchmarks" / "google_chirp3"
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcript.txt"
    result_path = output_dir / "result.json"
    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    result = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "project_id": arguments.project_id,
        "backend": "google_chirp3",
        "model": "chirp_3",
        "settings": {
            "api": "Google Cloud Speech-to-Text V2 Recognize",
            "location": location,
            "language": arguments.language,
            "chunk_seconds": arguments.chunk_seconds,
            "credentials_source": "GOOGLE_APPLICATION_CREDENTIALS environment variable",
        },
        "transcript": transcript,
        "evaluation_against_corrected_lyrics": evaluation,
        "performance": {"inference_runtime_s": runtime, "audio_duration_s": duration_s},
        "estimated_cost": {
            "currency": "USD",
            "amount": duration_s / 60.0 * rate,
            "rate_usd_per_minute": rate,
            "rate_override_environment": "GOOGLE_STT_USD_PER_MINUTE",
            "pricing_source": "https://cloud.google.com/speech-to-text/pricing",
        },
        "chunks": chunks,
        "outputs": {
            "transcript": relative_to_project_root(transcript_path),
            "details": relative_to_project_root(result_path),
        },
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Google Chirp 3 completed: {result_path}")
    if evaluation:
        print(f"WER: {evaluation['word_error_rate'] * 100:.1f}% | CER: {evaluation['character_error_rate'] * 100:.1f}%")
    print(f"Estimated cost: ${result['estimated_cost']['amount']:.4f}")


if __name__ == "__main__":
    main()
