from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from faster_whisper import WhisperModel

from app.ingest_project_audio import load_project, relative_to_project_root, resolve_project_path
from app.transcribe_project_lyrics import (
    DEFAULT_PROMPT,
    load_alignment_audio,
    load_note_activity_intervals,
    transcribe_candidate,
)
from app.experimental.lyrics_benchmark_utils import GpuMemoryMonitor, evaluate_text, normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def safe_name(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_name.casefold()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a faster-whisper lyric backend without changing production outputs.")
    parser.add_argument("project_id")
    parser.add_argument("--model", choices=("medium.en", "large-v3"), required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--beam-size", type=int, default=5)
    arguments = parser.parse_args()

    project_directory, _, project = load_project(arguments.project_id)
    vocals_value = project.get("outputs", {}).get("vocals")
    if not vocals_value:
        raise RuntimeError("Project has no separated vocal output.")
    vocals_path = resolve_project_path(vocals_value)
    audio = load_alignment_audio(vocals_path)
    audio_duration_s = len(audio) / 16000.0
    activity_intervals = load_note_activity_intervals(project, audio_duration_s)
    corrected_path = project_directory / "working" / "lyrics" / "corrected_lyrics.txt"
    reference = corrected_path.read_text(encoding="utf-8").strip() if corrected_path.exists() else ""

    print(f"Project: {project['title']}")
    print(f"Model: faster-whisper {arguments.model}")
    print(f"Input: {vocals_path}")
    print(f"Vocal-active regions: {len(activity_intervals)}")
    print("Loading model on CUDA (float16)...")
    monitor = GpuMemoryMonitor()
    monitor.start()
    load_started = time.perf_counter()
    try:
        model_arguments = {
            "device": "cuda",
            "compute_type": "float16",
        }
        if arguments.model == "large-v3":
            model_arguments["download_root"] = str(
                PROJECT_ROOT / ".venv-whisperx" / "models"
            )
        model = WhisperModel(arguments.model, **model_arguments)
        model_load_s = time.perf_counter() - load_started
        inference_started = time.perf_counter()
        candidate = transcribe_candidate(
            model=model,
            audio=audio,
            source_name="vocals",
            source_path=vocals_path,
            language=arguments.language,
            initial_prompt=DEFAULT_PROMPT,
            beam_size=arguments.beam_size,
            activity_intervals=activity_intervals,
        )
        inference_runtime_s = time.perf_counter() - inference_started
    finally:
        gpu_memory = monitor.stop()
    total_runtime_s = time.perf_counter() - load_started
    transcript = candidate["transcript"]
    evaluation = evaluate_text(reference, transcript)

    backend_name = f"faster_whisper_{safe_name(arguments.model)}"
    output_directory = project_directory / "working" / "lyrics" / "benchmarks" / backend_name
    output_directory.mkdir(parents=True, exist_ok=True)
    transcript_path = output_directory / "transcript.txt"
    result_path = output_directory / "result.json"
    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    result = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "project_id": arguments.project_id,
        "backend": backend_name,
        "model": arguments.model,
        "implementation": "faster-whisper",
        "license": "MIT (implementation); model weights follow OpenAI Whisper MIT release",
        "settings": {
            "device": "cuda",
            "compute_type": "float16",
            "language": arguments.language,
            "beam_size": arguments.beam_size,
            "initial_prompt": DEFAULT_PROMPT,
            "chunk_length_s": 30,
            "condition_on_previous_text": False,
            "vad_filter": False,
            "activity_source": "detected_vocal_notes",
        },
        "input": relative_to_project_root(vocals_path),
        "transcript": transcript,
        "candidate_details": candidate,
        "evaluation_against_corrected_lyrics": evaluation,
        "performance": {
            "model_load_s": model_load_s,
            "inference_runtime_s": inference_runtime_s,
            "total_runtime_s": total_runtime_s,
            "gpu_memory": gpu_memory,
        },
        "word_timestamps_available": True,
        "outputs": {
            "transcript": relative_to_project_root(transcript_path),
            "details": relative_to_project_root(result_path),
        },
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nBenchmark completed.")
    print(f"Words: {len(normalize_text(transcript).split())}")
    if evaluation is not None:
        print(f"WER: {evaluation['word_error_rate']:.1%}")
        print(f"CER: {evaluation['character_error_rate']:.1%}")
        print(f"Missing words: {evaluation['deletions_missing_words']}")
        print(f"Inserted words: {evaluation['insertions_extra_words']}")
    print(f"Model load: {model_load_s:.2f}s")
    print(f"Inference runtime: {inference_runtime_s:.2f}s")
    print(f"GPU peak delta: {gpu_memory['peak_delta_mib']} MiB")
    print(f"Transcript: {transcript_path}")
    print(f"Details: {result_path}")
    print("\nTranscript:\n")
    print(transcript)


if __name__ == "__main__":
    main()
