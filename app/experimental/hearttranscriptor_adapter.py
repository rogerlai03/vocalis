from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import jiwer
import librosa
import numpy as np
import torch
from transformers import (
    AutomaticSpeechRecognitionPipeline,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from app.ingest_project_audio import load_project, relative_to_project_root, resolve_project_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / ".venv-heart" / "models" / "HeartTranscriptor-oss"
MODEL_ID = "HeartMuLa/HeartTranscriptor-oss"
MODEL_LICENSE = "Apache-2.0"


def normalize_text(text: str) -> str:
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.casefold())
    return " ".join(word.replace("’", "'") for word in words)


def repeated_lines(text: str) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    original: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = normalize_text(raw_line)
        if len(line.split()) < 3:
            continue
        counts[line] = counts.get(line, 0) + 1
        original.setdefault(line, raw_line.strip())
    return [
        {"text": original[line], "count": count}
        for line, count in counts.items()
        if count > 1
    ]


def evaluate(reference: str, hypothesis: str) -> dict[str, Any] | None:
    reference_normalized = normalize_text(reference)
    hypothesis_normalized = normalize_text(hypothesis)
    if not reference_normalized:
        return None
    word_result = jiwer.process_words(reference_normalized, hypothesis_normalized)
    character_result = jiwer.process_characters(reference_normalized, hypothesis_normalized)
    return {
        "reference_word_count": len(reference_normalized.split()),
        "hypothesis_word_count": len(hypothesis_normalized.split()),
        "word_error_rate": word_result.wer,
        "character_error_rate": character_result.cer,
        "substitutions": word_result.substitutions,
        "deletions_missing_words": word_result.deletions,
        "insertions_extra_words": word_result.insertions,
        "hits": word_result.hits,
        "repeated_lines_in_hypothesis": repeated_lines(hypothesis),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark HeartTranscriptor on a project vocal stem.")
    parser.add_argument("project_id")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=2)
    arguments = parser.parse_args()

    if not MODEL_DIRECTORY.exists():
        raise FileNotFoundError(f"HeartTranscriptor checkpoint not found: {MODEL_DIRECTORY}")
    project_directory, _, project = load_project(arguments.project_id)
    vocals_value = project.get("outputs", {}).get("vocals")
    if not vocals_value:
        raise RuntimeError("Project has no separated vocal output.")
    vocals_path = resolve_project_path(vocals_value)
    corrected_path = project_directory / "working" / "lyrics" / "corrected_lyrics.txt"
    reference = corrected_path.read_text(encoding="utf-8").strip() if corrected_path.exists() else ""

    print(f"Project: {project['title']}")
    print(f"Model: {MODEL_ID}")
    print(f"Input: {vocals_path}")
    print("Loading FP16 checkpoint on CUDA...")
    torch.cuda.reset_peak_memory_stats()
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_DIRECTORY,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    processor = WhisperProcessor.from_pretrained(MODEL_DIRECTORY)
    transcriber = AutomaticSpeechRecognitionPipeline(
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=torch.device("cuda"),
        dtype=torch.float16,
        chunk_length_s=30,
        batch_size=arguments.batch_size,
        ignore_warning=True,
    )

    print("Transcribing separated vocal...")
    audio, _ = librosa.load(vocals_path, sr=16000, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    started = time.perf_counter()
    with torch.inference_mode():
        result = transcriber(
            audio,
            max_new_tokens=256,
            num_beams=arguments.num_beams,
            task="transcribe",
            condition_on_prev_tokens=False,
            compression_ratio_threshold=1.8,
            temperature=(0.0, 0.1, 0.2, 0.4),
            logprob_threshold=-1.0,
            no_speech_threshold=0.4,
        )
    runtime_s = time.perf_counter() - started
    transcript = str(result.get("text", "")).strip()
    evaluation = evaluate(reference, transcript)
    peak_gpu_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    output_directory = project_directory / "working" / "lyrics" / "benchmarks" / "hearttranscriptor"
    output_directory.mkdir(parents=True, exist_ok=True)
    transcript_path = output_directory / "transcript.txt"
    details_path = output_directory / "result.json"
    transcript_path.write_text(transcript + "\n", encoding="utf-8")
    details = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "project_id": arguments.project_id,
        "backend": "hearttranscriptor",
        "model": {
            "id": MODEL_ID,
            "license": MODEL_LICENSE,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "dtype": "float16",
            "device": torch.cuda.get_device_name(0),
        },
        "settings": {
            "chunk_length_s": 30,
            "batch_size": arguments.batch_size,
            "max_new_tokens": 256,
            "num_beams": arguments.num_beams,
            "condition_on_previous_tokens": False,
            "compression_ratio_threshold": 1.8,
            "temperature": [0.0, 0.1, 0.2, 0.4],
            "log_probability_threshold": -1.0,
            "no_speech_threshold": 0.4,
        },
        "input": relative_to_project_root(vocals_path),
        "transcript": transcript,
        "evaluation_against_corrected_lyrics": evaluation,
        "performance": {"runtime_s": runtime_s, "peak_gpu_memory_mib": peak_gpu_mib},
        "word_timestamps_available": False,
        "forced_alignment_recommendation": "Continue using WhisperX after user correction.",
        "outputs": {
            "transcript": relative_to_project_root(transcript_path),
            "details": relative_to_project_root(details_path),
        },
    }
    details_path.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nHeartTranscriptor completed.")
    print(f"Words: {len(normalize_text(transcript).split())}")
    if evaluation is not None:
        print(f"WER: {evaluation['word_error_rate']:.1%}")
        print(f"CER: {evaluation['character_error_rate']:.1%}")
        print(f"Missing words: {evaluation['deletions_missing_words']}")
        print(f"Inserted words: {evaluation['insertions_extra_words']}")
    print(f"Runtime: {runtime_s:.2f}s")
    print(f"Peak GPU memory: {peak_gpu_mib:.0f} MiB")
    print(f"Transcript: {transcript_path}")
    print(f"Details: {details_path}")
    print("\nTranscript:\n")
    print(transcript)


if __name__ == "__main__":
    main()
