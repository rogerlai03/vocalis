"""Combine isolated lyric-backend benchmarks into reproducible reports."""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = PROJECT_ROOT / "data" / "projects"
EVALUATION_ROOT = PROJECT_ROOT / "data" / "evaluation"

BACKENDS = {
    "medium.en": "faster_whisper_medium_en",
    "large-v3": "faster_whisper_large_v3",
    "hearttranscriptor": "hearttranscriptor",
    "google_chirp3": "google_chirp3",
    "azure_fast": "azure_fast",
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark result not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def alignment_summary(project: dict[str, Any]) -> dict[str, Any]:
    value = project.get("outputs", {}).get("word_alignment")
    if not value:
        return {
            "available": False,
            "aligned_words": None,
            "unaligned_words": None,
            "coverage": None,
        }

    alignment_path = PROJECT_ROOT / value
    if not alignment_path.exists():
        return {
            "available": False,
            "aligned_words": None,
            "unaligned_words": None,
            "coverage": None,
        }

    alignment = load_json(alignment_path)
    words = alignment.get("words", [])
    aligned = sum(
        1
        for word in words
        if word.get("start") is not None and word.get("end") is not None
    )
    total = len(words)
    return {
        "available": True,
        "aligned_words": aligned,
        "unaligned_words": total - aligned,
        "coverage": aligned / total if total else 0.0,
        "path": value,
    }


def performance_summary(result: dict[str, Any]) -> dict[str, float | None]:
    performance = result.get("performance", {})
    gpu_memory = performance.get("gpu_memory", {})
    inference = performance.get("inference_runtime_s")
    if inference is None:
        inference = performance.get("runtime_s")
    return {
        "model_load_s": performance.get("model_load_s"),
        "inference_runtime_s": inference,
        "peak_gpu_memory_mib": performance.get(
            "peak_gpu_memory_mib",
            performance.get(
                "gpu_peak_delta_mib",
                gpu_memory.get("peak_delta_mib"),
            ),
        ),
    }


def summarize_backend(result: dict[str, Any]) -> dict[str, Any]:
    evaluation = result["evaluation_against_corrected_lyrics"]
    return {
        "backend": result["backend"],
        "model": result.get("model"),
        "word_error_rate": evaluation["word_error_rate"],
        "character_error_rate": evaluation["character_error_rate"],
        "substitutions": evaluation["substitutions"],
        "missing_words": evaluation["deletions_missing_words"],
        "inserted_words": evaluation["insertions_extra_words"],
        "reference_word_count": evaluation["reference_word_count"],
        "hypothesis_word_count": evaluation["hypothesis_word_count"],
        "repeated_lines": evaluation.get("repeated_lines_in_hypothesis", []),
        "performance": performance_summary(result),
        "estimated_cost": result.get(
            "estimated_cost",
            {"currency": "USD", "amount": 0.0, "billing": "local inference"},
        ),
        "transcript": result["transcript"],
        "result_path": result["outputs"]["details"],
    }


def compare_project(project_id: str) -> dict[str, Any]:
    project_dir = PROJECTS_ROOT / project_id
    project_file = project_dir / "project.json"
    project = load_json(project_file)
    summaries: dict[str, Any] = {}

    for display_name, folder_name in BACKENDS.items():
        result_file = (
            project_dir
            / "working"
            / "lyrics"
            / "benchmarks"
            / folder_name
            / "result.json"
        )
        if result_file.exists():
            summaries[display_name] = summarize_backend(load_json(result_file))
        else:
            summaries[display_name] = {
                "backend": display_name,
                "status": "not_run",
                "reason": "Credentials or benchmark output not available.",
                "result_path": result_file.relative_to(PROJECT_ROOT).as_posix(),
            }

    best_wer = min(
        (name for name in summaries if summaries[name].get("status") != "not_run"),
        key=lambda name: summaries[name]["word_error_rate"],
    )
    best_cer = min(
        (name for name in summaries if summaries[name].get("status") != "not_run"),
        key=lambda name: summaries[name]["character_error_rate"],
    )
    report = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_id": project_id,
        "title": project["title"],
        "reference": (
            project_dir / "working" / "lyrics" / "corrected_lyrics.txt"
        ).relative_to(PROJECT_ROOT).as_posix(),
        "reference_quality_warning": (
            "WER and CER are valid only if corrected_lyrics.txt was manually verified."
        ),
        "forced_alignment": alignment_summary(project),
        "backends": summaries,
        "lowest_wer_backend": best_wer,
        "lowest_cer_backend": best_cer,
    }

    output = project_dir / "working" / "lyrics" / "benchmarks" / "comparison.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project_ids", nargs="+")
    arguments = parser.parse_args()

    reports = [compare_project(project_id) for project_id in arguments.project_ids]
    averages: dict[str, Any] = {}
    for backend in BACKENDS:
        rows = [
            report["backends"][backend]
            for report in reports
            if report["backends"][backend].get("status") != "not_run"
        ]
        if not rows:
            averages[backend] = {"status": "not_run"}
            continue
        gpu_values = [
            row["performance"]["peak_gpu_memory_mib"]
            for row in rows
            if row["performance"]["peak_gpu_memory_mib"] is not None
        ]
        averages[backend] = {
            "mean_word_error_rate": statistics.mean(row["word_error_rate"] for row in rows),
            "mean_character_error_rate": statistics.mean(
                row["character_error_rate"] for row in rows
            ),
            "mean_inference_runtime_s": statistics.mean(
                row["performance"]["inference_runtime_s"] for row in rows
            ),
            "max_peak_gpu_memory_mib": max(gpu_values) if gpu_values else None,
        }

    combined = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "projects": [
            {
                "project_id": report["project_id"],
                "title": report["title"],
                "lowest_wer_backend": report["lowest_wer_backend"],
                "lowest_cer_backend": report["lowest_cer_backend"],
                "backends": report["backends"],
            }
            for report in reports
        ],
        "aggregate": averages,
    }
    EVALUATION_ROOT.mkdir(parents=True, exist_ok=True)
    output = EVALUATION_ROOT / "lyrics_backend_comparison.json"
    output.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nLyrics backend comparison")
    for report in reports:
        print(f"\n{report['title']}")
        for backend, row in report["backends"].items():
            if row.get("status") == "not_run":
                print(f"  {backend:<18} not run (credentials/output unavailable)")
                continue
            performance = row["performance"]
            gpu_text = (
                f"{performance['peak_gpu_memory_mib']:5.0f} MiB"
                if performance["peak_gpu_memory_mib"] is not None
                else "cloud API"
            )
            cost = row["estimated_cost"].get("amount", 0.0)
            print(
                f"  {backend:<18} WER {row['word_error_rate'] * 100:5.1f}% | "
                f"CER {row['character_error_rate'] * 100:5.1f}% | "
                f"missing {row['missing_words']:2d} | inserted {row['inserted_words']:2d} | "
                f"{performance['inference_runtime_s']:5.1f}s | "
                f"{gpu_text:>10} | ${cost:.4f}"
            )

    print("\nThree-project means")
    for backend, row in averages.items():
        if row.get("status") == "not_run":
            print(f"  {backend:<18} not run")
            continue
        print(
            f"  {backend:<18} WER {row['mean_word_error_rate'] * 100:5.1f}% | "
            f"CER {row['mean_character_error_rate'] * 100:5.1f}% | "
            f"{row['mean_inference_runtime_s']:5.1f}s mean | "
            + (
                f"{row['max_peak_gpu_memory_mib']:5.0f} MiB max"
                if row["max_peak_gpu_memory_mib"] is not None
                else "cloud API"
            )
        )
    print(f"\nCreated: {output}")


if __name__ == "__main__":
    main()
