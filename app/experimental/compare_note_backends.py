from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from app.ingest_project_audio import load_project, resolve_project_path


def read_notes(path: Path) -> list[dict[str, float]]:
    notes: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            notes.append(
                {
                    "start": float(row["start_time_s"]),
                    "end": float(row["end_time_s"]),
                    "duration": float(row["duration_s"]),
                    "pitch": float(row.get("pitch_midi_float", row["pitch_midi"])),
                    "rounded_pitch": float(row["pitch_midi"]),
                }
            )
    return sorted(notes, key=lambda item: (item["start"], item["end"]))


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def metrics(notes: list[dict[str, float]]) -> dict[str, Any]:
    durations = [item["duration"] for item in notes]
    intervals = [
        abs(current["pitch"] - previous["pitch"])
        for previous, current in zip(notes, notes[1:])
    ]
    same_pitch_boundaries = []
    near_pitch_boundaries = []
    for previous, current in zip(notes, notes[1:]):
        gap = current["start"] - previous["end"]
        pitch_change = abs(current["pitch"] - previous["pitch"])
        if -0.02 <= gap <= 0.05 and current["rounded_pitch"] == previous["rounded_pitch"]:
            same_pitch_boundaries.append(
                {
                    "time_s": current["start"],
                    "gap_s": gap,
                    "pitch": current["rounded_pitch"],
                }
            )
        if -0.02 <= gap <= 0.05 and pitch_change <= 0.35:
            near_pitch_boundaries.append(
                {
                    "time_s": current["start"],
                    "gap_s": gap,
                    "pitch_change_semitones": pitch_change,
                }
            )
    span = max((item["end"] for item in notes), default=0.0) - min(
        (item["start"] for item in notes), default=0.0
    )
    return {
        "note_count": len(notes),
        "note_rate_per_active_second": len(notes) / span if span > 0 else None,
        "under_130ms": sum(value < 0.13 for value in durations),
        "under_250ms": sum(value < 0.25 for value in durations),
        "duration_min_s": min(durations) if durations else None,
        "duration_p25_s": percentile(durations, 0.25),
        "duration_median_s": median(durations) if durations else None,
        "duration_mean_s": mean(durations) if durations else None,
        "duration_p75_s": percentile(durations, 0.75),
        "duration_max_s": max(durations) if durations else None,
        "mean_adjacent_pitch_change_semitones": mean(intervals) if intervals else None,
        "same_rounded_pitch_adjacent_boundary_count": len(same_pitch_boundaries),
        "near_continuous_pitch_boundary_count": len(near_pitch_boundaries),
        "same_pitch_boundary_candidates": same_pitch_boundaries,
        "near_pitch_boundary_candidates": near_pitch_boundaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Basic Pitch and GAME note diagnostics.")
    parser.add_argument("project_id")
    arguments = parser.parse_args()

    project_directory, _, project = load_project(arguments.project_id)
    basic_value = project.get("outputs", {}).get("quantized_notes") or project.get("outputs", {}).get("detected_notes")
    if not basic_value:
        raise RuntimeError("Project does not contain Basic Pitch quantized notes.")
    basic_path = resolve_project_path(basic_value)
    game_directory = project_directory / "working" / "analysis" / "notes" / "game"
    game_path = game_directory / "game_notes.csv"
    game_metadata_path = game_directory / "game_metadata.json"
    if not game_path.exists():
        raise FileNotFoundError(f"GAME output not found: {game_path}")

    basic_notes = read_notes(basic_path)
    game_notes = read_notes(game_path)
    basic_metrics = metrics(basic_notes)
    game_metrics = metrics(game_notes)
    game_metadata = json.loads(game_metadata_path.read_text(encoding="utf-8"))

    result = {
        "project_id": arguments.project_id,
        "comparison_status": "proxy diagnostics; manual score inspection still required",
        "inputs": {"basic_pitch": str(basic_path), "game": str(game_path)},
        "basic_pitch": basic_metrics,
        "game": {
            **game_metrics,
            "runtime_s": game_metadata.get("performance", {}).get("runtime_s"),
            "gpu_memory": game_metadata.get("performance", {}).get("gpu_memory"),
        },
        "difference_game_minus_basic": {
            "note_count": game_metrics["note_count"] - basic_metrics["note_count"],
            "under_130ms": game_metrics["under_130ms"] - basic_metrics["under_130ms"],
            "under_250ms": game_metrics["under_250ms"] - basic_metrics["under_250ms"],
            "same_pitch_boundaries": (
                game_metrics["same_rounded_pitch_adjacent_boundary_count"]
                - basic_metrics["same_rounded_pitch_adjacent_boundary_count"]
            ),
        },
    }
    output_path = game_directory / "basic_pitch_vs_game.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Project: {project['title']}")
    print("\nMetric                              Basic Pitch      GAME")
    print("-" * 62)
    rows = [
        ("Total notes", "note_count"),
        ("Notes under 130 ms", "under_130ms"),
        ("Notes under 250 ms", "under_250ms"),
        ("Median duration (s)", "duration_median_s"),
        ("Adjacent same-pitch boundaries", "same_rounded_pitch_adjacent_boundary_count"),
        ("Near-continuous pitch boundaries", "near_continuous_pitch_boundary_count"),
    ]
    for label, metric_name in rows:
        print(f"{label:<35} {str(basic_metrics[metric_name]):>11} {str(game_metrics[metric_name]):>11}")
    print(f"\nGAME runtime: {game_metadata.get('performance', {}).get('runtime_s'):.2f}s")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
