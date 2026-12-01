"""Run multi-label technique recognition and map it to notes and phrases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from app.ingest_project_audio import (
    PROJECTS_DIRECTORY,
    load_project,
    relative_to_project_root,
    resolve_project_path,
    save_project,
    set_stage_completed,
    set_stage_failed,
    set_stage_running,
    utc_now,
)
from app.multidataset_technique_dataset import (
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    TARGET_SAMPLE_RATE,
)
from app.model_config import (
    PRODUCTION_TECHNIQUE_CHECKPOINT,
    record_technique_checkpoint,
)
from app.technique_taxonomy import LABEL_CATEGORIES, TECHNIQUE_LABELS
from app.vocal_cnn import VocalTechniqueCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PRODUCTION_TECHNIQUE_CHECKPOINT
WINDOW_DURATION_SECONDS = 3.0
WINDOW_HOP_SECONDS = 1.5

DISPLAY_NAMES = {
    "belt": "Belt",
    "breathy": "Breathy singing",
    "straight_tone": "Straight tone",
    "vibrato": "Vibrato",
    "vocal_fry": "Vocal fry",
    "mixed_voice": "Mixed voice",
    "falsetto": "Falsetto",
    "pharyngeal": "Pharyngeal voice",
    "glissando": "Glissando",
}

# Event-like techniques should not appear throughout nearly an entire song.
# When that happens on unseen commercial audio it is a sign of domain-shift
# collapse, not a credible musical interpretation.
TRANSIENT_LABELS = {"vocal_fry", "glissando"}


def create_log_mel(audio: np.ndarray) -> torch.Tensor:
    expected_samples = int(TARGET_SAMPLE_RATE * WINDOW_DURATION_SECONDS)
    audio = np.pad(audio, (0, max(0, expected_samples - len(audio))))[:expected_samples]
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=TARGET_SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=60,
        fmax=10000,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    standard_deviation = float(np.std(log_mel))
    if standard_deviation > 0:
        log_mel = (log_mel - float(np.mean(log_mel))) / standard_deviation
    return torch.from_numpy(log_mel.astype(np.float32)).unsqueeze(0)


def label_threshold(
    label: str,
    thresholds: float | dict[str, float],
) -> float:
    if isinstance(thresholds, dict):
        return float(thresholds.get(label, 0.5))
    return float(thresholds)


def select_labels(
    probabilities: dict[str, float],
    thresholds: float | dict[str, float],
    disabled_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    disabled = disabled_labels or set()
    selected = [
        label
        for label in TECHNIQUE_LABELS
        if label not in disabled
        and probabilities.get(label, 0.0) >= label_threshold(label, thresholds)
    ]

    # Register labels are mutually exclusive in the displayed annotation.
    registers = [label for label in selected if LABEL_CATEGORIES[label] == "register"]
    if len(registers) > 1:
        best_register = max(registers, key=lambda label: probabilities[label])
        selected = [label for label in selected if label not in registers or label == best_register]

    return [
        {
            "label": label,
            "category": LABEL_CATEGORIES[label],
            "confidence": round(probabilities[label], 4),
        }
        for label in selected
    ]


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def map_windows_to_notes(
    notes: list[dict[str, str]],
    windows: list[dict[str, Any]],
    thresholds: float | dict[str, float],
    disabled_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for note in notes:
        start = float(note["start_time_s"])
        end = float(note["end_time_s"])
        weighted = {label: 0.0 for label in TECHNIQUE_LABELS}
        total_weight = 0.0
        supporting_windows: list[str] = []

        for window in windows:
            weight = overlap(start, end, window["start_time_s"], window["end_time_s"])
            if weight <= 0:
                continue
            total_weight += weight
            supporting_windows.append(window["window_id"])
            for label in TECHNIQUE_LABELS:
                weighted[label] += window["probabilities"][label] * weight

        probabilities = {
            label: weighted[label] / total_weight if total_weight else 0.0
            for label in TECHNIQUE_LABELS
        }
        labels = select_labels(probabilities, thresholds, disabled_labels)
        mapped.append(
            {
                "note_id": note["note_id"],
                "start_time_s": start,
                "end_time_s": end,
                "pitch_midi": int(float(note["pitch_midi"])),
                "supporting_window_ids": supporting_windows,
                "probabilities": {label: round(value, 4) for label, value in probabilities.items()},
                "labels": labels,
                "status": "confident" if labels else "uncertain",
                "mapping_level": "context_window_to_note",
            }
        )
    return mapped


def group_note_phrases(
    note_mappings: list[dict[str, Any]],
    phrase_gap: float,
    thresholds: float | dict[str, float],
    disabled_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    for note in note_mappings:
        if not groups or note["start_time_s"] - groups[-1][-1]["end_time_s"] > phrase_gap:
            groups.append([note])
        else:
            groups[-1].append(note)

    phrases: list[dict[str, Any]] = []
    for index, group in enumerate(groups, start=1):
        weighted = {label: 0.0 for label in TECHNIQUE_LABELS}
        total_duration = 0.0
        for note in group:
            duration = max(0.01, note["end_time_s"] - note["start_time_s"])
            total_duration += duration
            for label in TECHNIQUE_LABELS:
                weighted[label] += note["probabilities"][label] * duration
        probabilities = {
            label: weighted[label] / total_duration for label in TECHNIQUE_LABELS
        }
        labels = select_labels(probabilities, thresholds, disabled_labels)
        phrases.append(
            {
                "phrase_id": f"phrase_{index:03d}",
                "start_time_s": group[0]["start_time_s"],
                "end_time_s": group[-1]["end_time_s"],
                "note_ids": [note["note_id"] for note in group],
                "probabilities": {label: round(value, 4) for label, value in probabilities.items()},
                "labels": labels,
                "status": "confident" if labels else "uncertain",
            }
        )
    return phrases


def suppress_implausible_song_level_labels(
    windows: list[dict[str, Any]],
) -> dict[str, str]:
    """Reject transient techniques when the model collapses across a whole song."""
    if not windows:
        return {}

    vocal_fry_windows = sum(
        any(label["label"] == "vocal_fry" for label in window["labels"])
        for window in windows
    )
    if vocal_fry_windows / len(windows) >= 0.65:
        return {
            "vocal_fry": (
                "Suppressed because a transient technique was predicted in at least "
                "65% of overlapping song windows, indicating domain-shift collapse."
            )
        }
    return {}


def suppress_collapsed_phrase_labels(
    phrases: list[dict[str, Any]],
    thresholds: float | dict[str, float],
) -> dict[str, str]:
    """Suppress transient labels that fire on most lyric phrases."""
    if not phrases:
        return {}

    suppressed: dict[str, str] = {}
    for label in TRANSIENT_LABELS:
        positive_count = sum(
            phrase["probabilities"].get(label, 0.0)
            >= label_threshold(label, thresholds)
            for phrase in phrases
        )
        prevalence = positive_count / len(phrases)
        if prevalence >= 0.75:
            suppressed[label] = (
                "Suppressed because this transient label exceeded its validation "
                f"threshold in {prevalence:.0%} of lyric phrases, indicating "
                "song-level domain-shift collapse."
            )
    return suppressed


def smooth_phrase_probabilities(
    phrases: list[dict[str, Any]],
) -> list[dict[str, float]]:
    """Reduce isolated phrase flips with a small temporal weighted average."""
    smoothed: list[dict[str, float]] = []
    for index, phrase in enumerate(phrases):
        neighbours: list[tuple[dict[str, Any], float]] = [(phrase, 0.6)]
        if index > 0:
            neighbours.append((phrases[index - 1], 0.2))
        if index + 1 < len(phrases):
            neighbours.append((phrases[index + 1], 0.2))
        total_weight = sum(weight for _, weight in neighbours)
        smoothed.append(
            {
                label: sum(
                    item["probabilities"].get(label, 0.0) * weight
                    for item, weight in neighbours
                )
                / total_weight
                for label in TECHNIQUE_LABELS
            }
        )
    return smoothed


def choose_display_technique(
    probabilities: dict[str, float],
    thresholds: float | dict[str, float],
    disabled_labels: set[str],
) -> dict[str, str]:
    """Choose one user-facing label while retaining probabilities internally."""
    eligible = {
        label
        for label in TECHNIQUE_LABELS
        if label not in disabled_labels
        and probabilities.get(label, 0.0) >= label_threshold(label, thresholds)
    }

    # Prefer a clearly detected performance event. Otherwise report register,
    # which is more meaningful to a singer than a broad timbral descriptor.
    priority_groups = (
        ("belt", "vibrato", "breathy", "straight_tone", "vocal_fry", "glissando"),
        ("falsetto", "mixed_voice"),
        ("pharyngeal",),
    )
    selected: str | None = None
    for group in priority_groups:
        available = [label for label in group if label in eligible]
        if available:
            selected = max(available, key=lambda label: probabilities[label])
            break

    if selected is None:
        return {
            "label": "no_distinct_technique",
            "name": "No distinct technique detected",
            "statement": "No distinct vocal technique was detected in this phrase.",
            "mapping_level": "phrase",
        }

    name = DISPLAY_NAMES[selected]
    return {
        "label": selected,
        "name": name,
        "statement": f"This phrase is sung using {name.lower()}.",
        "mapping_level": "phrase",
    }


def group_by_lyric_lines(
    note_mappings: list[dict[str, Any]],
    lyric_lines: list[dict[str, Any]],
    thresholds: float | dict[str, float],
    disabled_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    phrases: list[dict[str, Any]] = []
    for line in lyric_lines:
        start = float(line["start_s"])
        end = float(line["end_s"])
        notes = [
            note
            for note in note_mappings
            if overlap(start, end, note["start_time_s"], note["end_time_s"]) > 0
        ]
        if not notes:
            continue

        weighted = {label: 0.0 for label in TECHNIQUE_LABELS}
        total_weight = 0.0
        for note in notes:
            weight = overlap(start, end, note["start_time_s"], note["end_time_s"])
            total_weight += weight
            for label in TECHNIQUE_LABELS:
                weighted[label] += note["probabilities"][label] * weight
        probabilities = {
            label: weighted[label] / total_weight if total_weight else 0.0
            for label in TECHNIQUE_LABELS
        }
        labels = select_labels(probabilities, thresholds, disabled_labels)
        phrases.append(
            {
                "phrase_id": str(line.get("line_id", f"line_{len(phrases) + 1:03d}")),
                "text": str(line.get("text", "")),
                "start_time_s": start,
                "end_time_s": end,
                "note_ids": [note["note_id"] for note in notes],
                "probabilities": {
                    label: round(value, 4) for label, value in probabilities.items()
                },
                "labels": labels,
                "status": "confident" if labels else "uncertain",
                "boundary_source": "aligned_lyric_line",
            }
        )
    return phrases


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[
    VocalTechniqueCNN,
    dict[str, int],
    dict[str, float],
    dict[str, float],
]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Combined technique checkpoint not found: {checkpoint_path}\n"
            "Train it with: python -m app.train_multidataset_technique"
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_to_index = checkpoint.get("label_to_index")
    if not isinstance(label_to_index, dict):
        raise ValueError("Checkpoint does not contain label_to_index metadata.")
    model = VocalTechniqueCNN(number_of_classes=len(label_to_index)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    display_thresholds = checkpoint.get("display_thresholds", {})
    candidate_thresholds = checkpoint.get("calibrated_thresholds", {})
    return (
        model,
        {str(label): int(index) for label, index in label_to_index.items()},
        {str(label): float(value) for label, value in display_thresholds.items()},
        {str(label): float(value) for label, value in candidate_thresholds.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recognize vocal techniques and map them to notes and phrases."
    )
    parser.add_argument("project_id")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override all calibrated per-class display thresholds.",
    )
    parser.add_argument("--phrase-gap", type=float, default=1.0)
    arguments = parser.parse_args()

    project_directory, metadata_file, metadata = load_project(arguments.project_id)
    stage_name = "technique_analysis"
    set_stage_running(metadata, stage_name)
    save_project(metadata_file, metadata)

    try:
        vocals_value = metadata["outputs"].get("vocals")
        notes_value = metadata["outputs"].get("quantized_notes") or metadata["outputs"].get("detected_notes")
        if not vocals_value or not notes_value:
            raise RuntimeError("Vocal separation and note transcription must complete first.")

        vocals_path = resolve_project_path(vocals_value)
        notes_path = resolve_project_path(notes_value)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        (
            model,
            checkpoint_labels,
            checkpoint_thresholds,
            candidate_thresholds,
        ) = load_checkpoint(
            arguments.checkpoint.resolve(), device
        )
        thresholds: float | dict[str, float] = (
            arguments.threshold
            if arguments.threshold is not None
            else checkpoint_thresholds
        )
        if not checkpoint_thresholds and arguments.threshold is None:
            thresholds = 0.5
        if not candidate_thresholds:
            candidate_thresholds = {label: 0.5 for label in TECHNIQUE_LABELS}
        unknown = set(checkpoint_labels) - set(TECHNIQUE_LABELS)
        if unknown:
            raise ValueError(f"Unknown checkpoint labels: {sorted(unknown)}")

        audio, _ = librosa.load(vocals_path, sr=TARGET_SAMPLE_RATE, mono=True)
        window_samples = int(WINDOW_DURATION_SECONDS * TARGET_SAMPLE_RATE)
        hop_samples = int(WINDOW_HOP_SECONDS * TARGET_SAMPLE_RATE)
        windows: list[dict[str, Any]] = []

        for number, start_sample in enumerate(range(0, len(audio), hop_samples), start=1):
            segment = audio[start_sample : start_sample + window_samples]
            rms = float(np.sqrt(np.mean(segment**2))) if len(segment) else 0.0
            if rms < 0.002:
                continue
            tensor = create_log_mel(segment).unsqueeze(0).to(device)
            with torch.no_grad():
                raw_probabilities = torch.sigmoid(model(tensor))[0].cpu()
            probabilities = {
                label: float(raw_probabilities[index])
                for label, index in checkpoint_labels.items()
            }
            start_time = start_sample / TARGET_SAMPLE_RATE
            end_time = min((start_sample + window_samples) / TARGET_SAMPLE_RATE, len(audio) / TARGET_SAMPLE_RATE)
            windows.append(
                {
                    "window_id": f"window_{number:04d}",
                    "start_time_s": round(start_time, 4),
                    "end_time_s": round(end_time, 4),
                    "rms": round(rms, 6),
                    "probabilities": {label: round(probabilities.get(label, 0.0), 4) for label in TECHNIQUE_LABELS},
                    "labels": select_labels(probabilities, thresholds),
                    "status": (
                        "confident"
                        if select_labels(probabilities, thresholds)
                        else "uncertain"
                    ),
                }
            )

        with notes_path.open("r", encoding="utf-8") as file:
            notes = list(csv.DictReader(file))

        suppressed_labels = suppress_implausible_song_level_labels(windows)
        disabled_labels = set(suppressed_labels)
        for window in windows:
            labels = select_labels(
                window["probabilities"], thresholds, disabled_labels
            )
            window["labels"] = labels
            window["status"] = "confident" if labels else "uncertain"

        note_mappings = map_windows_to_notes(
            notes, windows, thresholds, disabled_labels
        )

        phrase_boundary_source = "note_gap"
        word_alignment_value = metadata["outputs"].get("word_alignment")
        phrase_mappings: list[dict[str, Any]] = []
        lyric_lines: list[dict[str, Any]] = []
        if word_alignment_value:
            word_alignment_path = resolve_project_path(word_alignment_value)
            if word_alignment_path.exists():
                word_alignment = json.loads(
                    word_alignment_path.read_text(encoding="utf-8")
                )
                lyric_lines = word_alignment.get("lines", [])
                phrase_mappings = group_by_lyric_lines(
                    note_mappings,
                    lyric_lines,
                    thresholds,
                    disabled_labels,
                )
                if phrase_mappings:
                    phrase_boundary_source = "aligned_lyric_lines"

        if not phrase_mappings:
            phrase_mappings = group_note_phrases(
                note_mappings,
                arguments.phrase_gap,
                thresholds,
                disabled_labels,
            )

        # A model that calls almost every phrase glissando or vocal fry has
        # collapsed on the commercial-song domain. Suppress those transient
        # classes before choosing the single label shown to users.
        phrase_suppression = suppress_collapsed_phrase_labels(
            phrase_mappings,
            candidate_thresholds,
        )
        suppressed_labels.update(phrase_suppression)
        disabled_labels = set(suppressed_labels)

        for collection in (windows, note_mappings, phrase_mappings):
            for item in collection:
                item["labels"] = select_labels(
                    item["probabilities"], thresholds, disabled_labels
                )
                item["status"] = "confident" if item["labels"] else "uncertain"

        for collection in (windows, note_mappings, phrase_mappings):
            for item in collection:
                candidates = select_labels(
                    item["probabilities"], candidate_thresholds, disabled_labels
                )
                item["candidate_labels"] = candidates
                if not item["labels"] and candidates:
                    item["status"] = "review_required"

        smoothed_probabilities = smooth_phrase_probabilities(phrase_mappings)
        phrase_by_id: dict[str, dict[str, Any]] = {}
        for phrase, probabilities in zip(phrase_mappings, smoothed_probabilities):
            display_technique = choose_display_technique(
                probabilities,
                candidate_thresholds,
                disabled_labels,
            )
            phrase["display_technique"] = display_technique
            phrase_by_id[phrase["phrase_id"]] = display_technique

        # Words inherit the enclosing phrase label. This gives the interface a
        # simple word-level map without pretending each word was independently
        # classified by a syllable-level model.
        word_mappings: list[dict[str, Any]] = []
        for line in lyric_lines:
            phrase_id = str(line.get("line_id", ""))
            display_technique = phrase_by_id.get(phrase_id)
            if not display_technique:
                continue
            for word in line.get("words", []):
                word_mappings.append(
                    {
                        "word_id": word.get("word_id"),
                        "text": word.get("text", ""),
                        "start_time_s": word.get("start_s"),
                        "end_time_s": word.get("end_s"),
                        "phrase_id": phrase_id,
                        "display_technique": display_technique,
                        "mapping_level": "phrase_inherited",
                    }
                )

        output_directory = project_directory / "working" / "analysis" / "techniques"
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "technique_analysis.json"
        result = {
            "schema_version": 2,
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "checkpoint": arguments.checkpoint.name,
            "thresholds": thresholds,
            "candidate_thresholds": candidate_thresholds,
            "threshold_policy": (
                "manual_global_override"
                if arguments.threshold is not None
                else "validation_calibrated_conservative_per_class"
            ),
            "song_level_suppressed_labels": suppressed_labels,
            "window_duration_s": WINDOW_DURATION_SECONDS,
            "window_hop_s": WINDOW_HOP_SECONDS,
            "mapping_claim": "phrase-level analysis with contextual note mapping",
            "candidate_claim": (
                "Candidate labels maximize validation F1 and require human review; "
                "only labels are eligible for automatic score annotation."
            ),
            "display_claim": (
                "The interface shows one temporally smoothed phrase-level label. "
                "Word labels inherit the phrase result and are not independent "
                "word or syllable classifications."
            ),
            "phrase_boundary_source": phrase_boundary_source,
            "windows": windows,
            "note_mappings": note_mappings,
            "phrase_mappings": phrase_mappings,
            "word_mappings": word_mappings,
        }
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        metadata["outputs"]["technique_analysis"] = relative_to_project_root(output_path)
        record_technique_checkpoint(metadata, arguments.checkpoint)
        set_stage_completed(metadata, stage_name)
        save_project(metadata_file, metadata)
        print(f"Technique windows: {len(windows)}")
        print(f"Mapped notes: {len(note_mappings)}")
        print(f"Mapped phrases: {len(phrase_mappings)}")
        print(f"Mapped words: {len(word_mappings)}")
        if suppressed_labels:
            print("Suppressed labels: " + ", ".join(sorted(suppressed_labels)))
        display_counts: dict[str, int] = {}
        for phrase in phrase_mappings:
            name = phrase["display_technique"]["name"]
            display_counts[name] = display_counts.get(name, 0) + 1
        print("Displayed phrase techniques:")
        for name, count in sorted(display_counts.items()):
            print(f"  {name}: {count}")
        print(f"Created: {output_path}")

    except Exception as error:
        set_stage_failed(metadata, stage_name, f"{type(error).__name__}: {error}")
        save_project(metadata_file, metadata)
        raise


if __name__ == "__main__":
    main()
