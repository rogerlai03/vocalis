from __future__ import annotations

import os
import subprocess
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from app.ingest_project_audio import (
    PROJECT_ROOT,
    load_project,
    relative_to_project_root,
    resolve_project_path,
    run_command,
    save_project,
    set_stage_completed,
    set_stage_failed,
    set_stage_running,
    utc_now,
)


ANALYSIS_SAMPLE_RATE = 22050
ONSET_HOP_LENGTH = 512
SUBDIVISIONS_PER_BEAT = 4
MINIMUM_FREQUENCY_HZ = 65.41
MAXIMUM_FREQUENCY_HZ = 1046.50


def load_tempo(metadata: dict[str, Any]) -> tuple[float, np.ndarray]:
    stored_path = metadata["outputs"].get("tempo_analysis")

    if not stored_path:
        raise RuntimeError(
            "Tempo analysis is missing. Run "
            "app.analyze_project_music first."
        )

    path = resolve_project_path(stored_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    bpm = float(data["estimated_bpm"])
    beat_times = np.array(
        [float(item["time_s"]) for item in data.get("beats", [])],
        dtype=float,
    )

    return bpm, beat_times


def find_output(directory: Path, suffixes: tuple[str, ...]) -> Path:
    candidates = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )

    if not candidates:
        raise FileNotFoundError(
            "Basic Pitch did not create an expected output: "
            f"{suffixes}"
        )

    preferred = [
        path
        for path in candidates
        if "basic_pitch" in path.stem.lower()
    ]

    return preferred[0] if preferred else candidates[0]


def read_notes(path: Path) -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        fields = {
            name.strip().lower(): name
            for name in reader.fieldnames
            if name is not None
        }

        required = {
            "start_time_s",
            "end_time_s",
            "pitch_midi",
            "velocity",
        }

        missing = required - set(fields)

        if missing:
            raise ValueError(
                "Basic Pitch CSV is missing columns: "
                f"{sorted(missing)}"
            )

        for row in reader:
            start = float(row[fields["start_time_s"]])
            end = float(row[fields["end_time_s"]])

            if end <= start:
                continue

            notes.append(
                {
                    "start": start,
                    "end": end,
                    "pitch": int(round(float(row[fields["pitch_midi"]]))),
                    "velocity": int(round(float(row[fields["velocity"]]))),
                }
            )

    return sorted(notes, key=lambda item: (item["start"], item["pitch"]))


def save_notes(notes: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "start_time_s",
                "end_time_s",
                "pitch_midi",
                "velocity",
                "duration_s",
            ],
        )
        writer.writeheader()

        for note in notes:
            writer.writerow(
                {
                    "start_time_s": round(float(note["start"]), 6),
                    "end_time_s": round(float(note["end"]), 6),
                    "pitch_midi": int(note["pitch"]),
                    "velocity": int(note["velocity"]),
                    "duration_s": round(
                        float(note["end"]) - float(note["start"]),
                        6,
                    ),
                }
            )


def calculate_rms(
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
) -> float:
    start_sample = max(0, int(round(start * sample_rate)))
    end_sample = min(len(audio), int(round(end * sample_rate)))
    segment = audio[start_sample:end_sample]

    if len(segment) == 0:
        return 0.0

    return float(np.sqrt(np.mean(np.square(segment))))


def attach_yin_pitch_support(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    """Score Basic Pitch candidates against an independent F0 contour."""
    analysis_audio = librosa.resample(
        audio,
        orig_sr=sample_rate,
        target_sr=ANALYSIS_SAMPLE_RATE,
    )
    f0 = librosa.yin(
        analysis_audio,
        fmin=MINIMUM_FREQUENCY_HZ,
        fmax=MAXIMUM_FREQUENCY_HZ,
        sr=ANALYSIS_SAMPLE_RATE,
        hop_length=ONSET_HOP_LENGTH,
    )
    frame_rms = librosa.feature.rms(
        y=analysis_audio,
        frame_length=2048,
        hop_length=ONSET_HOP_LENGTH,
    )[0]
    shared_length = min(len(f0), len(frame_rms))
    f0 = f0[:shared_length]
    frame_rms = frame_rms[:shared_length]
    f0[frame_rms < 0.004] = np.nan
    frame_times = librosa.times_like(
        f0,
        sr=ANALYSIS_SAMPLE_RATE,
        hop_length=ONSET_HOP_LENGTH,
    )
    midi_contour = np.where(
        np.isfinite(f0),
        librosa.hz_to_midi(f0),
        np.nan,
    )

    for note in notes:
        frame_mask = (
            (frame_times >= float(note["start"]))
            & (frame_times < float(note["end"]))
            & np.isfinite(midi_contour)
        )
        values = midi_contour[frame_mask]
        if not len(values):
            note["yin_support"] = 0.0
            note["yin_error"] = 12.0
            continue
        errors = np.abs(values - float(note["pitch"]))
        note["yin_support"] = float(np.mean(errors <= 1.0))
        note["yin_error"] = float(np.median(errors))


def clean_notes(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
) -> tuple[list[dict[str, Any]], int, float]:
    global_rms = float(np.sqrt(np.mean(np.square(audio))))
    silence_threshold = max(0.002, global_rms * 0.02)

    audible = [
        note
        for note in notes
        if calculate_rms(
            audio,
            sample_rate,
            float(note["start"]),
            float(note["end"]),
        )
        >= silence_threshold
    ]

    ordered = sorted(
        audible,
        key=lambda item: -(
            int(item["velocity"])
            + 50.0 * float(item.get("yin_support", 0.0))
            - 8.0 * min(float(item.get("yin_error", 12.0)), 4.0)
        ),
    )
    accepted: list[dict[str, Any]] = []

    for note in ordered:
        reject = False

        for existing in accepted:
            overlap = max(
                0.0,
                min(float(note["end"]), float(existing["end"]))
                - max(float(note["start"]), float(existing["start"])),
            )

            if overlap <= 0:
                continue

            shortest = min(
                float(note["end"]) - float(note["start"]),
                float(existing["end"]) - float(existing["start"]),
            )

            if shortest <= 0:
                continue

            overlap_ratio = overlap / shortest
            pitch_difference = abs(
                int(note["pitch"]) - int(existing["pitch"])
            )

            # A separated lead vocal is monophonic. Basic Pitch is a
            # polyphonic model, so accompaniment residue can otherwise leave
            # simultaneous nearby pitches in the melody. Prefer the stronger
            # candidate whenever different pitches substantially overlap.
            if overlap_ratio >= 0.5 and pitch_difference >= 1:
                reject = True
                break

        if not reject:
            accepted.append(note.copy())

    accepted.sort(key=lambda item: (item["start"], item["pitch"]))
    return accepted, len(audible), silence_threshold


def detect_onsets(
    audio_file: Path,
) -> list[dict[str, float]]:
    audio, sample_rate = librosa.load(
        audio_file,
        sr=ANALYSIS_SAMPLE_RATE,
        mono=True,
    )

    envelope = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate,
        hop_length=ONSET_HOP_LENGTH,
    )

    frames = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=sample_rate,
        hop_length=ONSET_HOP_LENGTH,
        backtrack=False,
        units="frames",
    )

    times = librosa.frames_to_time(
        frames,
        sr=sample_rate,
        hop_length=ONSET_HOP_LENGTH,
    )

    return [
        {
            "time": float(time_value),
            "strength": float(envelope[int(frame)]),
        }
        for frame, time_value in zip(frames, times)
        if 0 <= int(frame) < len(envelope)
    ]


def save_onsets(
    onsets: list[dict[str, float]],
    path: Path,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["time_s", "strength"])
        writer.writeheader()

        for onset in onsets:
            writer.writerow(
                {
                    "time_s": round(onset["time"], 6),
                    "strength": round(onset["strength"], 6),
                }
            )


def refine_notes(
    notes: list[dict[str, Any]],
    onsets: list[dict[str, float]],
    protected_onsets: list[float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float | None]:
    strengths = [item["strength"] for item in onsets]
    threshold = (
        float(np.percentile(strengths, 65))
        if strengths
        else None
    )

    refined: list[dict[str, Any]] = []
    merges: list[dict[str, Any]] = []

    for note in notes:
        if not refined:
            refined.append(note.copy())
            continue

        previous = refined[-1]
        gap = float(note["start"]) - float(previous["end"])
        same_pitch = int(note["pitch"]) == int(previous["pitch"])
        close = -0.01 <= gap <= 0.02

        strong_onset = False

        if threshold is not None:
            strong_onset = any(
                abs(item["time"] - float(note["start"])) <= 0.08
                and item["strength"] >= threshold
                for item in onsets
            )

        lyric_onset = any(
            abs(onset_time - float(note["start"])) <= 0.09
            for onset_time in (protected_onsets or [])
        )

        if same_pitch and close and not strong_onset and not lyric_onset:
            old_end = float(previous["end"])
            previous["end"] = max(old_end, float(note["end"]))
            previous["velocity"] = max(
                int(previous["velocity"]),
                int(note["velocity"]),
            )
            merges.append(
                {
                    "pitch_midi": int(previous["pitch"]),
                    "previous_end_s": old_end,
                    "second_start_s": float(note["start"]),
                    "second_end_s": float(note["end"]),
                }
            )
        else:
            refined.append(note.copy())

    return refined, merges, threshold


def load_aligned_word_onsets(metadata: dict[str, Any]) -> list[float]:
    """Use aligned words to protect genuine repeated-note boundaries."""
    stored_path = metadata.get("outputs", {}).get("word_alignment")
    if not stored_path:
        return []

    path = resolve_project_path(stored_path)
    if not path.exists():
        return []

    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        float(word["start_s"])
        for line in data.get("lines", [])
        for word in line.get("words", [])
        if word.get("start_s") is not None
    ]


def ensure_beats(
    bpm: float,
    beat_times: np.ndarray,
    duration_s: float,
) -> tuple[np.ndarray, str]:
    if len(beat_times) >= 2:
        return beat_times, "detected_beats"

    beat_duration = 60.0 / bpm
    fallback = np.arange(
        0.0,
        duration_s + beat_duration,
        beat_duration,
        dtype=float,
    )
    return fallback, "regular_grid_fallback"


def time_to_beat(
    time_value: float,
    beat_times: np.ndarray,
) -> float:
    positions = np.arange(len(beat_times), dtype=float)

    if time_value < beat_times[0]:
        beat_duration = beat_times[1] - beat_times[0]
        return (time_value - beat_times[0]) / beat_duration

    if time_value > beat_times[-1]:
        beat_duration = beat_times[-1] - beat_times[-2]
        return float(
            len(beat_times)
            - 1
            + (time_value - beat_times[-1]) / beat_duration
        )

    return float(np.interp(time_value, beat_times, positions))


def duration_name(value: float) -> str:
    names = {
        0.25: "sixteenth",
        0.5: "eighth",
        0.75: "dotted eighth",
        1.0: "quarter",
        1.5: "dotted quarter",
        2.0: "half",
        3.0: "dotted half",
        4.0: "whole",
    }
    return names.get(round(value, 2), "custom")


def quantize_notes(
    notes: list[dict[str, Any]],
    beat_times: np.ndarray,
) -> list[dict[str, Any]]:
    quantized = []
    minimum_duration = 1.0 / SUBDIVISIONS_PER_BEAT

    for index, note in enumerate(notes, start=1):
        raw_start = time_to_beat(float(note["start"]), beat_times)
        raw_end = time_to_beat(float(note["end"]), beat_times)

        start_beat = (
            round(raw_start * SUBDIVISIONS_PER_BEAT)
            / SUBDIVISIONS_PER_BEAT
        )
        end_beat = (
            round(raw_end * SUBDIVISIONS_PER_BEAT)
            / SUBDIVISIONS_PER_BEAT
        )

        if end_beat <= start_beat:
            end_beat = start_beat + minimum_duration

        duration_beats = end_beat - start_beat

        quantized.append(
            {
                "note_id": f"note_{index:04d}",
                "start_time_s": float(note["start"]),
                "end_time_s": float(note["end"]),
                "duration_s": float(note["end"]) - float(note["start"]),
                "pitch_midi": int(note["pitch"]),
                "velocity": int(note["velocity"]),
                "raw_start_beat": raw_start,
                "raw_end_beat": raw_end,
                "start_beat": start_beat,
                "end_beat": end_beat,
                "duration_beats": duration_beats,
                "duration_name": duration_name(duration_beats),
            }
        )

    # Independent rounding can create small overlaps even when the acoustic
    # events are monophonic. Resolve them before MIDI/MusicXML generation so
    # notation software does not create unexpected parallel voices.
    monophonic: list[dict[str, Any]] = []
    for current in sorted(
        quantized,
        key=lambda item: (item["start_beat"], -item["velocity"]),
    ):
        if not monophonic:
            monophonic.append(current)
            continue

        previous = monophonic[-1]
        if current["start_beat"] < previous["end_beat"]:
            if current["start_beat"] <= previous["start_beat"]:
                if current["velocity"] > previous["velocity"]:
                    monophonic[-1] = current
                continue

            trimmed_duration = current["start_beat"] - previous["start_beat"]
            if trimmed_duration >= minimum_duration:
                previous["end_beat"] = current["start_beat"]
                previous["duration_beats"] = trimmed_duration
                previous["duration_name"] = duration_name(trimmed_duration)
            elif current["velocity"] > previous["velocity"]:
                monophonic.pop()
            else:
                continue

        monophonic.append(current)

    for index, item in enumerate(monophonic, start=1):
        item["note_id"] = f"note_{index:04d}"

    return monophonic


def save_quantized(
    notes: list[dict[str, Any]],
    path: Path,
) -> None:
    fieldnames = [
        "note_id",
        "start_time_s",
        "end_time_s",
        "duration_s",
        "pitch_midi",
        "velocity",
        "raw_start_beat",
        "raw_end_beat",
        "start_beat",
        "end_beat",
        "duration_beats",
        "duration_name",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for note in notes:
            row = dict(note)

            for key in (
                "start_time_s",
                "end_time_s",
                "duration_s",
                "raw_start_beat",
                "raw_end_beat",
            ):
                row[key] = round(float(row[key]), 6)

            writer.writerow(row)


def write_processed_midi(
    notes: list[dict[str, Any]],
    bpm: float,
    beat_origin_s: float,
    path: Path,
) -> None:
    """Write MIDI from the selected, quantized note events.

    Basic Pitch's raw MIDI is useful for comparison, but it does not include
    this pipeline's cleaning and rhythmic quantization. The production MIDI
    must therefore be generated from the final events used by the score.
    """

    if bpm <= 0:
        raise ValueError(f"BPM must be positive, received: {bpm}")

    seconds_per_beat = 60.0 / bpm
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(
        program=0,
        name="Processed Vocal Melody",
    )

    for note in notes:
        start = max(
            0.0,
            beat_origin_s
            + float(note["start_beat"]) * seconds_per_beat,
        )
        end = max(
            start + 0.01,
            beat_origin_s
            + float(note["end_beat"]) * seconds_per_beat,
        )

        instrument.notes.append(
            pretty_midi.Note(
                velocity=max(1, min(127, int(note["velocity"]))),
                pitch=max(0, min(127, int(note["pitch_midi"]))),
                start=start,
                end=end,
            )
        )

    midi.instruments.append(instrument)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Basic Pitch and project-aware "
            "vocal note processing."
        )
    )
    parser.add_argument("project_id")
    parser.add_argument(
        "--note-boundary-source",
        choices=("auto", "cleaned", "refined"),
        default="auto",
        help=(
            "Choose which note boundaries become the production output. "
            "Auto uses lyric-aware refinement when aligned words are present, "
            "otherwise it preserves cleaned Basic Pitch events."
        ),
    )
    arguments = parser.parse_args()

    project_directory, metadata_file, metadata = load_project(
        arguments.project_id
    )

    stage_name = "note_transcription"
    set_stage_running(metadata, stage_name)
    save_project(metadata_file, metadata)

    log_file = project_directory / "logs" / "note_transcription.log"
    log_file.write_text(
        "Project note transcription log\n"
        f"Project ID: {arguments.project_id}\n"
        f"Started: {utc_now()}\n",
        encoding="utf-8",
    )

    try:
        vocals_value = metadata["outputs"].get("vocals")

        if not vocals_value:
            raise RuntimeError(
                "Separated vocals are missing. Run "
                "app.separate_project_vocals first."
            )

        vocals_file = resolve_project_path(vocals_value)
        bpm, beat_times = load_tempo(metadata)

        note_directory = (
            project_directory
            / "working"
            / "analysis"
            / "notes"
        )
        raw_directory = note_directory / "raw_basic_pitch"
        scores_directory = project_directory / "output" / "scores"

        note_directory.mkdir(parents=True, exist_ok=True)
        scores_directory.mkdir(parents=True, exist_ok=True)

        if raw_directory.exists():
            shutil.rmtree(raw_directory)

        raw_directory.mkdir(parents=True, exist_ok=True)

        original_file = note_directory / "original_notes.csv"
        cleaned_file = note_directory / "cleaned_notes.csv"
        refined_file = note_directory / "refined_notes.csv"
        quantized_file = note_directory / "quantized_notes.csv"
        quantized_cleaned_file = (
            note_directory / "quantized_notes_cleaned.csv"
        )
        quantized_refined_file = (
            note_directory / "quantized_notes_refined.csv"
        )
        onsets_file = note_directory / "vocal_onsets.csv"
        metadata_output = note_directory / "note_transcription.json"
        raw_midi_output = (
            scores_directory / "vocal_notes_basic_pitch_raw.mid"
        )
        midi_output = scores_directory / "vocal_notes_processed.mid"

        print(f"Project: {metadata['title']}")
        print(f"Vocals: {vocals_file}")
        print("Running Basic Pitch...")

        command = [
            sys.executable,
            "-m",
            "basic_pitch.predict",
            "--save-midi",
            "--save-note-events",
            "--minimum-frequency",
            str(MINIMUM_FREQUENCY_HZ),
            "--maximum-frequency",
            str(MAXIMUM_FREQUENCY_HZ),
            "--midi-tempo",
            str(int(round(bpm))),
            str(raw_directory),
            str(vocals_file),
        ]

        run_command(
            command,
            log_file,
            "Basic Pitch inference",
        )

        raw_csv = find_output(raw_directory, (".csv",))
        raw_midi = find_output(raw_directory, (".mid", ".midi"))

        original_notes = read_notes(raw_csv)
        save_notes(original_notes, original_file)
        shutil.copy2(raw_midi, raw_midi_output)

        audio, sample_rate = sf.read(vocals_file, always_2d=False)
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        print("Checking note candidates against the vocal pitch contour...")
        attach_yin_pitch_support(
            original_notes,
            audio,
            int(sample_rate),
        )

        cleaned_notes, audible_count, silence_threshold = clean_notes(
            original_notes,
            audio,
            int(sample_rate),
        )
        save_notes(cleaned_notes, cleaned_file)

        onsets = detect_onsets(vocals_file)
        save_onsets(onsets, onsets_file)

        protected_word_onsets = load_aligned_word_onsets(metadata)
        refined_notes, merges, onset_threshold = refine_notes(
            cleaned_notes,
            onsets,
            protected_word_onsets,
        )
        save_notes(refined_notes, refined_file)

        duration_s = len(audio) / float(sample_rate)
        beat_times, beat_source = ensure_beats(
            bpm,
            beat_times,
            duration_s,
        )

        quantized_cleaned_notes = quantize_notes(cleaned_notes, beat_times)
        quantized_refined_notes = quantize_notes(refined_notes, beat_times)

        save_quantized(quantized_cleaned_notes, quantized_cleaned_file)
        save_quantized(quantized_refined_notes, quantized_refined_file)

        production_boundary_source = arguments.note_boundary_source
        if production_boundary_source == "auto":
            production_boundary_source = (
                "refined" if protected_word_onsets else "cleaned"
            )

        if production_boundary_source == "refined":
            quantized_notes = quantized_refined_notes
        else:
            quantized_notes = quantized_cleaned_notes

        save_quantized(quantized_notes, quantized_file)

        beat_origin_s = float(beat_times[0])
        write_processed_midi(
            notes=quantized_notes,
            bpm=bpm,
            beat_origin_s=beat_origin_s,
            path=midi_output,
        )

        result = {
            "schema_version": 1,
            "project_id": metadata["project_id"],
            "created_at_utc": utc_now(),
            "audio_file": relative_to_project_root(vocals_file),
            "settings": {
                "minimum_frequency_hz": MINIMUM_FREQUENCY_HZ,
                "maximum_frequency_hz": MAXIMUM_FREQUENCY_HZ,
                "subdivisions_per_beat": SUBDIVISIONS_PER_BEAT,
                "estimated_bpm": bpm,
                "beat_source": beat_source,
                "beat_origin_s": beat_origin_s,
                "note_boundary_source": production_boundary_source,
                "note_boundary_request": arguments.note_boundary_source,
                "protected_word_onsets": len(protected_word_onsets),
            },
            "cleanup": {
                "silence_threshold_rms": silence_threshold,
                "onset_strength_threshold": onset_threshold,
                "selective_merges": merges,
                "refinement_is_experimental": True,
            },
            "counts": {
                "original": len(original_notes),
                "after_silence_removal": audible_count,
                "after_harmonic_removal": len(cleaned_notes),
                "refined": len(refined_notes),
                "quantized_cleaned": len(quantized_cleaned_notes),
                "quantized_refined": len(quantized_refined_notes),
                "quantized": len(quantized_notes),
                "vocal_onsets": len(onsets),
            },
            "outputs": {
                "original_notes": relative_to_project_root(original_file),
                "cleaned_notes": relative_to_project_root(cleaned_file),
                "refined_notes": relative_to_project_root(refined_file),
                "quantized_notes": relative_to_project_root(quantized_file),
                "quantized_cleaned_notes": relative_to_project_root(
                    quantized_cleaned_file
                ),
                "quantized_refined_notes": relative_to_project_root(
                    quantized_refined_file
                ),
                "vocal_onsets": relative_to_project_root(onsets_file),
                "processed_midi": relative_to_project_root(midi_output),
                "raw_basic_pitch_midi": relative_to_project_root(
                    raw_midi_output
                ),
            },
        }

        metadata_output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        outputs = metadata["outputs"]
        outputs["detected_notes"] = relative_to_project_root(quantized_file)
        outputs["raw_detected_notes"] = relative_to_project_root(original_file)
        outputs["cleaned_notes"] = relative_to_project_root(cleaned_file)
        outputs["refined_notes"] = relative_to_project_root(refined_file)
        outputs["quantized_notes"] = relative_to_project_root(quantized_file)
        outputs["quantized_cleaned_notes"] = relative_to_project_root(
            quantized_cleaned_file
        )
        outputs["quantized_refined_notes"] = relative_to_project_root(
            quantized_refined_file
        )
        outputs["vocal_onsets"] = relative_to_project_root(onsets_file)
        outputs["note_midi"] = relative_to_project_root(midi_output)
        outputs["raw_note_midi"] = relative_to_project_root(raw_midi_output)
        outputs["note_transcription"] = relative_to_project_root(metadata_output)

        set_stage_completed(metadata, stage_name)
        save_project(metadata_file, metadata)

        print("\nNote transcription completed.")
        print(f"Original detections: {len(original_notes)}")
        print(f"After silence removal: {audible_count}")
        print(f"After harmonic removal: {len(cleaned_notes)}")
        print(f"Selective merges: {len(merges)}")
        print(f"Refined notes: {len(refined_notes)}")
        print(
            "Production boundary source: "
            f"{production_boundary_source}"
        )
        print(f"Quantized notes: {len(quantized_notes)}")
        print(f"Vocal onsets: {len(onsets)}")
        print(f"Tempo: {bpm:.3f} BPM")
        print(f"Quantized notes: {quantized_file}")
        print(f"MIDI: {midi_output}")
        print(f"Metadata: {metadata_output}")
        print(f"Log file: {log_file}")

        print("\nFirst 12 quantized notes:")

        for note in quantized_notes[:12]:
            print(
                f"{note['note_id']} | "
                f"MIDI {note['pitch_midi']:>3} | "
                f"{note['start_time_s']:>6.3f}s-"
                f"{note['end_time_s']:>6.3f}s | "
                f"Beat {note['start_beat']:>6.2f}-"
                f"{note['end_beat']:>6.2f} | "
                f"{note['duration_name']}"
            )

    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        set_stage_failed(metadata, stage_name, message)
        save_project(metadata_file, metadata)
        print("\nNote transcription failed.")
        print(message)
        raise


if __name__ == "__main__":
    main()
