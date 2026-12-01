from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort
import pretty_midi
from music21 import key, metadata as m21_metadata, meter, note, stream, tempo

from app.ingest_project_audio import (
    load_project,
    relative_to_project_root,
    resolve_project_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GAME_ENVIRONMENT = PROJECT_ROOT / ".venv-game"
GAME_SOURCE = GAME_ENVIRONMENT / "src" / "GAME"
MODEL_DIRECTORY = (
    GAME_ENVIRONMENT
    / "models"
    / "GAME-1.0.3-large"
    / "GAME-1.0.3-large-onnx"
)
CHECKPOINT_ARCHIVE = (
    GAME_ENVIRONMENT
    / "models"
    / "GAME-1.0.3-large-onnx.zip"
)
GAME_VERSION = "1.0.3"
GAME_COMMIT = "475a8ee781fe8cca980b3b12fbe6c80c768a813a"
CHECKPOINT_SHA256 = (
    "8a5480539fe7d995800dc0efe149b83a1cd4f4e4a36aa2a1f7665f1765dcac08"
)
DLL_DIRECTORY_HANDLES: list[Any] = []


@dataclass
class GameNote:
    start_time_s: float
    end_time_s: float
    pitch_midi_float: float
    pitch_midi: int
    duration_s: float
    chunk_index: int


class GpuMemoryMonitor:
    """Sample global GPU memory; useful on Windows where per-process data may be N/A."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples_mib: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _read_used_mib() -> float | None:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            if result.returncode != 0:
                return None
            first_line = result.stdout.strip().splitlines()[0]
            return float(first_line.strip())
        except (FileNotFoundError, IndexError, ValueError, subprocess.TimeoutExpired):
            return None

    def start(self) -> None:
        initial = self._read_used_mib()
        if initial is not None:
            self.samples_mib.append(initial)

        def sample() -> None:
            while not self._stop.wait(self.interval_s):
                value = self._read_used_mib()
                if value is not None:
                    self.samples_mib.append(value)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if not self.samples_mib:
            return {"baseline_mib": None, "peak_mib": None, "peak_delta_mib": None}
        baseline = self.samples_mib[0]
        peak = max(self.samples_mib)
        return {
            "baseline_mib": baseline,
            "peak_mib": peak,
            "peak_delta_mib": max(0.0, peak - baseline),
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_slicer_class() -> Any:
    """Use GAME's own silence slicer so our chunks match official inference."""
    if not GAME_SOURCE.exists():
        raise FileNotFoundError(f"GAME source checkout not found: {GAME_SOURCE}")
    source_text = str(GAME_SOURCE)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    from inference.slicer2 import Slicer  # type: ignore[import-not-found]

    return Slicer


def create_session(model_path: Path, provider: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if provider == "cuda":
        providers: list[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "gpu_mem_limit": 7 * 1024 * 1024 * 1024,
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    if provider == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA provider could not load for {model_path.name}")
    return session


def prepare_cuda_dlls() -> None:
    """Expose NVIDIA pip-package DLL folders to dependent cuDNN sublibraries."""
    nvidia_root = GAME_ENVIRONMENT / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.exists():
        raise FileNotFoundError(f"Bundled NVIDIA runtime not found: {nvidia_root}")
    binary_directories = sorted(nvidia_root.glob("*/bin"))
    # cuDNN 9 loads engine sublibraries by filename at runtime. Those indirect
    # loads consult PATH on Windows even when the main DLL was preloaded.
    os.environ["PATH"] = os.pathsep.join(map(str, binary_directories)) + os.pathsep + os.environ["PATH"]
    for binary_directory in binary_directories:
        DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(binary_directory)))
    ort.preload_dlls(directory="")


def infer_chunk(
    waveform: np.ndarray,
    duration_s: float,
    language_id: int,
    sessions: dict[str, ort.InferenceSession],
    boundary_threshold: float,
    boundary_radius: int,
    presence_threshold: float,
    d3pm_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    waveform_batch = np.ascontiguousarray(waveform[np.newaxis, :], dtype=np.float32)
    duration = np.asarray([duration_s], dtype=np.float32)
    x_seg, x_est, mask_t = sessions["encoder"].run(
        None, {"waveform": waveform_batch, "duration": duration}
    )
    known_durations = np.asarray([[duration_s]], dtype=np.float32)
    known_boundaries = sessions["dur2bd"].run(
        None, {"durations": known_durations, "maskT": mask_t}
    )[0]
    boundaries = known_boundaries
    for value in np.linspace(0.0, 1.0, num=d3pm_steps, endpoint=False, dtype=np.float32):
        boundaries = sessions["segmenter"].run(
            None,
            {
                "x_seg": x_seg,
                "language": np.asarray([language_id], dtype=np.int64),
                "known_boundaries": known_boundaries,
                "prev_boundaries": boundaries,
                "t": np.asarray([value], dtype=np.float32),
                "maskT": mask_t,
                "threshold": np.asarray(boundary_threshold, dtype=np.float32),
                "radius": np.asarray(boundary_radius, dtype=np.int64),
            },
        )[0]
    durations, mask_n = sessions["bd2dur"].run(
        None, {"boundaries": boundaries, "maskT": mask_t}
    )
    presence, scores = sessions["estimator"].run(
        None,
        {
            "x_est": x_est,
            "boundaries": boundaries,
            "maskT": mask_t,
            "maskN": mask_n,
            "threshold": np.asarray(presence_threshold, dtype=np.float32),
        },
    )
    return durations[0], presence[0], scores[0]


def transcribe(
    audio_path: Path,
    language_id: int,
    provider: str,
    boundary_threshold: float,
    boundary_radius: int,
    presence_threshold: float,
    d3pm_steps: int,
) -> tuple[list[GameNote], dict[str, Any]]:
    config = json.loads((MODEL_DIRECTORY / "config.json").read_text(encoding="utf-8"))
    sample_rate = int(config["samplerate"])
    waveform, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    waveform = np.asarray(waveform, dtype=np.float32)
    Slicer = load_slicer_class()
    slicer = Slicer(
        sr=sample_rate,
        threshold=-40.0,
        min_length=1000,
        min_interval=200,
        max_sil_kept=100,
    )
    chunks = slicer.slice(waveform)

    if provider == "cuda":
        prepare_cuda_dlls()
    # dur2bd/bd2dur are tiny indexing helpers. Keeping them on CPU also avoids
    # a CUDA ReduceSum edge case when the only known region is the whole clip.
    sessions = {
        "encoder": create_session(MODEL_DIRECTORY / "encoder.onnx", provider),
        "dur2bd": create_session(MODEL_DIRECTORY / "dur2bd.onnx", "cpu"),
        "segmenter": create_session(MODEL_DIRECTORY / "segmenter.onnx", provider),
        "bd2dur": create_session(MODEL_DIRECTORY / "bd2dur.onnx", "cpu"),
        "estimator": create_session(MODEL_DIRECTORY / "estimator.onnx", provider),
    }

    notes: list[GameNote] = []
    chunk_durations: list[float] = []
    for chunk_index, chunk in enumerate(chunks, start=1):
        chunk_waveform = np.asarray(chunk["waveform"], dtype=np.float32)
        chunk_duration = len(chunk_waveform) / sample_rate
        chunk_durations.append(chunk_duration)
        if chunk_duration < 0.05:
            continue
        print(
            f"  GAME chunk {chunk_index}/{len(chunks)} | "
            f"{float(chunk['offset']):.2f}s | {chunk_duration:.2f}s",
            flush=True,
        )
        durations, presence, scores = infer_chunk(
            waveform=chunk_waveform,
            duration_s=chunk_duration,
            language_id=language_id,
            sessions=sessions,
            boundary_threshold=boundary_threshold,
            boundary_radius=boundary_radius,
            presence_threshold=presence_threshold,
            d3pm_steps=d3pm_steps,
        )
        local_onset = 0.0
        chunk_offset = float(chunk["offset"])
        for note_duration, voiced, pitch_score in zip(durations, presence, scores):
            note_duration = max(0.0, float(note_duration))
            local_offset = min(chunk_duration, local_onset + note_duration)
            if bool(voiced) and local_offset > local_onset:
                pitch_float = float(pitch_score)
                notes.append(
                    GameNote(
                        start_time_s=chunk_offset + local_onset,
                        end_time_s=chunk_offset + local_offset,
                        pitch_midi_float=pitch_float,
                        pitch_midi=int(round(pitch_float)),
                        duration_s=local_offset - local_onset,
                        chunk_index=chunk_index,
                    )
                )
            local_onset = local_offset

    notes.sort(key=lambda item: (item.start_time_s, item.end_time_s, item.pitch_midi))
    # Match GAME's official callback: eliminate only overlap caused by joined slices.
    last_end = 0.0
    non_overlapping: list[GameNote] = []
    for item in notes:
        item.start_time_s = max(item.start_time_s, last_end)
        item.duration_s = max(0.0, item.end_time_s - item.start_time_s)
        if item.duration_s <= 0:
            continue
        last_end = item.end_time_s
        non_overlapping.append(item)

    diagnostics = {
        "audio_duration_s": len(waveform) / sample_rate,
        "sample_rate": sample_rate,
        "chunk_count": len(chunks),
        "chunk_durations_s": chunk_durations,
    }
    return non_overlapping, diagnostics


def write_csv(notes: list[GameNote], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(notes[0]).keys()) if notes else [
            "start_time_s", "end_time_s", "pitch_midi_float", "pitch_midi", "duration_s", "chunk_index"
        ])
        writer.writeheader()
        for item in notes:
            row = asdict(item)
            for field in ("start_time_s", "end_time_s", "pitch_midi_float", "duration_s"):
                row[field] = round(float(row[field]), 6)
            writer.writerow(row)


def write_midi(notes: list[GameNote], path: Path, bpm: float) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=0, name="GAME vocal transcription")
    for item in notes:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=90,
                pitch=max(0, min(127, item.pitch_midi)),
                start=item.start_time_s,
                end=item.end_time_s,
            )
        )
    midi.instruments.append(instrument)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def write_musicxml(
    notes: list[GameNote],
    path: Path,
    diagnostic_path: Path,
    bpm: float,
    title: str,
    tonic: str | None,
    mode: str | None,
    grid_quarters: float = 0.25,
) -> None:
    part = stream.Part(id="LeadVocal")
    part.partName = "Lead Vocal (GAME experimental)"
    part.insert(0, tempo.MetronomeMark(number=bpm))
    part.insert(0, meter.TimeSignature("4/4"))
    if tonic and mode:
        try:
            part.insert(0, key.Key(tonic, mode))
        except Exception:
            pass

    seconds_per_quarter = 60.0 / bpm
    xml_rows: list[dict[str, Any]] = []
    for index, item in enumerate(notes, start=1):
        raw_start_q = item.start_time_s / seconds_per_quarter
        raw_end_q = item.end_time_s / seconds_per_quarter
        start_q = round(raw_start_q / grid_quarters) * grid_quarters
        end_q = round(raw_end_q / grid_quarters) * grid_quarters
        end_q = max(end_q, start_q + grid_quarters)
        musical_note = note.Note(item.pitch_midi, quarterLength=end_q - start_q)
        musical_note.id = f"game_note_{index:04d}"
        part.insert(start_q, musical_note)
        xml_rows.append(
            {
                "note_id": musical_note.id,
                "pitch_midi": item.pitch_midi,
                "raw_start_time_s": round(item.start_time_s, 6),
                "raw_end_time_s": round(item.end_time_s, 6),
                "raw_duration_s": round(item.duration_s, 6),
                "notated_start_quarters": start_q,
                "notated_duration_quarters": end_q - start_q,
            }
        )

    measured = part.makeMeasures(inPlace=False)
    measured.makeTies(inPlace=True)
    measured.makeRests(fillGaps=True, inPlace=True)
    score = stream.Score(id="GAMEComparisonScore")
    score.metadata = m21_metadata.Metadata(title=f"{title} - GAME comparison")
    score.insert(0, measured)
    path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(path))

    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostic_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = list(xml_rows[0].keys()) if xml_rows else ["note_id"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(xml_rows)


def read_music_context(project_metadata: dict[str, Any]) -> tuple[float, str | None, str | None]:
    bpm = 120.0
    tonic = None
    mode = None
    tempo_path = project_metadata.get("outputs", {}).get("tempo_analysis")
    if tempo_path:
        data = json.loads(resolve_project_path(tempo_path).read_text(encoding="utf-8"))
        bpm = float(data.get("estimated_bpm", data.get("displayed_bpm", bpm)))
    key_path = project_metadata.get("outputs", {}).get("key_analysis")
    if key_path:
        data = json.loads(resolve_project_path(key_path).read_text(encoding="utf-8"))
        tonic = data.get("tonic")
        mode = data.get("mode")
    return bpm, tonic, mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experimental GAME singing-note transcription.")
    parser.add_argument("project_id")
    parser.add_argument("--language", default="en")
    parser.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--boundary-threshold", type=float, default=0.2)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument("--presence-threshold", type=float, default=0.2)
    parser.add_argument("--d3pm-steps", type=int, default=8)
    arguments = parser.parse_args()

    if not MODEL_DIRECTORY.exists():
        raise FileNotFoundError(f"GAME checkpoint directory not found: {MODEL_DIRECTORY}")
    actual_hash = sha256(CHECKPOINT_ARCHIVE)
    if actual_hash != CHECKPOINT_SHA256:
        raise RuntimeError(f"GAME checkpoint checksum mismatch: {actual_hash}")

    project_directory, _, project_metadata = load_project(arguments.project_id)
    vocals_value = project_metadata.get("outputs", {}).get("vocals")
    if not vocals_value:
        raise RuntimeError("Project has no separated vocal output. Run vocal separation first.")
    vocals_path = resolve_project_path(vocals_value)
    config = json.loads((MODEL_DIRECTORY / "config.json").read_text(encoding="utf-8"))
    language_id = int(config.get("languages", {}).get(arguments.language, 0))
    bpm, tonic, mode = read_music_context(project_metadata)

    analysis_directory = project_directory / "working" / "analysis" / "notes" / "game"
    score_directory = project_directory / "output" / "scores" / "game"
    notes_csv = analysis_directory / "game_notes.csv"
    xml_notes_csv = analysis_directory / "game_musicxml_notes.csv"
    metadata_path = analysis_directory / "game_metadata.json"
    midi_path = score_directory / "game_vocal.mid"
    musicxml_path = score_directory / "game_vocal.musicxml"

    print(f"Project: {project_metadata['title']}")
    print(f"GAME: v{GAME_VERSION} large ONNX")
    print(f"Provider requested: {arguments.provider}")
    print(f"Input: {vocals_path}")

    monitor = GpuMemoryMonitor()
    monitor.start()
    started = time.perf_counter()
    try:
        notes, diagnostics = transcribe(
            audio_path=vocals_path,
            language_id=language_id,
            provider=arguments.provider,
            boundary_threshold=arguments.boundary_threshold,
            boundary_radius=arguments.boundary_radius,
            presence_threshold=arguments.presence_threshold,
            d3pm_steps=arguments.d3pm_steps,
        )
    finally:
        gpu_memory = monitor.stop()
    runtime_s = time.perf_counter() - started

    write_csv(notes, notes_csv)
    write_midi(notes, midi_path, bpm)
    write_musicxml(
        notes=notes,
        path=musicxml_path,
        diagnostic_path=xml_notes_csv,
        bpm=bpm,
        title=project_metadata["title"],
        tonic=tonic,
        mode=mode,
    )

    durations = np.asarray([item.duration_s for item in notes], dtype=float)
    very_short_count = int(np.sum(durations < 0.13)) if len(durations) else 0
    short_count = int(np.sum(durations < 0.25)) if len(durations) else 0
    metadata_output = {
        "schema_version": 1,
        "experimental": True,
        "production_default_changed": False,
        "project_id": arguments.project_id,
        "backend": "game",
        "model": {
            "name": "GAME-1.0.3-large-onnx",
            "version": GAME_VERSION,
            "source_commit": GAME_COMMIT,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "license": "MIT",
            "onnxruntime_version": ort.__version__,
            "provider_requested": arguments.provider,
        },
        "settings": {
            "language": arguments.language,
            "language_id": language_id,
            "boundary_threshold": arguments.boundary_threshold,
            "boundary_radius_frames": arguments.boundary_radius,
            "presence_threshold": arguments.presence_threshold,
            "d3pm_steps": arguments.d3pm_steps,
            "official_slicer": {
                "threshold_db": -40.0,
                "minimum_length_ms": 1000,
                "minimum_silence_interval_ms": 200,
                "maximum_silence_kept_ms": 100,
            },
        },
        "performance": {"runtime_s": runtime_s, "gpu_memory": gpu_memory},
        "diagnostics": {
            **diagnostics,
            "note_count": len(notes),
            "very_short_note_count_under_130ms": very_short_count,
            "short_note_count_under_250ms": short_count,
            "median_note_duration_s": float(np.median(durations)) if len(durations) else None,
            "mean_note_duration_s": float(np.mean(durations)) if len(durations) else None,
        },
        "outputs": {
            "notes_csv": relative_to_project_root(notes_csv),
            "musicxml_notes_csv": relative_to_project_root(xml_notes_csv),
            "midi": relative_to_project_root(midi_path),
            "musicxml": relative_to_project_root(musicxml_path),
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata_output, indent=2), encoding="utf-8")

    print("\nGAME transcription completed.")
    print(f"Notes: {len(notes)}")
    print(f"Notes under 130 ms: {very_short_count}")
    print(f"Notes under 250 ms: {short_count}")
    print(f"Runtime: {runtime_s:.2f}s")
    print(f"GPU peak delta: {gpu_memory['peak_delta_mib']} MiB")
    print(f"CSV: {notes_csv}")
    print(f"MIDI: {midi_path}")
    print(f"MusicXML: {musicxml_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
