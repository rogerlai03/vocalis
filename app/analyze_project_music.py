from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import librosa
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROJECTS_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "projects"
)

ANALYSIS_SAMPLE_RATE = 22050

PITCH_NAMES = [
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
]

# Krumhansl-Kessler tonal profiles.
MAJOR_PROFILE = np.array(
    [
        6.35,
        2.23,
        3.48,
        2.33,
        4.38,
        4.09,
        2.52,
        5.19,
        2.39,
        3.66,
        2.29,
        2.88,
    ],
    dtype=np.float32,
)

MINOR_PROFILE = np.array(
    [
        6.33,
        2.68,
        3.52,
        5.38,
        2.60,
        3.53,
        2.54,
        4.75,
        3.98,
        2.69,
        3.34,
        3.17,
    ],
    dtype=np.float32,
)


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


def load_project(
    project_id: str,
) -> tuple[Path, Path, dict[str, Any]]:
    project_directory = (
        PROJECTS_DIRECTORY
        / project_id
    )

    metadata_file = (
        project_directory
        / "project.json"
    )

    if not project_directory.exists():
        raise FileNotFoundError(
            "Project directory not found: "
            f"{project_directory}"
        )

    if not metadata_file.exists():
        raise FileNotFoundError(
            "Project metadata not found: "
            f"{metadata_file}"
        )

    metadata = json.loads(
        metadata_file.read_text(
            encoding="utf-8"
        )
    )

    return (
        project_directory,
        metadata_file,
        metadata,
    )


def save_project(
    metadata_file: Path,
    metadata: dict[str, Any],
) -> None:
    metadata["updated_at_utc"] = (
        utc_now()
    )

    metadata_file.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def resolve_project_path(
    stored_path: str,
) -> Path:
    path = Path(
        stored_path
    )

    if path.is_absolute():
        return path

    return (
        PROJECT_ROOT
        / path
    ).resolve()


def relative_to_project_root(
    path: Path,
) -> str:
    resolved_path = path.resolve()

    try:
        return resolved_path.relative_to(
            PROJECT_ROOT
        ).as_posix()

    except ValueError:
        return str(
            resolved_path
        )


def set_stage_running(
    metadata: dict[str, Any],
    stage_name: str,
) -> None:
    stage = metadata[
        "stages"
    ][stage_name]

    stage["status"] = "running"
    stage["started_at_utc"] = (
        utc_now()
    )
    stage["completed_at_utc"] = None
    stage["error"] = None


def set_stage_completed(
    metadata: dict[str, Any],
    stage_name: str,
) -> None:
    stage = metadata[
        "stages"
    ][stage_name]

    stage["status"] = "completed"
    stage["completed_at_utc"] = (
        utc_now()
    )
    stage["error"] = None


def set_stage_failed(
    metadata: dict[str, Any],
    stage_name: str,
    error_message: str,
) -> None:
    stage = metadata[
        "stages"
    ][stage_name]

    stage["status"] = "failed"
    stage["completed_at_utc"] = (
        utc_now()
    )
    stage["error"] = error_message


def correlation(
    chroma_profile: np.ndarray,
    key_profile: np.ndarray,
) -> float:
    if (
        np.std(chroma_profile) == 0
        or np.std(key_profile) == 0
    ):
        return 0.0

    value = float(
        np.corrcoef(
            chroma_profile,
            key_profile,
        )[0, 1]
    )

    if not np.isfinite(value):
        return 0.0

    return value


def detect_tempo_and_beats(
    audio: np.ndarray,
    sample_rate: int,
    audio_file: Path,
    tempo_preference: str = "auto",
) -> dict[str, Any]:
    onset_envelope = (
        librosa.onset.onset_strength(
            y=audio,
            sr=sample_rate,
        )
    )

    hypotheses: list[dict[str, Any]] = []
    for name, start_bpm in (("slow_pulse", 90.0), ("fast_pulse", 140.0)):
        tempo, frames = librosa.beat.beat_track(
            onset_envelope=onset_envelope,
            sr=sample_rate,
            start_bpm=start_bpm,
            trim=False,
        )
        hypotheses.append(
            {
                "name": name,
                "start_bpm": start_bpm,
                "bpm": float(np.atleast_1d(tempo)[0]),
                "beat_frames": frames,
            }
        )

    slow = hypotheses[0]
    fast = hypotheses[1]
    approximately_double = (
        slow["bpm"] > 0
        and 1.8 <= fast["bpm"] / slow["bpm"] <= 2.2
    )

    if tempo_preference == "slow":
        selected = slow
        selection_reason = "manual_slow_pulse"
    elif tempo_preference == "fast":
        selected = fast
        selection_reason = "manual_fast_pulse"
    elif (
        approximately_double
        and 55.0 <= slow["bpm"] <= 100.0
        and fast["bpm"] >= 125.0
    ):
        # Librosa frequently locks onto eighth-note subdivisions in ballads.
        # Prefer the slower quarter-note pulse, but preserve both hypotheses so
        # the UI can offer a one-click half/double-tempo correction.
        selected = slow
        selection_reason = "auto_resolved_half_double_ambiguity_to_slow_pulse"
    else:
        selected = fast
        selection_reason = "auto_selected_primary_pulse"

    bpm = float(selected["bpm"])
    beat_frames = selected["beat_frames"]

    beat_times = (
        librosa.frames_to_time(
            beat_frames,
            sr=sample_rate,
        )
    )

    return {
        "schema_version": 2,
        "created_at_utc": (
            utc_now()
        ),
        "audio_file": (
            relative_to_project_root(
                audio_file
            )
        ),
        "analysis_sample_rate": (
            sample_rate
        ),
        "estimated_bpm": round(
            bpm,
            3,
        ),
        "display_bpm": int(
            round(
                bpm
            )
        ),
        "tempo_selection_reason": selection_reason,
        "half_double_ambiguity": approximately_double,
        "tempo_hypotheses": [
            {
                "name": hypothesis["name"],
                "start_bpm": hypothesis["start_bpm"],
                "estimated_bpm": round(float(hypothesis["bpm"]), 3),
                "beat_count": int(len(hypothesis["beat_frames"])),
            }
            for hypothesis in hypotheses
        ],
        "beat_count": int(
            len(
                beat_times
            )
        ),
        "beats": [
            {
                "beat_number": index,
                "time_s": round(
                    float(
                        beat_time
                    ),
                    4,
                ),
            }
            for index, beat_time in enumerate(
                beat_times,
                start=1,
            )
        ],
    }


def detect_key(
    audio: np.ndarray,
    sample_rate: int,
    audio_file: Path,
) -> dict[str, Any]:
    harmonic_audio = (
        librosa.effects.harmonic(
            audio
        )
    )

    chroma = (
        librosa.feature.chroma_cqt(
            y=harmonic_audio,
            sr=sample_rate,
        )
    )

    average_chroma = np.mean(
        chroma,
        axis=1,
    )

    candidates: list[
        dict[str, Any]
    ] = []

    for tonic_index, tonic_name in enumerate(
        PITCH_NAMES
    ):
        major_score = correlation(
            average_chroma,
            np.roll(
                MAJOR_PROFILE,
                tonic_index,
            ),
        )

        minor_score = correlation(
            average_chroma,
            np.roll(
                MINOR_PROFILE,
                tonic_index,
            ),
        )

        candidates.append(
            {
                "tonic": tonic_name,
                "mode": "major",
                "score": major_score,
            }
        )

        candidates.append(
            {
                "tonic": tonic_name,
                "mode": "minor",
                "score": minor_score,
            }
        )

    candidates.sort(
        key=lambda candidate: (
            candidate["score"]
        ),
        reverse=True,
    )

    best = candidates[0]

    return {
        "schema_version": 1,
        "created_at_utc": (
            utc_now()
        ),
        "audio_file": (
            relative_to_project_root(
                audio_file
            )
        ),
        "analysis_sample_rate": (
            sample_rate
        ),
        "detected_key": (
            f"{best['tonic']} "
            f"{best['mode']}"
        ),
        "tonic": best[
            "tonic"
        ],
        "mode": best[
            "mode"
        ],
        "correlation_score": round(
            float(
                best["score"]
            ),
            4,
        ),
        "top_candidates": [
            {
                "tonic": (
                    candidate[
                        "tonic"
                    ]
                ),
                "mode": (
                    candidate[
                        "mode"
                    ]
                ),
                "score": round(
                    float(
                        candidate[
                            "score"
                        ]
                    ),
                    4,
                ),
            }
            for candidate in candidates[
                :5
            ]
        ],
        "average_chroma": [
            round(
                float(
                    value
                ),
                6,
            )
            for value in average_chroma
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Detect tempo, beats, and key "
            "for a project accompaniment."
        )
    )

    parser.add_argument(
        "project_id",
        type=str,
        help=(
            "ID of the project under "
            "data/projects."
        ),
    )

    parser.add_argument(
        "--tempo-preference",
        choices=("auto", "slow", "fast"),
        default="auto",
        help=(
            "Resolve half/double-tempo ambiguity automatically, or force the "
            "slower/faster pulse for a user correction."
        ),
    )

    arguments = parser.parse_args()

    (
        project_directory,
        metadata_file,
        metadata,
    ) = load_project(
        arguments.project_id
    )

    stage_name = (
        "music_analysis"
    )

    set_stage_running(
        metadata,
        stage_name,
    )

    save_project(
        metadata_file,
        metadata,
    )

    try:
        accompaniment_path = (
            metadata.get(
                "outputs",
                {},
            ).get(
                "accompaniment"
            )
        )

        if not accompaniment_path:
            raise RuntimeError(
                "No accompaniment path is "
                "stored in project.json. "
                "Run vocal separation first."
            )

        accompaniment_file = (
            resolve_project_path(
                accompaniment_path
            )
        )

        if not accompaniment_file.exists():
            raise FileNotFoundError(
                "Accompaniment file not found: "
                f"{accompaniment_file}"
            )

        analysis_directory = (
            project_directory
            / "working"
            / "analysis"
        )

        analysis_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        tempo_output_file = (
            analysis_directory
            / "tempo_analysis.json"
        )

        key_output_file = (
            analysis_directory
            / "key_analysis.json"
        )

        combined_output_file = (
            analysis_directory
            / "music_analysis.json"
        )

        print(
            f"Project: "
            f"{metadata['title']}"
        )

        print(
            "Analysis audio: "
            f"{accompaniment_file}"
        )

        print(
            "Loading accompaniment..."
        )

        audio, sample_rate = (
            librosa.load(
                accompaniment_file,
                sr=(
                    ANALYSIS_SAMPLE_RATE
                ),
                mono=True,
            )
        )

        if len(audio) == 0:
            raise RuntimeError(
                "The accompaniment file "
                "contains no audio samples."
            )

        print(
            "Detecting tempo and beats..."
        )

        tempo_result = (
            detect_tempo_and_beats(
                audio=audio,
                sample_rate=(
                    sample_rate
                ),
                audio_file=(
                    accompaniment_file
                ),
                tempo_preference=(
                    arguments.tempo_preference
                ),
            )
        )

        print(
            "Detecting musical key..."
        )

        key_result = detect_key(
            audio=audio,
            sample_rate=sample_rate,
            audio_file=(
                accompaniment_file
            ),
        )

        tempo_output_file.write_text(
            json.dumps(
                tempo_result,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        key_output_file.write_text(
            json.dumps(
                key_result,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        combined_result = {
            "schema_version": 1,
            "project_id": (
                metadata[
                    "project_id"
                ]
            ),
            "created_at_utc": (
                utc_now()
            ),
            "analysis_audio": (
                relative_to_project_root(
                    accompaniment_file
                )
            ),
            "tempo": tempo_result,
            "key": key_result,
        }

        combined_output_file.write_text(
            json.dumps(
                combined_result,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        metadata["outputs"][
            "tempo_analysis"
        ] = relative_to_project_root(
            tempo_output_file
        )

        metadata["outputs"][
            "key_analysis"
        ] = relative_to_project_root(
            key_output_file
        )

        metadata["outputs"][
            "music_analysis"
        ] = relative_to_project_root(
            combined_output_file
        )

        set_stage_completed(
            metadata,
            stage_name,
        )

        save_project(
            metadata_file,
            metadata,
        )

        print(
            "\nMusic analysis completed."
        )

        print(
            "Estimated tempo: "
            f"{tempo_result['estimated_bpm']:.3f} BPM"
        )

        print(
            "Displayed tempo: "
            f"{tempo_result['display_bpm']} BPM"
        )

        print(
            "Detected beats: "
            f"{tempo_result['beat_count']}"
        )

        print(
            "Detected key: "
            f"{key_result['detected_key']}"
        )

        print(
            "Key correlation: "
            f"{key_result['correlation_score']:.4f}"
        )

        print(
            f"Tempo output: "
            f"{tempo_output_file}"
        )

        print(
            f"Key output: "
            f"{key_output_file}"
        )

        print(
            f"Combined output: "
            f"{combined_output_file}"
        )

        print(
            "\nFirst 12 beats:"
        )

        for beat in tempo_result[
            "beats"
        ][:12]:
            beat_number = beat[
                "beat_number"
            ]

            beat_time = beat[
                "time_s"
            ]

            print(
                f"Beat "
                f"{beat_number:02d}: "
                f"{beat_time:.3f}s"
            )

        print(
            "\nTop key candidates:"
        )

        for candidate in key_result[
            "top_candidates"
        ]:
            print(
                f"{candidate['tonic']} "
                f"{candidate['mode']}: "
                f"{candidate['score']:.4f}"
            )

    except Exception as error:
        error_message = (
            f"{type(error).__name__}: "
            f"{error}"
        )

        set_stage_failed(
            metadata,
            stage_name,
            error_message,
        )

        save_project(
            metadata_file,
            metadata,
        )

        print(
            "\nMusic analysis failed."
        )

        print(
            error_message
        )

        raise


if __name__ == "__main__":
    main()
