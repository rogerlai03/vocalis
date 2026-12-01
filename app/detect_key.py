import json
from pathlib import Path

import librosa
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "separated"
    / "htdemucs"
    / "sample"
    / "no_vocals.wav"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_key.json"
)

PITCH_NAMES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]

# Krumhansl–Kessler tonal profiles
MAJOR_PROFILE = np.array([
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
    2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
])

MINOR_PROFILE = np.array([
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
    2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
])


def correlation(
    chroma_profile: np.ndarray,
    key_profile: np.ndarray,
) -> float:
    return float(
        np.corrcoef(chroma_profile, key_profile)[0, 1]
    )


def main() -> None:
    audio, sample_rate = librosa.load(
        AUDIO_FILE,
        sr=22050,
        mono=True,
    )

    # Reduce drums and other percussive sounds.
    harmonic_audio = librosa.effects.harmonic(audio)

    chroma = librosa.feature.chroma_cqt(
        y=harmonic_audio,
        sr=sample_rate,
    )

    average_chroma = np.mean(chroma, axis=1)

    candidates = []

    for tonic_index, tonic_name in enumerate(PITCH_NAMES):
        major_score = correlation(
            average_chroma,
            np.roll(MAJOR_PROFILE, tonic_index),
        )

        minor_score = correlation(
            average_chroma,
            np.roll(MINOR_PROFILE, tonic_index),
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
        key=lambda candidate: candidate["score"],
        reverse=True,
    )

    best = candidates[0]

    result = {
        "audio_file": AUDIO_FILE.name,
        "detected_key": f"{best['tonic']} {best['mode']}",
        "tonic": best["tonic"],
        "mode": best["mode"],
        "correlation_score": round(best["score"], 4),
        "top_candidates": [
            {
                **candidate,
                "score": round(candidate["score"], 4),
            }
            for candidate in candidates[:5]
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print(f"Detected key: {result['detected_key']}")
    print(f"Correlation score: {result['correlation_score']}")
    print("\nTop candidates:")

    for candidate in result["top_candidates"]:
        print(
            f"{candidate['tonic']} "
            f"{candidate['mode']}: "
            f"{candidate['score']:.4f}"
        )

    print(f"\nCreated: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()