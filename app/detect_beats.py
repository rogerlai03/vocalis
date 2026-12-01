import json
from pathlib import Path

import librosa
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The accompaniment usually provides clearer rhythmic information.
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
    / "sample_beats.json"
)


def main() -> None:
    if not AUDIO_FILE.exists():
        raise FileNotFoundError(f"Audio file not found: {AUDIO_FILE}")

    audio, sample_rate = librosa.load(
        AUDIO_FILE,
        sr=22050,
        mono=True,
    )

    onset_envelope = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate,
    )

    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_envelope,
        sr=sample_rate,
        trim=False,
    )

    bpm = float(np.atleast_1d(tempo)[0])

    beat_times = librosa.frames_to_time(
        beat_frames,
        sr=sample_rate,
    )

    result = {
        "audio_file": AUDIO_FILE.name,
        "estimated_bpm": round(bpm, 3),
        "beat_count": len(beat_times),
        "beats": [
            {
                "beat_number": index,
                "time_s": round(float(beat_time), 4),
            }
            for index, beat_time in enumerate(
                beat_times,
                start=1,
            )
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print(f"Estimated tempo: {bpm:.2f} BPM")
    print(f"Detected beats: {len(beat_times)}")
    print(f"Created: {OUTPUT_FILE}")

    print("\nFirst 12 beats:")

    for index, beat_time in enumerate(
        beat_times[:12],
        start=1,
    ):
        print(f"Beat {index:02d}: {beat_time:.3f}s")


if __name__ == "__main__":
    main()