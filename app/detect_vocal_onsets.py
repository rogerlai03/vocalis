import csv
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
    / "vocals.wav"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "vocal_onsets.csv"
)


def main() -> None:
    audio, sample_rate = librosa.load(
        AUDIO_FILE,
        sr=22050,
        mono=True,
    )

    onset_envelope = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate,
    )

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_envelope,
        sr=sample_rate,
        units="frames",
        backtrack=True,
        delta=0.12,
        wait=3,
    )

    onset_times = librosa.frames_to_time(
        onset_frames,
        sr=sample_rate,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["onset_id", "time_s", "strength"])

        for index, frame in enumerate(onset_frames, start=1):
            writer.writerow(
                [
                    f"onset_{index:03d}",
                    round(float(onset_times[index - 1]), 4),
                    round(float(onset_envelope[frame]), 4),
                ]
            )

    print(f"Detected vocal onsets: {len(onset_times)}")
    print(f"Created: {OUTPUT_FILE}")

    print("\nFirst 20 onset times:")

    for onset_time in onset_times[:20]:
        print(f"{onset_time:.3f}s")


if __name__ == "__main__":
    main()