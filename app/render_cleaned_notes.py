import csv
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "refined_notes.csv"
)

OUTPUT_MIDI = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "refined_notes.mid"
)

OUTPUT_WAV = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "refined_notes.wav"
)


def main() -> None:
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    with INPUT_CSV.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            note = pretty_midi.Note(
                velocity=int(float(row["velocity"])),
                pitch=int(float(row["pitch_midi"])),
                start=float(row["start_time_s"]),
                end=float(row["end_time_s"]),
            )

            instrument.notes.append(note)

    midi.instruments.append(instrument)
    midi.write(str(OUTPUT_MIDI))

    audio = midi.synthesize(fs=44100)
    audio = np.asarray(audio, dtype=np.float32)

    sf.write(
        OUTPUT_WAV,
        audio,
        44100,
        subtype="PCM_16",
    )

    print(f"Created: {OUTPUT_MIDI}")
    print(f"Created: {OUTPUT_WAV}")


if __name__ == "__main__":
    main()
