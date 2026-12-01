from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pretty_midi

from app.transcribe_project_notes import quantize_notes, write_processed_midi


class NoteTranscriptionTests(unittest.TestCase):
    def test_quantization_preserves_repeated_same_pitch_events(self) -> None:
        notes = [
            {"start": 0.50, "end": 0.75, "pitch": 60, "velocity": 80},
            {"start": 0.75, "end": 1.00, "pitch": 60, "velocity": 82},
        ]
        beats = np.array([0.0, 0.5, 1.0, 1.5], dtype=float)

        quantized = quantize_notes(notes, beats)

        self.assertEqual(len(quantized), 2)
        self.assertEqual(quantized[0]["pitch_midi"], 60)
        self.assertEqual(quantized[1]["pitch_midi"], 60)

    def test_processed_midi_contains_final_quantized_events(self) -> None:
        notes = [
            {
                "start_beat": 0.0,
                "end_beat": 0.5,
                "pitch_midi": 60,
                "velocity": 80,
            },
            {
                "start_beat": 0.5,
                "end_beat": 1.0,
                "pitch_midi": 62,
                "velocity": 82,
            },
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            midi_path = Path(temporary_directory) / "processed.mid"
            write_processed_midi(
                notes=notes,
                bpm=120.0,
                beat_origin_s=0.25,
                path=midi_path,
            )

            midi = pretty_midi.PrettyMIDI(str(midi_path))

        self.assertEqual(len(midi.instruments), 1)
        self.assertEqual(len(midi.instruments[0].notes), 2)
        self.assertEqual(
            [note.pitch for note in midi.instruments[0].notes],
            [60, 62],
        )


if __name__ == "__main__":
    unittest.main()
