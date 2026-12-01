from __future__ import annotations

import unittest
import tempfile
import wave
from pathlib import Path

import numpy as np

from app.align_project_lyrics import (
    build_structured_alignment,
    extract_alignment_words,
    load_alignment_audio,
)
from app.transcribe_project_lyrics import (
    calculate_word_error_rate,
    select_primary_candidate,
    token_agreement,
)


class LyricsAlignmentTests(unittest.TestCase):
    def test_unmatched_word_is_not_given_the_next_words_timing(self) -> None:
        lines = ["hello missing world"]
        aligned_words = [
            {"word": "hello", "start": 0.1, "end": 0.3, "score": 0.9},
            {"word": "world", "start": 0.5, "end": 0.8, "score": 0.9},
        ]

        structured, aligned_count, unaligned_count = (
            build_structured_alignment(lines, aligned_words)
        )
        words = structured[0]["words"]

        self.assertEqual(aligned_count, 2)
        self.assertEqual(unaligned_count, 1)
        self.assertEqual(words[1]["match_status"], "unaligned")
        self.assertIsNone(words[1]["start_s"])
        self.assertEqual(words[2]["matched_text"], "world")
        self.assertEqual(words[2]["start_s"], 0.5)

    def test_low_score_is_flagged_for_review(self) -> None:
        structured, _, _ = build_structured_alignment(
            ["hello"],
            [{"word": "hello", "start": 0.1, "end": 0.3, "score": 0.2}],
        )

        word = structured[0]["words"][0]
        self.assertEqual(word["match_status"], "low_confidence")
        self.assertTrue(word["review_required"])

    def test_curly_apostrophe_is_preserved_as_one_word(self) -> None:
        self.assertEqual(extract_alignment_words("I’m here"), ["I’m", "here"])

    def test_numeric_display_unit_preserves_written_spoken_timing(self) -> None:
        structured, aligned_count, unaligned_count = (
            build_structured_alignment(
                ["2002"],
                [
                    {
                        "word": "two",
                        "start": 1.0,
                        "end": 1.2,
                        "score": 0.91,
                    },
                    {
                        "word": "thousand",
                        "start": 1.2,
                        "end": 1.6,
                        "score": 0.88,
                    },
                    {
                        "word": "two",
                        "start": 1.6,
                        "end": 1.9,
                        "score": 0.90,
                    },
                ],
            )
        )

        word = structured[0]["words"][0]
        self.assertEqual(aligned_count, 1)
        self.assertEqual(unaligned_count, 0)
        self.assertEqual(word["text"], "2002")
        self.assertEqual(word["matched_text"], "two thousand two")
        self.assertEqual(word["start_s"], 1.0)
        self.assertEqual(word["end_s"], 1.9)

    def test_pcm_wave_is_loaded_and_resampled_without_ffmpeg(self) -> None:
        sample_rate = 44100
        stereo_audio = np.zeros((sample_rate, 2), dtype=np.int16)

        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "canonical.wav"

            with wave.open(str(audio_path), "wb") as wav_file:
                wav_file.setnchannels(2)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(stereo_audio.tobytes())

            loaded = load_alignment_audio(audio_path)

        self.assertEqual(loaded.dtype, np.float32)
        self.assertEqual(len(loaded), 16000)

    def test_source_agreement_uses_monotonic_word_overlap(self) -> None:
        agreement = token_agreement(
            "I know I'm not alone",
            "I know I am not alone",
        )

        self.assertGreater(agreement, 0.70)
        self.assertLess(agreement, 1.0)

    def test_source_agreement_accepts_numeric_pronunciation_variants(self) -> None:
        self.assertEqual(token_agreement("2002", "two thousand two"), 1.0)
        self.assertEqual(token_agreement("2002", "twenty oh two"), 1.0)
        self.assertEqual(token_agreement("22", "twenty-two"), 1.0)

    def test_primary_candidate_uses_confidence_diagnostics(self) -> None:
        weak = {
            "transcript": "weak candidate",
            "segments": [
                {
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "average_log_probability": -1.2,
                    "no_speech_probability": 0.5,
                    "compression_ratio": 1.0,
                }
            ],
        }
        strong = {
            "transcript": "strong candidate",
            "segments": [
                {
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "average_log_probability": -0.2,
                    "no_speech_probability": 0.1,
                    "compression_ratio": 1.0,
                }
            ],
        }

        self.assertIs(select_primary_candidate([weak, strong]), strong)

    def test_word_error_rate_is_reported_without_correcting_the_draft(self) -> None:
        metrics = calculate_word_error_rate(
            "Anywhere whenever",
            "Anywhere wherever",
        )

        self.assertEqual(metrics["edit_distance"], 1)
        self.assertEqual(metrics["reference_word_count"], 2)
        self.assertEqual(metrics["word_error_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
