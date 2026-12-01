from __future__ import annotations

import unittest

import numpy as np

from app.lyric_hallucination_filter import (
    acoustic_evidence,
    build_acoustic_context,
    classify_segment,
    filter_primary_candidate,
    load_filter_config,
)


def segment(
    text: str,
    *,
    no_speech: float = 0.05,
    log_probability: float = -0.2,
    compression: float = 1.0,
    probability: float = 0.9,
    with_words: bool = True,
) -> dict:
    words = []
    if with_words:
        tokens = text.replace("!", "").split()
        step = 1.0 / max(1, len(tokens))
        words = [
            {
                "text": token,
                "start_s": index * step,
                "end_s": (index + 1) * step,
                "probability": probability,
            }
            for index, token in enumerate(tokens)
        ]
    return {
        "segment_id": "raw_vocals_0001",
        "start_s": 0.0,
        "end_s": 1.0,
        "text": text,
        "average_log_probability": log_probability,
        "no_speech_probability": no_speech,
        "compression_ratio": compression,
        "words": words,
    }


def acoustic(score: float) -> dict:
    return {
        "status": "supported" if score >= 0.62 else "unsupported",
        "support_score": score,
        "note_activity_overlap_ratio": score,
        "active_frame_ratio": score,
        "segment_rms_dbfs": -30.0,
        "reference_rms_dbfs": -20.0,
        "neighbour_rms_dbfs": -25.0,
        "relative_to_reference_db": -10.0,
    }


class LyricHallucinationFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_filter_config()

    def classify(self, item: dict, support: float, agreement: float | None = 0.8) -> dict:
        return classify_segment(
            item,
            acoustic=acoustic(support),
            source_agreement=agreement,
            config=self.config,
        )

    def test_known_outro_with_weak_audio_is_rejected(self) -> None:
        result = self.classify(
            segment(
                "Thank you for watching!",
                no_speech=0.94,
                log_probability=-1.6,
                probability=0.3,
            ),
            0.05,
            0.0,
        )
        self.assertEqual(result["state"], "rejected_non_lyric")
        self.assertEqual(result["suspicious_pattern_category"], "video_outro")

    def test_same_wording_with_strong_audio_and_timing_is_preserved(self) -> None:
        result = self.classify(segment("Thank you for watching!"), 0.9, 0.9)
        self.assertNotEqual(result["state"], "rejected_non_lyric")
        self.assertTrue(result["strong_support_override"])

    def test_non_vocal_interval_is_rejected(self) -> None:
        result = self.classify(
            segment("Here we go", no_speech=0.96, log_probability=-1.7),
            0.01,
            0.0,
        )
        self.assertEqual(result["state"], "rejected_non_lyric")

    def test_combined_poor_whisper_and_alignment_is_rejected(self) -> None:
        result = self.classify(
            segment(
                "uncertain decoder words",
                no_speech=0.94,
                log_probability=-1.8,
                probability=0.2,
                with_words=False,
            ),
            0.15,
            0.0,
        )
        self.assertEqual(result["state"], "rejected_non_lyric")

    def test_one_mildly_weak_signal_does_not_reject(self) -> None:
        result = self.classify(
            segment("I still believe", log_probability=-1.05),
            0.8,
            0.8,
        )
        self.assertIn(result["state"], {"accepted", "needs_review"})

    def test_quiet_singing_survives_when_note_activity_supports_it(self) -> None:
        audio = np.full(16000, 0.0005, dtype=np.float32)
        context = build_acoustic_context(
            audio,
            16000,
            [(0.0, 1.0)],
            self.config,
        )
        evidence = acoustic_evidence(0.0, 1.0, context, self.config)
        result = classify_segment(
            segment("softly I call"),
            acoustic=evidence,
            source_agreement=0.8,
            config=self.config,
        )
        self.assertNotEqual(result["state"], "rejected_non_lyric")
        self.assertEqual(evidence["note_activity_overlap_ratio"], 1.0)

    def test_valid_short_vocalisation_survives(self) -> None:
        result = self.classify(segment("Ooh"), 0.4, None)
        self.assertNotEqual(result["state"], "rejected_non_lyric")
        self.assertTrue(result["protected_vocalisation"])

    def test_repeated_decoder_filler_with_weak_support_is_rejected(self) -> None:
        result = self.classify(
            segment("la la la la la la", no_speech=0.8, probability=0.35),
            0.05,
            0.0,
        )
        self.assertEqual(result["state"], "rejected_non_lyric")

    def test_raw_candidate_is_unchanged_and_rejected_text_is_not_published(self) -> None:
        raw = {
            "source": "vocals",
            "segments": [
                segment(
                    "Thank you for watching!",
                    no_speech=0.95,
                    log_probability=-1.7,
                    probability=0.2,
                )
            ],
            "transcript": "Thank you for watching!",
        }
        context = build_acoustic_context(
            np.zeros(16000, dtype=np.float32),
            16000,
            [],
            self.config,
        )
        filtered, decisions = filter_primary_candidate(
            raw,
            candidates=[raw],
            acoustic_context=context,
            config=self.config,
        )
        self.assertEqual(raw["transcript"], "Thank you for watching!")
        self.assertEqual(filtered["transcript"], "")
        self.assertEqual(filtered["segments"], [])
        self.assertEqual(decisions[0]["raw_text"], "Thank you for watching!")


if __name__ == "__main__":
    unittest.main()
