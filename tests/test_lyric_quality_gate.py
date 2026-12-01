import unittest

from app.experimental.assess_project_lyric_quality import assess_phrase, suspicious_repetition
from app.experimental.recommendation_explanation_schema import (
    validate_compact_explanation,
    validate_recommendation_payload,
)


def record(text="hold me close", aligned=True):
    tokens = text.split()
    return {
        "phrase_id": "line_01",
        "lyrics": text,
        "start_time_s": 1.0,
        "end_time_s": 2.0,
        "aligned_words": [
            {
                "word": token,
                "alignment_status": "aligned" if aligned else "unaligned",
                "start_time_s": 1.0 + index * 0.1 if aligned else None,
                "end_time_s": 1.08 + index * 0.1 if aligned else None,
                "alignment_score": 0.9 if aligned else 0.0,
            }
            for index, token in enumerate(tokens)
        ],
        "text_context": {"previous_phrase": "stay with me", "next_phrase": "do not go"},
    }


def candidates(text="hold me close", probability=0.9, agreement_text=None):
    second = agreement_text if agreement_text is not None else text
    return [
        {"source": "vocals", "text": text, "word_count": 3, "mean_word_probability": probability, "maximum_no_speech_probability": 0.05},
        {"source": "mix", "text": second, "word_count": 3, "mean_word_probability": probability, "maximum_no_speech_probability": 0.05},
    ]


class LyricQualityGateTests(unittest.TestCase):
    def test_corrected_aligned_phrase_is_verified(self):
        result = assess_phrase(record(), "corrected", candidates())
        self.assertEqual(result["transcript_quality_status"], "verified")
        self.assertEqual(result["emotion_status"], "final")

    def test_good_automatic_phrase_is_likely_correct_and_provisional(self):
        result = assess_phrase(record(), "automatic", candidates())
        self.assertEqual(result["transcript_quality_status"], "likely_correct")
        self.assertEqual(result["emotion_status"], "provisional")

    def test_low_quality_phrase_needs_review(self):
        result = assess_phrase(record(), "automatic", candidates(probability=0.3))
        self.assertEqual(result["transcript_quality_status"], "needs_review")
        self.assertIn("low_automatic_transcription_confidence", result["review_reasons"])

    def test_general_media_caption_language_is_suspicious(self):
        result = assess_phrase(record("please subscribe to channel"), "corrected", candidates("please subscribe to channel"))
        self.assertEqual(result["transcript_quality_status"], "needs_review")
        self.assertTrue(any(reason.startswith("possible_video_or_caption_language") for reason in result["review_reasons"]))

    def test_unaligned_phrase_is_unusable_and_blocked(self):
        result = assess_phrase(record(aligned=False), "automatic", candidates(probability=0.2, agreement_text="unrelated"))
        self.assertEqual(result["transcript_quality_status"], "unusable")
        self.assertEqual(result["emotion_status"], "blocked")
        self.assertFalse(result["recommendation_allowed"])

    def test_suspicious_repetition(self):
        self.assertTrue(suspicious_repetition("love love love love"))
        self.assertFalse(suspicious_repetition("I know I am not alone"))


class RecommendationExplanationSchemaTests(unittest.TestCase):
    def test_compact_limits(self):
        valid = {"feeling": "Quiet longing", "image": "A voice crossing an empty room", "try": "Begin softly and sustain the vowel", "why": "The restrained delivery supports the unresolved lyric"}
        self.assertEqual(validate_compact_explanation(valid), [])
        invalid = dict(valid, feeling="word " * 16)
        self.assertIn("feeling_exceeds_15_words", validate_compact_explanation(invalid))

    def test_unusable_lyrics_forbid_recommendation(self):
        payload = {
            "target_phrase": "x", "target_word_or_syllable": None,
            "recommended_technique": "breathy", "suitability_score": 0.8,
            "confidence": 0.7, "musical_feasibility": {},
            "short_lyric_interpretation": "One plausible reading.",
            "compact_explanation": {"feeling": "Longing", "image": "A distant light", "try": "Use a gentle onset", "why": "It supports restraint"},
            "alternative_technique": "straight_tone", "safety_or_range_warning": None,
            "selection_evidence": {"selected_technique": "breathy"},
            "lyric_quality": {"transcript_quality_status": "unusable"},
        }
        self.assertIn("recommendation_for_unusable_lyrics_forbidden", validate_recommendation_payload(payload))


if __name__ == "__main__":
    unittest.main()
