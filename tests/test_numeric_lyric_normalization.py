from __future__ import annotations

import unittest

from app.experimental.analyze_project_emotions import contextual_text
from app.experimental.assess_project_lyric_quality import assess_phrase
from app.experimental.prepare_project_emotion_context import (
    build_context_records,
)
from app.lyric_text_normalization import (
    comparison_variants,
    display_units,
    matching_spoken_span,
    normalize_for_analysis,
    normalization_record,
)


def record(
    text: str,
    *,
    aligned: bool = True,
    previous: str = "remember that summer",
    next_phrase: str = "we were young",
) -> dict:
    units = display_units(text)
    return {
        "phrase_id": "line_01",
        "lyrics": text,
        "start_time_s": 1.0,
        "end_time_s": 2.0,
        "aligned_words": [
            {
                "word": unit,
                "start_time_s": 1.0 if aligned else None,
                "end_time_s": 2.0 if aligned else None,
                "alignment_score": 0.9 if aligned else 0.0,
            }
            for unit in units
        ],
        "text_context": {
            "previous_phrase": previous,
            "next_phrase": next_phrase,
        },
    }


def candidates(
    vocals: str,
    mix: str | None = None,
    *,
    probability: float = 0.9,
    no_speech: float = 0.05,
) -> list[dict]:
    return [
        {
            "source": "vocals",
            "text": vocals,
            "word_count": len(vocals.split()),
            "mean_word_probability": probability,
            "maximum_no_speech_probability": no_speech,
        },
        {
            "source": "mix",
            "text": mix if mix is not None else vocals,
            "word_count": len((mix if mix is not None else vocals).split()),
            "mean_word_probability": probability,
            "maximum_no_speech_probability": no_speech,
        },
    ]


class NumericLyricNormalizationTests(unittest.TestCase):
    def test_required_numeric_forms(self) -> None:
        self.assertEqual(normalize_for_analysis("1"), "one")
        self.assertEqual(normalize_for_analysis("22"), "twenty two")
        self.assertEqual(normalize_for_analysis("100"), "one hundred")
        self.assertEqual(normalize_for_analysis("1989"), "nineteen eighty nine")
        self.assertEqual(
            normalize_for_analysis("2024"), "twenty twenty four"
        )
        self.assertEqual(normalize_for_analysis("3.5"), "three point five")
        self.assertEqual(normalize_for_analysis("1st"), "first")
        self.assertEqual(normalize_for_analysis("22nd"), "twenty second")
        self.assertEqual(normalize_for_analysis("9 to 5"), "nine to five")
        self.assertEqual(normalize_for_analysis("24/7"), "twenty four seven")
        self.assertEqual(normalize_for_analysis("7 rings"), "seven rings")
        self.assertEqual(normalize_for_analysis("I'm 22"), "i'm twenty two")
        self.assertEqual(
            normalize_for_analysis("one in a million"),
            "one in a million",
        )

    def test_2002_has_bounded_plausible_variants(self) -> None:
        variants = comparison_variants("2002")
        self.assertIn("two thousand two", variants)
        self.assertIn("two thousand and two", variants)
        self.assertIn("twenty oh two", variants)
        self.assertLessEqual(len(variants), 3)

    def test_digit_matches_written_alignment_words(self) -> None:
        self.assertEqual(
            matching_spoken_span(
                "2002", ["two", "thousand", "two"]
            ),
            3,
        )
        self.assertEqual(
            matching_spoken_span("2002", ["twenty", "oh", "two"]),
            3,
        )
        self.assertEqual(
            matching_spoken_span("22", ["twenty-two"]),
            1,
        )

    def test_confirmed_numeric_lyric_is_not_blocked(self) -> None:
        for transcript in ("two thousand two", "twenty oh two"):
            result = assess_phrase(
                record("2002"),
                "corrected",
                candidates(transcript),
            )
            self.assertEqual(
                result["transcript_quality_status"], "verified"
            )
            self.assertTrue(result["recommendation_allowed"])
            self.assertEqual(result["lyrics"], "2002")
            self.assertEqual(
                result["normalized_analysis_text"]["analysis_text"],
                "two thousand two",
            )
            self.assertIn(
                "numeric_pronunciation_ambiguous",
                result["review_reasons"],
            )

    def test_mixed_numeric_phrases_remain_usable(self) -> None:
        cases = (
            ("7 rings", "seven rings"),
            ("9 to 5", "nine to five"),
            ("22", "twenty-two"),
        )
        for display, transcript in cases:
            result = assess_phrase(
                record(display),
                "corrected",
                candidates(transcript),
            )
            self.assertNotEqual(
                result["transcript_quality_status"], "unusable"
            )
            self.assertEqual(result["lyrics"], display)

    def test_numeric_phrase_with_poor_audio_can_still_be_blocked(self) -> None:
        result = assess_phrase(
            record("2002", aligned=False),
            "automatic",
            candidates(
                "unrelated words",
                "different text",
                probability=0.15,
                no_speech=0.95,
            ),
        )
        self.assertEqual(result["transcript_quality_status"], "unusable")

    def test_numbered_media_caption_can_still_be_blocked(self) -> None:
        result = assess_phrase(
            record(
                "subscribe to channel 2024",
                previous="instrumental",
                next_phrase="instrumental",
            ),
            "automatic",
            candidates(
                "subscribe to channel twenty twenty four",
                probability=0.3,
                no_speech=0.92,
            ),
        )
        self.assertEqual(result["transcript_quality_status"], "unusable")
        self.assertTrue(
            any(
                reason.startswith("possible_video_or_caption_language")
                for reason in result["review_reasons"]
            )
        )

    def test_context_preserves_display_and_selects_one_nlp_reading(self) -> None:
        lines = [
            {
                "line_id": "line_01",
                "text": "2002",
                "start_s": 1.0,
                "end_s": 2.0,
                "words": [
                    {
                        "text": "2002",
                        "start_s": 1.0,
                        "end_s": 2.0,
                        "score": 0.9,
                        "match_status": "aligned",
                    }
                ],
            }
        ]
        context = build_context_records(lines, [], [], [], 3.0)[0]
        self.assertEqual(context["lyrics"], "2002")
        self.assertEqual(context["analysis_lyrics"], "two thousand two")
        self.assertEqual(context["aligned_words"][0]["word"], "2002")
        self.assertEqual(
            context["aligned_words"][0]["analysis_word"],
            "two thousand two",
        )
        self.assertIn("two thousand two", contextual_text(context))
        self.assertNotIn(
            "twenty oh two </s> two thousand two",
            contextual_text(context),
        )

    def test_normalization_record_keeps_display_text(self) -> None:
        result = normalization_record("I'm 22")
        self.assertEqual(result["display_text"], "I'm 22")
        self.assertEqual(result["analysis_text"], "i'm twenty two")


if __name__ == "__main__":
    unittest.main()
