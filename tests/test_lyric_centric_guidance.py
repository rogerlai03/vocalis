"""Focused tests for the lyric-centred guidance API representation."""

import unittest

from app.project_api_data import (
    _lyric_guidance_marks,
    _lyric_words,
    _resolve_guidance_target,
)


def aligned_words():
    return [
        {
            "word_id": "word_001",
            "text": "I",
            "start_time_s": 1.0,
            "end_time_s": 1.2,
        },
        {
            "word_id": "word_002",
            "text": "know",
            "start_time_s": 1.25,
            "end_time_s": 1.6,
        },
        {
            "word_id": "word_003",
            "text": "why",
            "start_time_s": 1.65,
            "end_time_s": 2.0,
        },
    ]


class LyricCentricGuidanceTests(unittest.TestCase):
    def test_aligned_word_timing_is_preserved_for_frontend(self):
        words = _lyric_words(
            {
                "line_id": "line_01",
                "words": [
                    {
                        "word_id": "word_001",
                        "text": "Hello",
                        "start_s": 3.25,
                        "end_s": 3.91,
                        "match_status": "aligned",
                        "review_required": False,
                        "score": 0.98,
                    }
                ],
            }
        )
        self.assertEqual(words, [
            {
                "word_id": "word_001",
                "text": "Hello",
                "start_time_s": 3.25,
                "end_time_s": 3.91,
                "alignment_status": "aligned",
                "review_required": False,
            }
        ])
        self.assertNotIn("score", words[0])


    def test_existing_target_resolves_to_word_or_contiguous_span(self):
        words = aligned_words()
        self.assertEqual(_resolve_guidance_target(words, "know"), {
            "scope": "word",
            "word_ids": ["word_002"],
        })
        self.assertEqual(_resolve_guidance_target(words, "know why"), {
            "scope": "span",
            "word_ids": ["word_002", "word_003"],
        })


    def test_broad_or_unmatched_target_stays_at_phrase_level(self):
        words = aligned_words()
        self.assertEqual(_resolve_guidance_target(words, "MIDI 67"), {
            "scope": "phrase",
            "word_ids": [],
        })
        self.assertEqual(_resolve_guidance_target(words, "invented target"), {
            "scope": "phrase",
            "word_ids": [],
        })


    def test_marks_are_grounded_and_blocked_lines_have_none(self):
        words = aligned_words()
        guidance = {
            "technique": "Soft onset",
            "target": "know why",
            "try": "Begin gently and keep both words connected.",
            "why": "This supports the existing emotional direction.",
        }
        learner = {"recommendation": None, "suggested_approach": []}
        coaching = {
            "suggested_learner_approach": {"name": "Soft onset"},
            "where_to_apply": "Across know why",
            "how_to_do": ["Start without a hard attack."],
            "detected_reference": {"techniques": []},
        }
        marks = _lyric_guidance_marks(
            "line_01", words, "final", guidance, learner, coaching, None
        )
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0]["scope"], "span")
        self.assertEqual(
            marks[0]["word_ids"], ["word_002", "word_003"]
        )
        self.assertEqual(
            marks[0]["tooltip"]["what_to_do"],
            "Start without a hard attack.",
        )
        self.assertEqual(
            _lyric_guidance_marks(
                "line_01", words, "blocked", guidance, learner, coaching, None
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
