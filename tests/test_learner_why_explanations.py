from __future__ import annotations

import copy
import re
import unittest

from app.experimental.polish_project_coaching_cards import (
    CONFIG_PATH,
    load_json,
    musical_reason,
)
from app.learner_why_explanations import learner_why_explanation
from app.project_api_data import _lyric_guidance_marks


CONFIG = load_json(CONFIG_PATH)


class LearnerWhyExplanationTests(unittest.TestCase):
    def explanation(self, emotion: str, technique: str = "Breathy tone") -> str:
        return learner_why_explanation(
            emotion_label=emotion,
            technique_name=technique,
            target_text="dark",
        )

    def test_supported_emotions_use_plain_natural_explanations(self) -> None:
        expected_words = {
            "sadness": "sadness",
            "hope": "hope",
            "tenderness": "tender",
            "regret": "regret",
            "longing": "longing",
            "tension": "tension",
            "release": "release",
        }
        for emotion, expected in expected_words.items():
            with self.subTest(emotion=emotion):
                text = self.explanation(emotion)
                self.assertIn(expected, text.casefold())
                self.assertTrue(text[0].isupper())
                self.assertTrue(text.endswith("."))
                self.assertGreaterEqual(len(text.split()), 12)
                self.assertLessEqual(len(text.split()), 24)

    def test_internal_evidence_and_duration_are_absent(self) -> None:
        text = self.explanation("tenderness")
        self.assertNotRegex(text, r"\b\d+(?:\.\d+)?\s*(?:seconds?|s)\b")
        for forbidden in (
            "emotion reading",
            "tenderness reading",
            "model evidence",
            "confidence",
            "let breathy tone shape",
            "phrase centres on",
        ):
            self.assertNotIn(forbidden, text.casefold())

    def test_technique_name_uses_sentence_case_inside_sentence(self) -> None:
        text = self.explanation("tenderness", "Breathy tone")
        self.assertIn("breathy tone", text)
        self.assertNotIn("Breathy tone", text)

    def test_weak_or_unknown_evidence_uses_neutral_fallback(self) -> None:
        expected = (
            "This approach keeps the lyric clear and expressive without adding "
            "unnecessary vocal intensity."
        )
        for emotion in ("ambiguous", "neutral_or_ambiguous", "unknown_label"):
            self.assertEqual(self.explanation(emotion), expected)

    def test_generator_does_not_mutate_emotion_or_recommendation(self) -> None:
        recommendation = {
            "user_facing_technique_name": "Vibrato",
            "emotion_evidence": {"primary_emotion": "hope", "confidence": 0.8},
            "musical_evidence": {
                "phrase_duration_s": 3.84,
                "maximum_note_duration_s": 1.2,
            },
        }
        before = copy.deepcopy(recommendation)
        why = musical_reason(
            recommendation,
            {"label": "home", "source": "aligned_word"},
            CONFIG,
        )
        self.assertEqual(recommendation, before)
        self.assertIn("hope", why.casefold())
        self.assertNotRegex(why, r"3\.84|1\.2|second")

    def test_tooltip_keeps_target_and_replaces_legacy_why_only(self) -> None:
        words = [
            {"word_id": "w1", "text": "in", "start_time_s": 1.0, "end_time_s": 1.2},
            {"word_id": "w2", "text": "dark", "start_time_s": 1.2, "end_time_s": 1.6},
        ]
        marks = _lyric_guidance_marks(
            "line_01",
            words,
            "final",
            {
                "technique": "Breathy tone",
                "target": "dark",
                "try": "Keep the sound light.",
                "why": "The tenderness reading and 3.84-second phrase let Breathy tone shape dark clearly.",
            },
            {"recommendation": None, "suggested_approach": []},
            None,
            None,
            {"primary_emotion": "tenderness"},
        )
        self.assertEqual(marks[0]["scope"], "word")
        self.assertEqual(marks[0]["word_ids"], ["w2"])
        why = marks[0]["tooltip"]["why_it_fits"]
        self.assertIn("tender", why.casefold())
        self.assertIn("breathy tone", why)
        self.assertNotRegex(why, r"3\.84|second|reading")


if __name__ == "__main__":
    unittest.main()
