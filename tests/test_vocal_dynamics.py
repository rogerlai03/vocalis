"""Tests for conservative crescendo and decrescendo evidence."""

import unittest

import numpy as np

from app.analyze_vocal_dynamics import (
    DynamicFeatures,
    analyze_interval,
    analyze_phrase,
    load_settings,
)
from app.project_api_data import _dynamic_guidance_marks
from app.project_workflow import POST_REVIEW_STAGE_IDS
from app.run_project_guidance import GUIDANCE_STAGES


class VocalDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings()
        self.times = np.arange(0.0, 2.01, 0.02)

    def features(self, levels, voiced=None):
        return DynamicFeatures(
            times_s=self.times,
            rms_db=np.asarray(levels, dtype=np.float64),
            voiced_probability=(
                np.ones_like(self.times) * 0.95
                if voiced is None
                else np.asarray(voiced, dtype=np.float64)
            ),
            hop_duration_s=0.02,
            global_peak_db=-10.0,
        )

    def test_smooth_voiced_growth_is_crescendo(self):
        result = analyze_interval(
            self.features(np.linspace(-24.0, -12.0, self.times.size)),
            0.0,
            2.0,
            self.settings,
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["direction"], "crescendo")

    def test_smooth_voiced_taper_is_decrescendo(self):
        result = analyze_interval(
            self.features(np.linspace(-12.0, -24.0, self.times.size)),
            0.0,
            2.0,
            self.settings,
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["direction"], "decrescendo")

    def test_brief_emphasis_is_not_a_dynamic_mark(self):
        levels = -20.0 + 7.0 * np.exp(-((self.times - 1.0) / 0.25) ** 2)
        result = analyze_interval(
            self.features(levels), 0.0, 2.0, self.settings
        )
        self.assertFalse(result["accepted"])
        self.assertIn("dynamic_change_too_small", result["rejection_reasons"])

    def test_internal_unvoiced_reset_is_rejected(self):
        voiced = np.ones_like(self.times) * 0.95
        voiced[(self.times >= 0.8) & (self.times <= 1.2)] = 0.05
        result = analyze_interval(
            self.features(
                np.linspace(-24.0, -12.0, self.times.size), voiced
            ),
            0.0,
            2.0,
            self.settings,
        )
        self.assertFalse(result["accepted"])
        self.assertIn(
            "internal_unvoiced_interruption", result["rejection_reasons"]
        )

    def test_single_sustained_word_gets_word_level_target(self):
        line = {
            "line_id": "line_01",
            "text": "Stay",
            "start_s": 0.0,
            "end_s": 2.0,
            "words": [
                {
                    "word_id": "word_001",
                    "text": "Stay",
                    "start_s": 0.0,
                    "end_s": 2.0,
                }
            ],
        }
        result, _ = analyze_phrase(
            line,
            self.features(np.linspace(-24.0, -12.0, self.times.size)),
            self.settings,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["scope"], "word")
        self.assertEqual(result["word_ids"], ["word_001"])

    def test_dynamic_mark_uses_existing_detection_and_hides_when_blocked(self):
        detection = {
            "dynamic": "crescendo",
            "scope": "word",
            "word_ids": ["word_001"],
            "learner_tooltip": {
                "approach": "Crescendo",
                "definition": "A gradual increase in vocal intensity.",
                "what_to_do": "Grow smoothly without pushing.",
                "where_to_apply": "On Stay",
                "why_it_fits": "The reference vocal grows steadily.",
            },
        }
        marks = _dynamic_guidance_marks("line_01", "final", detection)
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0]["technique_name"], "Crescendo")
        self.assertEqual(marks[0]["word_ids"], ["word_001"])
        self.assertEqual(
            _dynamic_guidance_marks("line_01", "blocked", detection), []
        )

    def test_stage_is_registered_without_replacing_technique_analysis(self):
        stage_ids = [stage.stage_id for stage in GUIDANCE_STAGES]
        self.assertIn("technique_analysis", stage_ids)
        self.assertIn("vocal_dynamics_v1", stage_ids)
        self.assertIn("vocal_dynamics_v1", POST_REVIEW_STAGE_IDS)


if __name__ == "__main__":
    unittest.main()
