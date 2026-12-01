from __future__ import annotations

import inspect
import json
import unittest
from pathlib import Path

from app.generate_learner_guidance import (
    CONFIG_PATH,
    apply_repeat_consistency,
    build_phrase_guidance,
    select_safe_recommendation,
)
from app.project_workflow import POST_REVIEW_STAGE_IDS, PROJECT_ROOT


SCHEMA_PATH = (
    PROJECT_ROOT / "docs/schemas/learner_guidance_v1.schema.json"
)


class Stage5FLearnerGuidanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def phrase(self, **overrides):
        values = {
            "phrase_id": "unseen_line_01",
            "lyrics": "When morning finds me, I will try again",
            "previous_lyrics": "The longest night is ending",
            "next_lyrics": "I can begin once more",
            "start_time_s": 10.0,
            "end_time_s": 13.0,
            "quality": {
                "lyrics_source": "corrected",
                "transcript_quality_status": "verified",
                "transcript_quality_score": 0.94,
                "recommendation_allowed": True,
                "review_reasons": [],
            },
            "emotion": {
                "emotion_status": "final",
                "primary_emotion": "hope",
                "confidence": 0.82,
                "arousal": 0.55,
                "salient_words": [
                    {"word": "try", "salience_score": 0.8},
                    {"word": "morning", "salience_score": 0.6},
                ],
            },
            "recommendation_phrase": {"recommendations": []},
            "presentation_phrase": {},
            "technique_document": {"phrase_mappings": []},
            "register_document": {"phrases": []},
            "config": self.config,
        }
        values.update(overrides)
        return build_phrase_guidance(**values)

    def test_unseen_phrase_uses_no_annotation_lookup(self) -> None:
        result = self.phrase()
        self.assertEqual(result["emotional_intention"], "hopeful and open")
        self.assertEqual(result["important_words"], ["try", "morning"])
        self.assertFalse(result["generation_basis"]["manual_annotation_used"])
        source = inspect.getsource(build_phrase_guidance).lower()
        self.assertNotIn("annotation.csv", source)
        self.assertNotIn("semantic_phrase", source)

    def test_important_words_are_grounded_and_literary_fields_absent(self) -> None:
        emotion = {
            "emotion_status": "final",
            "primary_emotion": "tenderness",
            "confidence": 0.8,
            "arousal": 0.3,
            "salient_words": [
                {"word": "ending", "salience_score": 0.9},
                {"word": "invented-place", "salience_score": 1.0},
            ],
        }
        result = self.phrase(emotion=emotion)
        self.assertEqual(result["important_words"], ["ending"])
        for forbidden in self.config["forbidden_production_fields"]:
            self.assertNotIn(forbidden, result)

    def test_short_vocalisation_has_no_semantic_story(self) -> None:
        result = self.phrase(
            lyrics="Ooh",
            emotion={
                "emotion_status": "final",
                "primary_emotion": "sadness",
                "confidence": 0.81,
                "arousal": 0.2,
                "salient_words": [{"word": "ooh", "salience_score": 1}],
            },
        )
        self.assertTrue(result["short_vocalisation"])
        self.assertEqual(result["important_words"], [])
        self.assertIn("surrounding emotion", result["why_this_fits"].lower())
        self.assertNotIn("story", json.dumps(result).lower())

    def test_weak_technique_evidence_stays_uncertain(self) -> None:
        result = self.phrase(
            technique_document={
                "thresholds": {"breathy": 0.96},
                "phrase_mappings": [
                    {
                        "phrase_id": "unseen_line_01",
                        "text": "When morning finds me, I will try again",
                        "status": "review_required",
                        "labels": [],
                        "candidate_labels": [
                            {"label": "breathy", "confidence": 0.6}
                        ],
                    }
                ],
            }
        )
        self.assertEqual(
            result["detected_vocal_approach"]["label"],
            "no reliable technique detected",
        )

    def test_belt_and_unsupported_glide_are_withheld(self) -> None:
        phrase = {
            "recommendations": [
                {"rank": 1, "technique_id": "belt"},
                {"rank": 2, "technique_id": "portamento_glide"},
                {"rank": 3, "technique_id": "vibrato"},
            ]
        }
        recommendation, reasons = select_safe_recommendation(
            phrase,
            {"model_label": "straight_tone"},
            {},
            self.config,
        )
        self.assertEqual(recommendation["technique_id"], "vibrato")
        self.assertIn("belt_disabled", reasons)
        self.assertIn("glide_without_audio_support", reasons)

    def test_repeat_consistency_requires_materially_same_evidence(self) -> None:
        first = self.phrase()
        first["phrase_id"] = "line_01"
        second = json.loads(json.dumps(first))
        second["phrase_id"] = "line_02"
        second["repeat"] = {
            "repeated_from_phrase_id": "line_01",
            "same_core_guidance": True,
            "changed_musical_context": False,
        }
        second["suggested_approach"] = ["Different draft wording."]
        apply_repeat_consistency([first, second])
        self.assertEqual(
            second["suggested_approach"], first["suggested_approach"]
        )

    def test_schema_and_workflow_registration(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertIn("learner_guidance_v1", POST_REVIEW_STAGE_IDS)
        required = set(schema["$defs"]["phrase"]["required"])
        self.assertTrue(
            {
                "emotional_intention",
                "important_words",
                "detected_vocal_approach",
                "suggested_approach",
                "why_this_fits",
                "overall_confidence",
            }.issubset(required)
        )


if __name__ == "__main__":
    unittest.main()
