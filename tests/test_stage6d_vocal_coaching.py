from __future__ import annotations

import json
import unittest

from app.generate_vocal_coaching import (
    CONFIG_PATH,
    build_phrase_coaching,
    recommendation_gate,
)
from app.project_api_data import _learner_vocal_coaching
from app.project_workflow import POST_REVIEW_STAGE_IDS


class Stage6DVocalCoachingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def learner(self, **overrides):
        value = {
            "phrase_id": "line_test",
            "lyric_text": "Carry this light home",
            "start_time_s": 1.0,
            "end_time_s": 4.0,
            "short_vocalisation": False,
            "warnings": [],
            "evidence_ids": ["emotion:line_test", "recommendation:line_test"],
        }
        value.update(overrides)
        return value

    def recommendation(self, technique_id: str, **overrides):
        value = {
            "technique_id": technique_id,
            "user_facing_technique_name": technique_id,
            "rank": 1,
            "target": "light",
            "target_type": "word",
            "target_start_time_s": 2.0,
            "target_end_time_s": 2.4,
            "final_suitability_score": 0.86,
            "musical_feasibility_score": 0.86,
            "emotion_evidence": {"emotional_intensity": 0.82},
            "musical_evidence": {
                "phrase_duration_s": 3.0,
                "maximum_note_duration_s": 1.4,
                "pitch_range_semitones": 8,
                "meaningful_pitch_transitions": [
                    {"reliability_status": "reliable"}
                ],
            },
            "technique_gate_evidence": {
                "pitch_region_appropriate": True,
                "user_range_known": True,
            },
            "support_status": "approved",
        }
        value.update(overrides)
        return value

    def build(
        self,
        technique_id: str | None,
        *,
        detected: list[str] | None = None,
        register: str | None = None,
        recommendation_overrides: dict | None = None,
        learner_overrides: dict | None = None,
        melismas: list[dict] | None = None,
        additional_recommendations: list[dict] | None = None,
    ):
        recommendation = (
            self.recommendation(
                technique_id, **(recommendation_overrides or {})
            )
            if technique_id
            else None
        )
        technique_phrase = {
            "phrase_id": "line_test",
            "status": "confident" if detected else "review_required",
            "labels": detected or [],
            "probabilities": {
                label: 0.9 - index * 0.05
                for index, label in enumerate(detected or [])
            },
        }
        return build_phrase_coaching(
            phrase={
                "line_id": "line_test",
                "text": (learner_overrides or {}).get(
                    "lyric_text", "Carry this light home"
                ),
                "start_s": 1.0,
                "end_s": 4.0,
            },
            learner=self.learner(**(learner_overrides or {})),
            recommendation_phrase={
                "recommendations": (
                    ([recommendation] if recommendation else [])
                    + (additional_recommendations or [])
                )
            },
            technique_phrase=technique_phrase,
            register_phrase={"predicted_register": register} if register else {},
            melismas=melismas or [],
            config=self.config,
        )

    def test_all_trained_detection_labels_can_appear(self) -> None:
        labels = list(self.config["detection"]["label_names"])
        for label in labels:
            with self.subTest(label=label):
                result = self.build(None, detected=[label])
                self.assertNotEqual(
                    result["detected_reference"]["summary"],
                    "No clear vocal technique detected",
                )

    def test_all_coaching_techniques_can_be_selected_with_support(self) -> None:
        for technique_id in self.config["techniques"]:
            detected = []
            register = None
            overrides = {}
            if technique_id == "pharyngeal_tone":
                detected = ["pharyngeal"]
            elif technique_id == "vocal_fry":
                detected = ["vocal_fry"]
                overrides = {"coaching_location": "phrase_onset"}
            elif technique_id == "mixed_voice":
                register = "mixed"
            elif technique_id == "head_or_falsetto_dominant":
                register = "head_or_falsetto_dominant"
            with self.subTest(technique=technique_id):
                result = self.build(
                    technique_id,
                    detected=detected,
                    register=register,
                    recommendation_overrides=overrides,
                )
                self.assertEqual(
                    result["suggested_learner_approach"]["technique_id"],
                    technique_id,
                )

    def test_compatible_and_conflicting_detections_are_conservative(self) -> None:
        compatible = self.build(None, detected=["breathy", "falsetto"])
        self.assertEqual(
            len(compatible["detected_reference"]["techniques"]), 2
        )
        conflict = self.build(None, detected=["belt", "falsetto"])
        self.assertEqual(len(conflict["detected_reference"]["techniques"]), 1)

    def test_compatible_recommendations_add_one_secondary_detail(self) -> None:
        secondary = self.recommendation(
            "crescendo", rank=2, relationship="compatible", can_combine=True
        )
        result = self.build(
            "straight_tone", additional_recommendations=[secondary]
        )
        self.assertEqual(
            result["suggested_learner_approach"]["secondary_detail"],
            "Crescendo",
        )
        self.assertEqual(
            result["source_recommendation"]["secondary_technique_id"],
            "crescendo",
        )
        self.assertLessEqual(len(" ".join(result["how_to_do"]).split()), 35)

    def test_weak_detection_gets_exact_foundational_message(self) -> None:
        result = self.build(None)
        self.assertEqual(
            result["detected_reference"]["summary"],
            "No clear vocal technique detected",
        )
        self.assertTrue(
            result["suggested_learner_approach"]["is_foundational"]
        )

    def test_vibrato_and_glide_require_musical_evidence(self) -> None:
        for technique_id, evidence in (
            ("vibrato", {"maximum_note_duration_s": 0.2}),
            ("portamento_glide", {"meaningful_pitch_transitions": []}),
        ):
            recommendation = self.recommendation(technique_id)
            recommendation["musical_evidence"].update(evidence)
            accepted, reasons = recommendation_gate(
                recommendation, {}, {}, self.learner(), self.config
            )
            self.assertFalse(accepted)
            self.assertTrue(reasons)

    def test_supported_and_blocked_belt(self) -> None:
        supported = self.build("belt", register="mixed")
        self.assertEqual(
            supported["suggested_learner_approach"]["technique_id"],
            "belt",
        )
        self.assertNotIn("shouting", " ".join(supported["how_to_do"]).lower())
        blocked = self.build(
            "belt",
            register="head_or_falsetto_dominant",
            recommendation_overrides={
                "emotion_evidence": {"emotional_intensity": 0.3},
                "technique_gate_evidence": {
                    "pitch_region_appropriate": False,
                    "user_range_known": False,
                },
            },
        )
        self.assertTrue(
            blocked["suggested_learner_approach"]["is_foundational"]
        )
        self.assertEqual(blocked["blocked_recommendations"][0]["technique_id"], "belt")

    def test_fry_must_be_brief_and_pharyngeal_must_not_risk_constriction(self) -> None:
        brief = self.build(
            "vocal_fry",
            detected=["vocal_fry"],
            recommendation_overrides={"coaching_location": "phrase_onset"},
        )
        self.assertEqual(
            brief["suggested_learner_approach"]["technique_id"], "vocal_fry"
        )
        sustained = self.build(
            "vocal_fry",
            detected=["vocal_fry"],
            recommendation_overrides={
                "coaching_location": "phrase_onset",
                "target_start_time_s": 1.0,
                "target_end_time_s": 2.2,
            },
        )
        self.assertTrue(
            sustained["suggested_learner_approach"]["is_foundational"]
        )
        pharyngeal = self.build(
            "pharyngeal_tone", detected=["pharyngeal"]
        )
        self.assertNotIn(
            "squeeze",
            " ".join(pharyngeal["how_to_do"]).lower(),
        )
        blocked = self.build(
            "pharyngeal_tone",
            detected=["pharyngeal"],
            learner_overrides={"warnings": ["constriction_risk"]},
        )
        self.assertTrue(
            blocked["suggested_learner_approach"]["is_foundational"]
        )

    def test_short_vocalisation_and_melisma_stay_musical(self) -> None:
        result = self.build(
            None,
            learner_overrides={"lyric_text": "Ooh", "short_vocalisation": True},
            melismas=[{"candidate_id": "melisma_1", "lyric_word": "Ooh"}],
        )
        self.assertTrue(result["short_vocalisation"])
        self.assertTrue(result["melisma_present"])
        self.assertIn("melodic run", result["where_to_apply"])
        self.assertNotIn("meaning", json.dumps(result).lower())

    def test_execution_limit_and_normal_api_hides_internal_values(self) -> None:
        result = self.build("breathy_tone", detected=["straight_tone"])
        self.assertLessEqual(
            len(" ".join(result["how_to_do"]).split()), 35
        )
        learner_view = _learner_vocal_coaching(result)
        serialized = json.dumps(learner_view)
        for forbidden in (
            "internal_confidence", "probabilities", "recommendation_suitability",
            "musical_feasibility", "blocked_recommendations",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_workflow_registration_and_no_global_disabled_list(self) -> None:
        self.assertIn("vocal_coaching_v1", POST_REVIEW_STAGE_IDS)
        self.assertNotIn("disabled_techniques", self.config)


if __name__ == "__main__":
    unittest.main()
