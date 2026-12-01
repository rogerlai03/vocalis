from __future__ import annotations

import json
import unittest
from pathlib import Path

from app.technique_taxonomy import TECHNIQUE_LABELS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "app" / "config" / "recommendation_techniques.json"
SCHEMA_FILE = PROJECT_ROOT / "docs" / "schemas" / "recommendation_techniques.schema.json"

EXPECTED_CANDIDATES = {
    "straight tone",
    "vibrato",
    "delayed vibrato",
    "breathy tone",
    "soft onset",
    "firm onset",
    "vocal fry onset",
    "crescendo",
    "decrescendo",
    "glissando",
    "portamento",
    "mixed voice",
    "head_or_falsetto_dominant",
    "belt",
    "pharyngeal tone",
}

REQUIRED_TECHNIQUE_FIELDS = {
    "internal_id",
    "user_facing_name",
    "short_definition",
    "type",
    "suitable_phrase_emotions",
    "risky_emotional_uses",
    "valence_arousal_tendencies",
    "minimum_useful_note_duration_s",
    "suitable_pitch_range_conditions",
    "suitable_phrase_conditions",
    "suitable_targets",
    "skill_suitability",
    "vocal_safety_considerations",
    "contraindications",
    "compatible_techniques",
    "conflicting_techniques",
    "current_model_support",
    "dataset_support",
    "evidence_level",
    "explanation_template_guidance",
}


class RecommendationTechniqueTaxonomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        cls.schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
        cls.techniques = cls.config["techniques"]
        cls.by_id = {item["internal_id"]: item for item in cls.techniques}

    def test_json_and_schema_have_expected_stage_status(self) -> None:
        self.assertEqual(self.config["status"], "stage5a_fixed_taxonomy_no_scoring")
        self.assertEqual(
            self.schema["properties"]["status"]["const"],
            "stage5a_fixed_taxonomy_no_scoring",
        )

    def test_technique_ids_are_unique_and_fields_complete(self) -> None:
        self.assertEqual(len(self.by_id), len(self.techniques))
        schema_required = set(
            self.schema["properties"]["techniques"]["items"]["required"]
        )
        self.assertEqual(schema_required, REQUIRED_TECHNIQUE_FIELDS)
        for technique in self.techniques:
            self.assertTrue(REQUIRED_TECHNIQUE_FIELDS.issubset(technique))
            self.assertIn(technique["type"], self.config["allowed_types"])
            self.assertIn(technique["evidence_level"], self.config["evidence_levels"])
            self.assertGreaterEqual(technique["minimum_useful_note_duration_s"], 0.0)

    def test_targets_and_skill_levels_are_valid(self) -> None:
        valid_skills = {"beginner", "intermediate", "advanced"}
        for technique in self.techniques:
            self.assertTrue(technique["suitable_targets"])
            self.assertTrue(set(technique["suitable_targets"]).issubset(self.config["allowed_targets"]))
            self.assertEqual(set(technique["skill_suitability"]), valid_skills)

    def test_valence_and_arousal_ranges_are_bounded(self) -> None:
        for technique in self.techniques:
            tendencies = technique["valence_arousal_tendencies"]
            for field in ("valence_range", "arousal_range"):
                lower, upper = tendencies[field]
                self.assertGreaterEqual(lower, 0.0)
                self.assertLessEqual(upper, 1.0)
                self.assertLessEqual(lower, upper)

    def test_compatibility_references_are_valid(self) -> None:
        known_ids = set(self.by_id)
        for technique_id, technique in self.by_id.items():
            compatible = set(technique["compatible_techniques"])
            conflicting = set(technique["conflicting_techniques"])
            self.assertTrue(compatible.issubset(known_ids))
            self.assertTrue(conflicting.issubset(known_ids))
            self.assertNotIn(technique_id, compatible | conflicting)
            self.assertFalse(compatible & conflicting)

    def test_current_model_labels_reference_real_nine_class_outputs(self) -> None:
        model_labels = set(TECHNIQUE_LABELS)
        for technique in self.techniques:
            support = technique["current_model_support"]
            model_label = support["model_label"]
            if model_label is not None:
                self.assertIn(model_label, model_labels)
            if support["detectable"]:
                self.assertIsNotNone(model_label)

    def test_candidate_list_is_complete_and_exclusions_are_explicit(self) -> None:
        evaluations = {item["candidate"]: item for item in self.config["candidate_evaluation"]}
        self.assertEqual(set(evaluations), EXPECTED_CANDIDATES)
        self.assertEqual(evaluations["vocal fry onset"]["disposition"], "rejected_detection_only")
        self.assertEqual(evaluations["pharyngeal tone"]["disposition"], "rejected_detection_only")
        accepted_ids = {
            item.get("taxonomy_id")
            for item in evaluations.values()
            if item.get("taxonomy_id")
        }
        self.assertEqual(accepted_ids, set(self.by_id))

    def test_emotion_entries_are_contextual_not_direct_mappings(self) -> None:
        for technique in self.techniques:
            for field in ("suitable_phrase_emotions", "risky_emotional_uses"):
                for item in technique[field]:
                    self.assertIsInstance(item, dict)
                    self.assertTrue(item["emotion"])
                    self.assertTrue(item["condition"])
        self.assertIn("No emotion maps directly", self.config["global_constraints"]["context_rule"])

    def test_explanation_guidance_matches_compact_schema(self) -> None:
        required = {"feeling", "image", "try", "why"}
        for technique in self.techniques:
            self.assertEqual(set(technique["explanation_template_guidance"]), required)

    def test_register_and_belt_safeguards_are_preserved(self) -> None:
        constraints = self.config["global_constraints"]
        self.assertIn("not treated as identical", constraints["register_rule"])
        self.assertIn("never mapped directly to chest voice", constraints["belt_rule"])
        belt = self.by_id["belt"]
        self.assertEqual(belt["skill_suitability"]["beginner"], "not_recommended")
        self.assertTrue(belt["suitable_pitch_range_conditions"]["user_range_required"])

    def test_taxonomy_contains_no_scoring_configuration(self) -> None:
        serialized = json.dumps(self.config).lower()
        forbidden_keys = {'"recommendation_weights"', '"scoring_weights"', '"emotion_to_technique_scores"'}
        for key in forbidden_keys:
            self.assertNotIn(key, serialized)


if __name__ == "__main__":
    unittest.main()
