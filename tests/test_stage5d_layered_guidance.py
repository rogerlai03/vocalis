from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from app.experimental.generate_layered_vocal_guidance import (
    CONFIG_PATH,
    build_document,
    is_short_vocalisation,
    register_output,
    run,
    word_count,
)
from app.project_api_data import build_aggregate_analysis


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_IDS = (
    "alan_walker_alone_demo",
    "bruno_mars_talking_to_the_moon_official_lyric_video_144222",
    "can_t_help_falling_in_love_elvis_presley_boyce_avenue_acoust_144045",
)
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Stage5DLayeredGuidanceTests(unittest.TestCase):
    def test_short_vocalisation_does_not_receive_an_invented_story(self) -> None:
        self.assertTrue(is_short_vocalisation("Oh, oh", CONFIG))
        self.assertFalse(is_short_vocalisation("Oh, I still remember you", CONFIG))

    def test_missing_register_and_voiced_evidence_is_unavailable(self) -> None:
        output = register_output(None)
        self.assertEqual(output["raw_register_label"], "unavailable")
        self.assertFalse(output["estimated_setup"]["available"])
        self.assertEqual(
            output["estimated_setup"]["user_facing_name"],
            "Vocal setup unavailable",
        )

    def test_interpretation_does_not_require_a_technique(self) -> None:
        document, _ = build_document("alan_walker_alone_demo")
        phrases = document["phrases"]
        self.assertTrue(
            any(
                phrase["interpretation_available"]
                and not phrase["technique_available"]
                for phrase in phrases
            )
        )

    def test_no_phrase_invents_a_technique_or_register(self) -> None:
        for project_id in PROJECT_IDS:
            document, report = build_document(project_id)
            self.assertFalse(report["unsupported_or_exaggerated_interpretations"])
            project = PROJECT_ROOT / "data" / "projects" / project_id
            stage5c1 = json.loads(
                (
                    project
                    / "working/analysis/recommendations/coaching/stage5c1/"
                    "coaching_cards_stage5c1_presentation.json"
                ).read_text(encoding="utf-8")
            )
            selected = {
                str(item["phrase_id"]): (
                    (item.get("displayed_primary") or {}).get("technique_id")
                )
                for item in stage5c1["phrases"]
            }
            for phrase in document["phrases"]:
                technique = phrase["optional_technique"]
                if technique["available"]:
                    self.assertEqual(
                        technique["technique_id"],
                        selected[phrase["phrase_id"]],
                    )

    def test_word_limits_and_plausible_reading_flag(self) -> None:
        for project_id in PROJECT_IDS:
            document, report = build_document(project_id)
            self.assertFalse(
                [
                    issue
                    for issue in report["issues"]
                    if issue["type"] == "word_limit"
                ]
            )
            for phrase in document["phrases"]:
                for field in (
                    "imagined_situation",
                    "simple_lyric_meaning",
                    "emotional_direction",
                ):
                    value = phrase[field]
                    if value:
                        self.assertLessEqual(
                            word_count(value),
                            int(CONFIG["word_limits"][field]),
                        )
                if phrase["interpretation_available"]:
                    self.assertTrue(
                        phrase["interpretation_is_plausible_reading"]
                    )

    def test_raw_uncertainty_does_not_block_practical_estimate(self) -> None:
        document, _ = build_document("alan_walker_alone_demo")
        self.assertTrue(
            any(
                phrase["register"]["raw_register_label"] == "uncertain"
                and phrase["register"]["estimated_setup"]["available"]
                and phrase["interpretation_available"]
                for phrase in document["phrases"]
            )
        )

    def test_default_register_wording_never_asks_for_manual_identification(self) -> None:
        document, _ = build_document("alan_walker_alone_demo")
        self.assertNotIn(
            "listen and review manually",
            json.dumps(document).lower(),
        )

    def test_register_schema_matches_generated_guidance(self) -> None:
        schema = json.loads(
            (
                PROJECT_ROOT
                / "docs/schemas/layered_guidance.schema.json"
            ).read_text(encoding="utf-8")
        )
        register_schema = schema["$defs"]["phrase"]["properties"]["register"]
        self.assertEqual(
            set(register_schema["required"]),
            {
                "raw_register_label",
                "raw_register_confidence",
                "raw_register_conflict",
                "raw_register_review_status",
                "estimated_setup",
            },
        )
        allowed = set(
            register_schema["properties"]["estimated_setup"]["properties"][
                "label"
            ]["enum"]
        )
        self.assertEqual(
            allowed,
            {
                "chest_voice",
                "mixed_voice",
                "head_voice",
                "falsetto",
                "head_or_falsetto_dominant",
                None,
            },
        )
        document, _ = build_document("alan_walker_alone_demo")
        for phrase in document["phrases"]:
            register = phrase["register"]
            self.assertTrue(set(register_schema["required"]).issubset(register))
            self.assertIn(register["estimated_setup"]["label"], allowed)

    def test_repeated_phrases_keep_repeat_metadata(self) -> None:
        document, _ = build_document("alan_walker_alone_demo")
        repeated = [
            phrase
            for phrase in document["phrases"]
            if phrase["repeat"]["same_core_guidance"]
        ]
        self.assertGreaterEqual(len(repeated), 1)
        self.assertTrue(
            all(
                phrase["repeat"]["repeated_from_phrase_id"]
                for phrase in repeated
            )
        )

    def test_generation_is_local_and_deterministic_in_content(self) -> None:
        first, _ = build_document("alan_walker_alone_demo")
        second, _ = build_document("alan_walker_alone_demo")
        for document in (first, second):
            document.pop("created_at_utc")
            document.pop("runtime_seconds")
            document.pop("process_memory_mb")
        self.assertEqual(first, second)
        self.assertTrue(first["generation"]["local_only"])
        self.assertFalse(first["generation"]["cloud_dependency"])

    def test_run_preserves_predictions_and_project_metadata(self) -> None:
        project_id = "alan_walker_alone_demo"
        project = PROJECT_ROOT / "data" / "projects" / project_id
        protected = [
            project / "project.json",
            project
            / "working/analysis/recommendations/"
            "technique_recommendations_stage5b1_experimental.json",
            project
            / "working/analysis/registers/"
            "register_analysis_experimental.json",
            project
            / "working/analysis/emotion/"
            "emotion_analysis_goemotions_experimental.json",
        ]
        before = [file_hash(path) for path in protected]
        output_path, report_path = run(project_id)
        self.assertTrue(output_path.exists())
        self.assertTrue(report_path.exists())
        self.assertEqual(before, [file_hash(path) for path in protected])

    def test_api_exposes_layered_guidance_separately(self) -> None:
        analysis = build_aggregate_analysis("alan_walker_alone_demo")
        self.assertTrue(
            analysis["availability"]["layered_guidance"]["available"]
        )
        self.assertTrue(analysis["phrases"])
        phrase = analysis["phrases"][0]
        self.assertIn("layered_guidance", phrase)
        self.assertIn("register", phrase["layered_guidance"])
        self.assertIn("optional_technique", phrase["layered_guidance"])


if __name__ == "__main__":
    unittest.main()
