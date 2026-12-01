from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from app.experimental.generate_project_coaching_cards import (
    CONFIG_PATH,
    condense_phrase,
    generate_document,
    run,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def recommendation(
    technique_id: str = "vibrato",
    name: str = "Vibrato",
    rank: int = 1,
    relationship: str = "primary",
    target_type: str = "word",
    target: str = "love",
) -> dict:
    return {
        "project_id": "test_project",
        "phrase_id": "line_01",
        "technique_id": technique_id,
        "user_facing_technique_name": name,
        "rank": rank,
        "relationship": relationship,
        "alternative_to": "vibrato" if relationship == "alternative" else None,
        "can_combine": relationship == "compatible",
        "combination_reason": (
            "Apply simultaneously while keeping the onset gentle."
            if relationship == "compatible"
            else None
        ),
        "final_suitability_score": 0.81,
        "target_type": target_type,
        "target": target,
        "target_start_time_s": 2.0,
        "target_end_time_s": 3.0,
        "emotion_evidence": {
            "primary_emotion": "tenderness",
            "secondary_emotions": [{"emotion": "hope", "score": 0.4}],
            "normalized_emotion_scores": {"tenderness": 0.72, "hope": 0.4},
            "valence": 0.7,
            "arousal": 0.4,
            "emotional_intensity": 0.65,
            "emotion_confidence": 0.72,
        },
        "salient_word_evidence": [{"word": "love", "word_index": 2, "salience_score": 0.2}],
        "semantic_evidence": {
            "matched_semantic_cues": {"vulnerability": ["love"]},
            "salient_words": ["love"],
        },
        "musical_evidence": {
            "tempo_bpm": 80.0,
            "phrase_duration_s": 2.5,
            "note_coverage_ratio": 0.9,
            "maximum_note_duration_s": 1.0,
            "pitch_range_semitones": 4,
            "requirement": "sustained_note",
        },
        "provisional": False,
    }


def phrase(lyrics: str = "I still love you", recommendations: list[dict] | None = None) -> dict:
    recs = recommendations if recommendations is not None else [recommendation()]
    return {
        "project_id": "test_project",
        "phrase_id": "line_01",
        "lyrics": lyrics,
        "transcript_quality_status": "verified",
        "emotion_status": "final",
        "recommendation_allowed": True,
        "provisional": False,
        "recommendation_count": len(recs),
        "recommendations": recs,
    }


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Stage5CCoachingCardTests(unittest.TestCase):
    def test_compact_limits_and_possibility_framing(self) -> None:
        cards, _ = condense_phrase("test_project", phrase(), CONFIG)
        card = cards[0]
        self.assertLessEqual(len(card["feeling"].split()), 15)
        self.assertLessEqual(len(card["image"].split()), 20)
        self.assertLessEqual(len(card["try"].split()), 25)
        self.assertLessEqual(len(card["why"].split()), 25)
        self.assertTrue(card["feeling"].startswith("This can feel like"))
        self.assertTrue(card["image"].startswith("One possible image is"))

    def test_try_names_selected_technique_and_target(self) -> None:
        cards, _ = condense_phrase("test_project", phrase(), CONFIG)
        instruction = cards[0]["try"].lower()
        self.assertIn("vibrato", instruction)
        self.assertIn("love", instruction)

    def test_why_contains_emotional_and_musical_evidence(self) -> None:
        cards, _ = condense_phrase("test_project", phrase(), CONFIG)
        why = cards[0]["why"].lower()
        self.assertIn("tender", why)
        self.assertIn("1.00-second", why)

    def test_no_unselected_technique_appears(self) -> None:
        recs = [recommendation()]
        cards, _ = condense_phrase("test_project", phrase(recommendations=recs), CONFIG)
        visible = {cards[0]["technique_id"]}
        self.assertLessEqual(visible, {item["technique_id"] for item in recs})
        self.assertNotIn("belt", json.dumps(cards).lower())

    def test_blocked_and_unusable_phrases_have_no_card(self) -> None:
        blocked = phrase()
        blocked["emotion_status"] = "blocked"
        unusable = phrase()
        unusable["transcript_quality_status"] = "unusable"
        self.assertEqual(condense_phrase("test_project", blocked, CONFIG)[0], [])
        self.assertEqual(condense_phrase("test_project", unusable, CONFIG)[0], [])

    def test_weak_nonlexical_phrase_is_suppressed(self) -> None:
        rec = recommendation(target_type="phrase", target="Oh")
        rec["final_suitability_score"] = 0.7
        rec["musical_evidence"]["phrase_duration_s"] = 0.2
        rec["musical_evidence"]["note_coverage_ratio"] = 0.1
        cards, diagnostic = condense_phrase("test_project", phrase("Oh", [rec]), CONFIG)
        self.assertEqual(cards, [])
        self.assertEqual(diagnostic["suppression_reason"], "weak_nonlexical_phrase")

    def test_alternative_is_not_simultaneous(self) -> None:
        recs = [
            recommendation(),
            recommendation("straight_tone", "Straight tone", 2, "alternative"),
        ]
        cards, _ = condense_phrase("test_project", phrase(recommendations=recs), CONFIG)
        self.assertIn("not simultaneously", cards[0]["alternative"]["combination_instruction"])

    def test_compatible_addition_explains_combination(self) -> None:
        recs = [
            recommendation(),
            recommendation("breathy_tone", "Breathy tone", 2, "compatible"),
        ]
        cards, _ = condense_phrase("test_project", phrase(recommendations=recs), CONFIG)
        addition = cards[0]["compatible_addition"]
        self.assertIn(addition["combination_mode"], {"sequential", "simultaneous"})
        self.assertIn("Combine", addition["combination_instruction"])

    def test_repetitive_recommendations_are_condensed_to_two_visible(self) -> None:
        recs = [
            recommendation(),
            recommendation("breathy_tone", "Breathy tone", 2, "compatible"),
            recommendation("straight_tone", "Straight tone", 3, "alternative"),
        ]
        cards, diagnostic = condense_phrase("test_project", phrase(recommendations=recs), CONFIG)
        self.assertEqual(len(cards), 1)
        self.assertEqual(diagnostic["visible_technique_count"], 2)
        self.assertTrue(diagnostic["condensed"])
        self.assertEqual(diagnostic["source_recommendation_count"], 3)

    def test_generation_is_deterministic_except_metadata(self) -> None:
        source = {"project_id": "test_project", "phrases": [phrase()]}
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.json"
            source_path.write_text(json.dumps(source), encoding="utf-8")
            first = generate_document(source, source_path, CONFIG)
            second = generate_document(source, source_path, CONFIG)
        for document in (first, second):
            document.pop("created_at_utc")
            document.pop("runtime_seconds")
        self.assertEqual(first, second)

    def test_existing_project_generation_preserves_production_files(self) -> None:
        project_id = "alan_walker_alone_demo"
        project_json = PROJECT_ROOT / "data" / "projects" / project_id / "project.json"
        source = (
            project_json.parent
            / "working"
            / "analysis"
            / "recommendations"
            / "technique_recommendations_stage5b1_experimental.json"
        )
        if not project_json.exists() or not source.exists():
            self.skipTest("Required integration project is not present.")
        before = (file_hash(project_json), file_hash(source))
        with tempfile.TemporaryDirectory() as directory:
            run(project_id, Path(directory) / "coaching.json")
        self.assertEqual(before, (file_hash(project_json), file_hash(source)))


if __name__ == "__main__":
    unittest.main()
