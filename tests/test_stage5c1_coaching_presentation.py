from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
import unittest

from app.experimental.polish_project_coaching_cards import (
    CONFIG_PATH,
    TAXONOMY_PATH,
    alternative_instruction,
    combination_instruction,
    context_changed,
    enforce_word_limit,
    generate,
    midi_to_note_name,
    mutually_compatible,
    primary_display_card,
    readable_target,
    run,
    taxonomy_index,
    user_facing_strings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
TAXONOMY = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
TECHNIQUES = taxonomy_index(TAXONOMY)
PROJECT_IDS = (
    "alan_walker_alone_demo",
    "bruno_mars_talking_to_the_moon_official_lyric_video_144222",
    "can_t_help_falling_in_love_elvis_presley_boyce_avenue_acoust_144045",
)


def recommendation(
    technique_id: str = "vibrato",
    technique_name: str = "Vibrato",
    rank: int = 1,
    target_type: str = "note",
    target: str = "MIDI 50",
) -> dict:
    return {
        "technique_id": technique_id,
        "user_facing_technique_name": technique_name,
        "rank": rank,
        "final_suitability_score": 0.82,
        "relationship": "primary",
        "target_type": target_type,
        "target": target,
        "target_note_id": "note_0042",
        "target_start_time_s": 2.0,
        "target_end_time_s": 3.0,
        "emotion_evidence": {
            "primary_emotion": "tenderness",
            "secondary_emotions": [],
        },
        "semantic_evidence": {
            "matched_semantic_cues": {"vulnerability": ["help"]}
        },
        "salient_word_evidence": [
            {"word": "help", "word_index": 2, "salience_score": 0.2}
        ],
        "musical_evidence": {
            "phrase_duration_s": 2.5,
            "maximum_note_duration_s": 1.0,
            "pitch_range_semitones": 4,
        },
    }


def emotion_phrase(with_overlap: bool = True) -> dict:
    return {
        "phrase_id": "line_01",
        "lyrics": "If I cannot help",
        "contextual_input": {
            "previous_phrase": "Would it be wrong?",
            "next_phrase": "Falling in love",
        },
        "aligned_words": (
            [
                {
                    "word": "help",
                    "word_index": 3,
                    "start_time_s": 1.9,
                    "end_time_s": 3.1,
                    "alignment_score": 0.9,
                }
            ]
            if with_overlap
            else []
        ),
    }


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Stage5C1PresentationTests(unittest.TestCase):
    def test_note_name_uses_readable_notation(self) -> None:
        self.assertEqual(midi_to_note_name(50), "D3")
        self.assertEqual(midi_to_note_name(68), "G♯4")

    def test_aligned_word_replaces_raw_midi_target(self) -> None:
        target = readable_target(recommendation(), emotion_phrase())
        self.assertEqual(target["label"], "help")
        self.assertEqual(target["source"], "overlapping_aligned_word")

    def test_note_name_is_fallback_without_aligned_word(self) -> None:
        target = readable_target(recommendation(), emotion_phrase(False))
        self.assertEqual(target["label"], "D3")
        self.assertNotIn("MIDI", target["spoken_label"])

    def test_primary_display_has_no_raw_midi_or_internal_id(self) -> None:
        phrase = {**emotion_phrase(), "base_card": {}}
        display = primary_display_card(
            phrase, recommendation(), emotion_phrase(), CONFIG, False
        )
        joined = " ".join(user_facing_strings(display))
        self.assertNotRegex(joined, r"\bMIDI\s*\d+")
        self.assertNotRegex(joined, r"\b(?:note|line|phrase)_\d+\b")
        self.assertNotIn("observed_probability", joined)
        self.assertIn("help", display["try"])
        self.assertIn("Vibrato", display["try"])

    def test_word_limits_remain_enforced(self) -> None:
        display = primary_display_card(
            {**emotion_phrase(), "base_card": {}},
            recommendation(),
            emotion_phrase(),
            CONFIG,
            False,
        )
        for field, limit in CONFIG["word_limits"].items():
            self.assertLessEqual(len(display[field].split()), int(limit))

    def test_compatible_instruction_explains_combination(self) -> None:
        primary = recommendation("vibrato", "Vibrato")
        addition = recommendation("crescendo", "Crescendo", rank=2)
        target = {"spoken_label": "“love”"}
        self.assertTrue(mutually_compatible("vibrato", "crescendo", TECHNIQUES))
        instruction = combination_instruction(primary, addition, target, CONFIG)
        self.assertIn("while", instruction.lower())
        self.assertIn("vibrato", instruction.lower())
        self.assertIn("volume", instruction.lower())

    def test_alternative_instruction_is_optional(self) -> None:
        alternative = recommendation(
            "straight_tone", "Straight tone", rank=2, target_type="word", target="love"
        )
        instruction = alternative_instruction(
            alternative, {"spoken_label": "“love”"}, CONFIG
        )
        self.assertIn("option", instruction.lower())
        self.assertIn("instead", instruction.lower())

    def test_repeat_context_comparison_is_deterministic(self) -> None:
        current = recommendation()
        earlier = copy.deepcopy(current)
        self.assertFalse(context_changed(current, earlier, CONFIG))
        earlier["musical_evidence"]["phrase_duration_s"] = 10.0
        self.assertTrue(context_changed(current, earlier, CONFIG))

    def test_existing_outputs_have_one_displayed_primary_per_phrase(self) -> None:
        for project_id in PROJECT_IDS:
            document, _ = generate(project_id)
            for phrase in document["phrases"]:
                display = phrase["display_card"]
                if not display:
                    continue
                self.assertIsInstance(display["technique"], str)
                self.assertNotIsInstance(display.get("primary_cards"), list)

    def test_displayed_technique_was_selected_by_stage5b1(self) -> None:
        for project_id in PROJECT_IDS:
            document, _ = generate(project_id)
            for phrase in document["phrases"]:
                display = phrase["display_card"]
                if not display:
                    continue
                selected = {
                    item["user_facing_technique_name"]
                    for item in phrase["source_recommendations"]
                }
                self.assertIn(display["technique"], selected)
                if display.get("alternative"):
                    self.assertIn(display["alternative"]["technique"], selected)
                if display.get("compatible_addition"):
                    self.assertIn(
                        display["compatible_addition"]["technique"], selected
                    )

    def test_repeated_chorus_guidance_is_condensed(self) -> None:
        document, _ = generate("alan_walker_alone_demo")
        repeated = [
            phrase
            for phrase in document["phrases"]
            if phrase["same_core_guidance"] and phrase["display_card"]
        ]
        self.assertGreaterEqual(len(repeated), 1)
        for phrase in repeated:
            self.assertIsNotNone(phrase["repeated_from_phrase_id"])
            self.assertIn("Repeat the earlier", phrase["display_card"]["try"])

    def test_output_is_deterministic_except_runtime_metadata(self) -> None:
        first, first_report = generate("alan_walker_alone_demo")
        second, second_report = generate("alan_walker_alone_demo")
        for document in (first, second):
            document.pop("created_at_utc")
            document.pop("runtime_seconds")
        for report in (first_report, second_report):
            report.pop("created_at_utc")
        self.assertEqual(first, second)
        self.assertEqual(first_report, second_report)

    def test_run_preserves_production_and_frozen_outputs(self) -> None:
        project_id = "alan_walker_alone_demo"
        project_directory = PROJECT_ROOT / "data" / "projects" / project_id
        protected = [
            project_directory / "project.json",
            project_directory
            / "working"
            / "analysis"
            / "recommendations"
            / "technique_recommendations_stage5b1_experimental.json",
            project_directory
            / "working"
            / "analysis"
            / "recommendations"
            / "coaching"
            / "coaching_cards_stage5c_experimental.json",
        ]
        before = [hash_file(path) for path in protected]
        run(project_id)
        self.assertEqual(before, [hash_file(path) for path in protected])


if __name__ == "__main__":
    unittest.main()
