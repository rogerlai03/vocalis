from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.manual_guidance import (
    delete_annotation,
    load_manual_guidance,
    save_annotation,
)
from app.project_api_data import _apply_manual_guidance


class Stage6LManualGuidanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name) / "project_a"
        lyric_dir = self.directory / "working" / "lyrics"
        lyric_dir.mkdir(parents=True)
        (lyric_dir / "word_alignment.json").write_text(
            json.dumps(
                {
                    "lines": [
                        {
                            "line_id": "line_01",
                            "text": "Sing this softly now",
                            "start_s": 1.0,
                            "end_s": 3.0,
                            "words": [
                                {"word_id": "w1", "text": "Sing", "start_s": 1.0, "end_s": 1.3},
                                {"word_id": "w2", "text": "this", "start_s": 1.3, "end_s": 1.6},
                                {"word_id": "w3", "text": "softly", "start_s": 1.6, "end_s": 2.2},
                                {"word_id": "w4", "text": "now", "start_s": 2.2, "end_s": 3.0},
                            ],
                        },
                        {"line_id": "line_02", "text": "Next line", "words": []},
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.project_patch = mock.patch(
            "app.manual_guidance.project_directory",
            return_value=self.directory,
        )
        self.project_patch.start()

    def tearDown(self) -> None:
        self.project_patch.stop()
        self.temporary.cleanup()

    def payload(self, **changes):
        payload = {
            "target_type": "span",
            "phrase_id": "line_01",
            "word_ids": ["w2", "w3"],
            "original_ai_annotation_reference": None,
            "manual_technique": "Breathy tone",
            "manual_register": "Head voice",
            "short_label": "Teacher note",
            "manual_description": "Keep my exact wording — do not rewrite it.",
            "hidden": False,
        }
        payload.update(changes)
        return payload

    def test_create_persists_exact_fields_and_survives_reload(self) -> None:
        annotation = save_annotation("project_a", self.payload())
        reloaded = load_manual_guidance("project_a")["annotations"][0]
        self.assertEqual(reloaded["annotation_id"], annotation["annotation_id"])
        self.assertEqual(reloaded["word_ids"], ["w2", "w3"])
        self.assertEqual(reloaded["manual_register"], "Head voice")
        self.assertEqual(reloaded["manual_description"], "Keep my exact wording — do not rewrite it.")

    def test_disconnected_and_cross_phrase_targets_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "connected"):
            save_annotation("project_a", self.payload(word_ids=["w1", "w3"]))
        with self.assertRaisesRegex(ValueError, "does not belong"):
            save_annotation("project_a", self.payload(phrase_id="line_02", target_type="word", word_ids=["w1"]))

    def test_ai_override_preserves_original_and_controls_effective_display(self) -> None:
        original = [{
            "mark_id": "line_01_recommended_01",
            "kind": "recommended",
            "technique_name": "Vibrato",
            "scope": "phrase",
            "word_ids": [],
            "tooltip": {"approach": "Vibrato", "what_to_do": "AI wording", "where_to_apply": "Line", "why_it_fits": "AI reason"},
        }]
        override = save_annotation(
            "project_a",
            self.payload(
                target_type="phrase",
                word_ids=[],
                original_ai_annotation_reference="line_01_recommended_01",
                manual_technique="Straight tone",
            ),
            known_ai_mark_ids={"line_01_recommended_01"},
        )
        words = [{"word_id": item, "text": item} for item in ["w1", "w2", "w3", "w4"]]
        effective, applied, remapping = _apply_manual_guidance("line_01", words, original, [override])
        self.assertEqual(original[0]["technique_name"], "Vibrato")
        self.assertEqual(effective[0]["technique_name"], "Straight tone")
        self.assertTrue(effective[0]["edited"])
        self.assertEqual(
            effective[0]["tooltip"]["what_to_do"],
            override["manual_description"],
        )
        self.assertEqual(applied, [override["annotation_id"]])
        self.assertEqual(remapping, [])

        hidden = save_annotation(
            "project_a",
            self.payload(
                target_type="phrase",
                word_ids=[],
                original_ai_annotation_reference="line_01_recommended_01",
                hidden=True,
            ),
            annotation_id=override["annotation_id"],
            known_ai_mark_ids={"line_01_recommended_01"},
        )
        effective, _, _ = _apply_manual_guidance("line_01", words, original, [hidden])
        self.assertEqual(effective, [])
        self.assertTrue(delete_annotation("project_a", override["annotation_id"]))
        effective, _, _ = _apply_manual_guidance("line_01", words, original, [])
        self.assertEqual(effective[0]["technique_name"], "Vibrato")

    def test_invalid_ai_reference_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not belong"):
            save_annotation(
                "project_a",
                self.payload(original_ai_annotation_reference="another_project_mark"),
                known_ai_mark_ids={"line_01_recommended_01"},
            )

    def test_phrase_word_span_and_description_only_targets(self) -> None:
        phrase = save_annotation(
            "project_a",
            self.payload(
                target_type="phrase",
                word_ids=[],
                manual_technique=None,
                manual_register="Not specified",
                short_label=None,
                manual_description="Let the whole sentence settle before breathing.",
            ),
        )
        word = save_annotation(
            "project_a",
            self.payload(target_type="word", word_ids=["w1"]),
        )
        span = save_annotation("project_a", self.payload(word_ids=["w2", "w3"]))
        self.assertEqual(phrase["target_type"], "phrase")
        self.assertEqual(word["word_ids"], ["w1"])
        self.assertEqual(span["word_ids"], ["w2", "w3"])
        self.assertEqual(
            phrase["manual_description"],
            "Let the whole sentence settle before breathing.",
        )

    def test_empty_note_returns_specific_validation_error(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Add a technique, register, or manual description",
        ):
            save_annotation(
                "project_a",
                self.payload(
                    manual_technique=None,
                    manual_register="Not specified",
                    short_label="A label alone is not guidance",
                    manual_description="",
                ),
            )

    def test_legacy_alignment_without_word_ids_gets_stable_targets(self) -> None:
        path = self.directory / "working" / "lyrics" / "word_alignment.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        for word in document["lines"][0]["words"]:
            word.pop("word_id", None)
        path.write_text(json.dumps(document), encoding="utf-8")
        annotation = save_annotation(
            "project_a",
            self.payload(target_type="word", word_ids=["line_01_word_001"]),
        )
        self.assertEqual(annotation["word_ids"], ["line_01_word_001"])


if __name__ == "__main__":
    unittest.main()
