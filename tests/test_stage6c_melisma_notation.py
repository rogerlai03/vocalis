from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from music21 import converter

from app.melisma_notation import detect_melismas, load_config
from app.project_workflow import PROJECT_ROOT, PROJECTS_ROOT


def notes(
    pitches: list[int],
    *,
    duration: float = 0.4,
    gap: float = 0.0,
) -> list[dict[str, object]]:
    output = []
    cursor = 0.0
    for index, pitch in enumerate(pitches, start=1):
        output.append(
            {
                "note_id": f"note_{index}",
                "start_time_s": cursor,
                "end_time_s": cursor + duration,
                "pitch_midi": pitch,
                "start_beat": index - 1,
                "duration_beats": 1,
            }
        )
        cursor += duration + gap
    return output


def alignment(text: str, end_s: float, *, score: float = 0.95) -> dict[str, object]:
    return {
        "alignment_coverage": 1.0,
        "lines": [
            {
                "line_id": "line_01",
                "text": text,
                "start_s": 0.0,
                "end_s": end_s,
                "words": [
                    {
                        "word_id": "word_001",
                        "text": text.rstrip("!.,?"),
                        "start_s": 0.0,
                        "end_s": end_s,
                        "score": score,
                    }
                ],
            }
        ],
    }


class MelismaDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def test_connected_changing_pitch_gets_extender_and_slur(self) -> None:
        plan = detect_melismas(
            notes([60, 62, 64]),
            alignment("Oh!", 1.2),
            bpm=90,
            config=self.config,
        )
        candidate = plan["candidates"][0]
        self.assertTrue(candidate["extender_added"])
        self.assertTrue(candidate["slur_added"])
        self.assertEqual(plan["attachments"]["note_1"][0]["text"], "Oh!")
        self.assertEqual(plan["attachments"]["note_1"][0]["extend_state"], "start")
        self.assertEqual(plan["attachments"]["note_2"][0]["text"], "")
        self.assertEqual(plan["attachments"]["note_2"][0]["extend_state"], "continue")
        self.assertEqual(plan["attachments"]["note_3"][0]["extend_state"], "stop")

    def test_gap_rejects_group_and_prevents_slur(self) -> None:
        source = notes([60, 62], gap=0.2)
        plan = detect_melismas(
            source,
            alignment("Oh", 1.0),
            bpm=90,
            config=self.config,
        )
        candidate = plan["candidates"][0]
        self.assertFalse(candidate["extender_added"])
        self.assertFalse(candidate["slur_added"])
        self.assertIn("meaningful_inter_note_gap", candidate["rejection_reason"])

    def test_different_syllables_do_not_share_melisma(self) -> None:
        source = notes([60, 62])
        syllables = {
            "syllables": [
                {"syllable_id": "s1", "word_id": "word_001", "syllable": "rea", "start_s": 0.0, "end_s": 0.4, "syllable_index": 1, "syllable_count": 2, "score": 0.95},
                {"syllable_id": "s2", "word_id": "word_001", "syllable": "son", "start_s": 0.4, "end_s": 0.8, "syllable_index": 2, "syllable_count": 2, "score": 0.95},
            ]
        }
        plan = detect_melismas(
            source,
            alignment("Reason", 0.8),
            bpm=90,
            config=self.config,
            syllable_document=syllables,
        )
        self.assertEqual(plan["candidates"], [])
        self.assertEqual(plan["attachments"]["note_1"][0]["text"], "rea")
        self.assertEqual(plan["attachments"]["note_2"][0]["text"], "son")

    def test_one_syllable_of_multisyllabic_word_can_extend(self) -> None:
        source = notes([60, 62, 64])
        syllables = {
            "syllables": [
                {"syllable_id": "s1", "word_id": "word_001", "syllable": "rea", "start_s": 0.0, "end_s": 0.8, "score": 0.95},
                {"syllable_id": "s2", "word_id": "word_001", "syllable": "son", "start_s": 0.8, "end_s": 1.2, "score": 0.95},
            ]
        }
        plan = detect_melismas(
            source,
            alignment("Reason", 1.2),
            bpm=90,
            config=self.config,
            syllable_document=syllables,
        )
        self.assertEqual(len(plan["candidates"]), 1)
        self.assertEqual(plan["candidates"][0]["syllable"], "rea")
        self.assertTrue(plan["candidates"][0]["extender_added"])
        self.assertEqual(plan["attachments"]["note_3"][0]["text"], "son")

    def test_explicit_hyphenation_preserves_syllabic_roles_and_punctuation(self) -> None:
        source = notes([60, 62, 64, 65])
        document = alignment("For-ev-er!", 1.6)
        document["lines"][0]["words"][0]["text"] = "Forever"
        plan = detect_melismas(
            source,
            document,
            bpm=90,
            config=self.config,
        )
        placed = [
            attachment
            for items in plan["attachments"].values()
            for attachment in items
            if attachment["text"]
        ]
        self.assertEqual([item["text"] for item in placed], ["For", "ev", "er!"])
        self.assertEqual([item["syllabic"] for item in placed], ["begin", "middle", "end"])

    def test_same_pitch_sequence_gets_no_slur(self) -> None:
        plan = detect_melismas(
            notes([60, 60], duration=0.4),
            alignment("Oh", 0.8),
            bpm=90,
            config=self.config,
        )
        candidate = plan["candidates"][0]
        self.assertTrue(candidate["extender_added"])
        self.assertFalse(candidate["slur_added"])
        self.assertIn("same-pitch", " ".join(candidate["reasons"]))

    def test_strong_onset_allows_extender_but_not_slur(self) -> None:
        plan = detect_melismas(
            notes([60, 62]),
            alignment("Oh", 0.8),
            bpm=90,
            config=self.config,
            onsets=[{"time_s": 0.4, "strength": 10.0}],
        )
        candidate = plan["candidates"][0]
        self.assertTrue(candidate["extender_added"])
        self.assertFalse(candidate["slur_added"])
        self.assertIn("strong internal onset", " ".join(candidate["reasons"]))

    def test_likely_basic_pitch_fragments_are_rejected(self) -> None:
        plan = detect_melismas(
            notes([60, 60, 60], duration=0.1),
            alignment("Oh", 0.3),
            bpm=90,
            config=self.config,
        )
        candidate = plan["candidates"][0]
        self.assertFalse(candidate["extender_added"])
        self.assertIn(
            "likely_same_pitch_transcription_fragmentation",
            candidate["rejection_reason"],
        )

    def test_unresolved_multisyllabic_word_is_not_overgrouped(self) -> None:
        plan = detect_melismas(
            notes([60, 62, 64]),
            alignment("Together", 1.2),
            bpm=90,
            config=self.config,
        )
        candidate = plan["candidates"][0]
        self.assertFalse(candidate["extender_added"])
        self.assertIn(
            "syllable_timing_unavailable_for_multisyllabic_word",
            candidate["rejection_reason"],
        )


class MelismaMusicXmlIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="stage6c_", dir=PROJECTS_ROOT))
        self.project_id = self.directory.name
        analysis_dir = self.directory / "working" / "analysis"
        lyric_dir = self.directory / "working" / "lyrics"
        score_dir = self.directory / "output" / "scores"
        analysis_dir.mkdir(parents=True)
        lyric_dir.mkdir(parents=True)
        score_dir.mkdir(parents=True)
        (self.directory / "logs").mkdir()

        notes_path = analysis_dir / "notes.csv"
        source_notes = notes([60, 62, 64])
        with notes_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["note_id", "start_time_s", "end_time_s", "pitch_midi", "start_beat", "duration_beats"])
            writer.writeheader()
            writer.writerows(source_notes)
        tempo_path = analysis_dir / "tempo.json"
        tempo_path.write_text(json.dumps({"estimated_bpm": 90}), encoding="utf-8")
        key_path = analysis_dir / "key.json"
        key_path.write_text(json.dumps({"tonic": "C", "mode": "major"}), encoding="utf-8")
        corrected_path = lyric_dir / "corrected_lyrics.txt"
        corrected_path.write_text("Oh!\n", encoding="utf-8")
        alignment_path = lyric_dir / "word_alignment.json"
        alignment_path.write_text(json.dumps(alignment("Oh!", 1.2)), encoding="utf-8")

        relative = lambda path: path.relative_to(PROJECT_ROOT).as_posix()
        metadata = {
            "schema_version": 1,
            "project_id": self.project_id,
            "title": "Stage 6C fixture",
            "created_at_utc": "2026-07-20T00:00:00+00:00",
            "updated_at_utc": "2026-07-20T00:00:00+00:00",
            "settings": {},
            "stages": {"score_generation": {"status": "pending", "started_at_utc": None, "completed_at_utc": None, "error": None}},
            "outputs": {
                "quantized_notes": relative(notes_path),
                "tempo_analysis": relative(tempo_path),
                "key_analysis": relative(key_path),
                "corrected_lyrics": relative(corrected_path),
                "word_alignment": relative(alignment_path),
                "syllable_alignment": None,
                "vocal_onsets": None,
                "note_transcription": None,
                "technique_analysis": None,
            },
        }
        (self.directory / "project.json").write_text(json.dumps(metadata), encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_musicxml_extenders_slur_and_note_invariants(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "app.generate_project_score", self.project_id],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        score_path = self.directory / "output" / "scores" / "lead_vocal_annotated.musicxml"
        xml = score_path.read_text(encoding="utf-8")
        root = ET.fromstring(xml)
        self.assertEqual(len(root.findall(".//extend[@type='start']")), 1)
        self.assertEqual(len(root.findall(".//extend[@type='continue']")), 1)
        self.assertEqual(len(root.findall(".//extend[@type='stop']")), 1)
        self.assertEqual(xml.count("Oh!"), 1)
        self.assertEqual(len(root.findall(".//slur[@type='start']")), 1)
        self.assertEqual(len(root.findall(".//slur[@type='stop']")), 1)

        parsed = converter.parse(str(score_path))
        parsed_notes = list(parsed.recurse().notes)
        signature = [(item.pitch.midi, float(item.duration.quarterLength)) for item in parsed_notes]
        self.assertEqual(signature, [(60, 1.0), (62, 1.0), (64, 1.0)])
        self.assertEqual([float(item.offset) for item in parsed_notes], [0.0, 1.0, 2.0])
        self.assertEqual(len(parsed.parts[0].getElementsByClass("Measure")), 1)
        self.assertEqual(
            (self.directory / "working" / "lyrics" / "corrected_lyrics.txt").read_text(encoding="utf-8"),
            "Oh!\n",
        )

        midi_path = self.directory / "output" / "scores" / "lead_vocal_annotated.mid"
        midi_score = converter.parse(str(midi_path))
        midi_signature = [
            (item.pitch.midi, float(item.duration.quarterLength))
            for item in midi_score.recurse().notes
        ]
        self.assertEqual(midi_signature, signature)

        artifact = json.loads((self.directory / "working" / "analysis" / "notation" / "melisma_notation_v1.json").read_text(encoding="utf-8"))
        self.assertFalse(artifact["note_events_modified"])
        self.assertEqual(artifact["summary"]["extender_count"], 1)
        self.assertEqual(artifact["summary"]["slur_count"], 1)


if __name__ == "__main__":
    unittest.main()
