from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from music21 import converter

from app.local_api import VocalisHandler, build_project_result
from app.project_workflow import (
    PROJECT_ROOT,
    PROJECTS_ROOT,
    confirm_lyrics,
    load_workflow_state,
    mark_stage,
    save_lyric_draft,
)
from app.run_project_guidance import run_guidance


class ScoreLyricRegenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
        self.directory = Path(
            tempfile.mkdtemp(
                prefix="score_lyrics_test_",
                dir=PROJECTS_ROOT,
            )
        )
        self.project_id = self.directory.name
        self.lyrics_directory = self.directory / "working" / "lyrics"
        self.analysis_directory = self.directory / "working" / "analysis"
        self.score_directory = self.directory / "output" / "scores"
        self.lyrics_directory.mkdir(parents=True)
        self.analysis_directory.mkdir(parents=True)
        self.score_directory.mkdir(parents=True)
        (self.directory / "logs").mkdir()

        notes_path = self.analysis_directory / "quantized_notes.csv"
        with notes_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "note_id",
                    "start_time_s",
                    "end_time_s",
                    "pitch_midi",
                    "start_beat",
                    "duration_beats",
                ],
            )
            writer.writeheader()
            writer.writerows(
                [
                    {
                        "note_id": "note_1",
                        "start_time_s": 0,
                        "end_time_s": 1,
                        "pitch_midi": 60,
                        "start_beat": 0,
                        "duration_beats": 1,
                    },
                    {
                        "note_id": "note_2",
                        "start_time_s": 1,
                        "end_time_s": 2,
                        "pitch_midi": 62,
                        "start_beat": 1,
                        "duration_beats": 1,
                    },
                    {
                        "note_id": "note_3",
                        "start_time_s": 2,
                        "end_time_s": 3,
                        "pitch_midi": 64,
                        "start_beat": 2,
                        "duration_beats": 1,
                    },
                ]
            )
        tempo_path = self.analysis_directory / "tempo.json"
        tempo_path.write_text(
            json.dumps({"estimated_bpm": 90}),
            encoding="utf-8",
        )
        key_path = self.analysis_directory / "key.json"
        key_path.write_text(
            json.dumps({"tonic": "C", "mode": "major"}),
            encoding="utf-8",
        )
        corrected_path = self.lyrics_directory / "corrected_lyrics.txt"
        corrected_path.write_text(
            "Shining moon!\n",
            encoding="utf-8",
        )
        alignment_path = self.lyrics_directory / "word_alignment.json"
        self._write_alignment("moon")

        metadata = {
            "schema_version": 1,
            "project_id": self.project_id,
            "title": "Score lyric sync test",
            "created_at_utc": "2026-07-16T00:00:00+00:00",
            "updated_at_utc": "2026-07-16T00:00:00+00:00",
            "source_audio": {
                "original_filename": "test.wav",
                "stored_path": (
                    f"data/projects/{self.project_id}/input/test.wav"
                ),
            },
            "settings": {"lyrics_language": "en"},
            "stages": {
                "score_generation": {
                    "status": "pending",
                    "started_at_utc": None,
                    "completed_at_utc": None,
                    "error": None,
                }
            },
            "outputs": {
                "quantized_notes": self._relative(notes_path),
                "tempo_analysis": self._relative(tempo_path),
                "key_analysis": self._relative(key_path),
                "corrected_lyrics": self._relative(corrected_path),
                "word_alignment": self._relative(alignment_path),
                "technique_analysis": None,
                "canonical_audio": None,
                "musicxml": None,
                "midi": None,
            },
        }
        (self.directory / "project.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        load_workflow_state(self.project_id)

    def tearDown(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)

    def _relative(self, path: Path) -> str:
        return path.relative_to(PROJECT_ROOT).as_posix()

    def _write_alignment(self, final_word: str) -> None:
        alignment = {
            "schema_version": 1,
            "project_id": self.project_id,
            "alignment_coverage": 2 / 3,
            "unaligned_word_count": 1,
            "lines": [
                {
                    "line_id": "line_01",
                    "text": f"Shining {final_word}! now",
                    "start_s": 0.1,
                    "end_s": 2.9,
                    "words": [
                        {
                            "word_id": "word_001",
                            "text": "Shining",
                            "start_s": 0.1,
                            "end_s": 1.9,
                            "score": 0.9,
                        },
                        {
                            "word_id": "word_002",
                            "text": final_word,
                            "start_s": 2.1,
                            "end_s": 2.9,
                            "score": 0.9,
                        },
                        {
                            "word_id": "word_003",
                            "text": "now",
                            "start_s": None,
                            "end_s": None,
                            "score": None,
                        },
                    ],
                }
            ],
        }
        (self.lyrics_directory / "word_alignment.json").write_text(
            json.dumps(alignment, indent=2),
            encoding="utf-8",
        )

    def _generate_score(self) -> None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "app.generate_project_score",
                self.project_id,
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

    def _music_signature(self, path: Path) -> list[tuple[int, float]]:
        parsed = converter.parse(str(path))
        return [
            (item.pitch.midi, float(item.duration.quarterLength))
            for item in parsed.recurse().notes
        ]

    def test_confirmed_lyrics_regenerate_score_without_changing_notes(
        self,
    ) -> None:
        confirm_lyrics(
            self.project_id,
            ["Shining moon!"],
        )
        self._generate_score()
        initial_hash = load_workflow_state(self.project_id)[
            "lyric_review"
        ]["confirmed_lyrics_sha256"]
        mark_stage(
            self.project_id,
            "score_generation",
            "completed",
            group="experimental_analysis",
            input_lyrics_sha256=initial_hash,
            output_available=True,
        )
        musicxml_path = self.score_directory / "lead_vocal_annotated.musicxml"
        original_xml = musicxml_path.read_text(encoding="utf-8")
        original_signature = self._music_signature(musicxml_path)
        self.assertIn("moon!", original_xml)
        # "Shining" has no syllable-level timing in this regression fixture,
        # so Stage 6C conservatively avoids treating the whole multi-syllable
        # word as one melisma.
        self.assertNotIn("__VOCALIS_EXTEND_", original_xml)
        self.assertTrue(
            (
                self.directory
                / "working"
                / "analysis"
                / "notation"
                / "melisma_notation_v1.json"
            ).exists()
        )
        self.assertFalse(
            (self.score_directory / "score_navigation.json").exists()
        )
        original_project = build_project_result(self.project_id)
        original_musicxml_url = original_project["assets"]["musicxml"]

        save_lyric_draft(
            self.project_id,
            ["Shining sun! now"],
        )
        self.assertEqual(
            musicxml_path.read_text(encoding="utf-8"),
            original_xml,
        )
        self.assertEqual(
            load_workflow_state(self.project_id)[
                "experimental_analysis"
            ]["stages"]["score_generation"]["status"],
            "completed",
        )

        confirm_lyrics(
            self.project_id,
            ["Shining sun! now"],
        )
        stale_state = load_workflow_state(self.project_id)
        self.assertEqual(
            stale_state["experimental_analysis"]["stages"][
                "score_generation"
            ]["status"],
            "stale",
        )
        self.assertFalse(
            build_project_result(self.project_id)["score"]["current"]
        )
        self.assertEqual(
            build_project_result(self.project_id)["assets"]["musicxml"],
            "",
        )
        stale_metadata = json.loads(
            (self.directory / "project.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            stale_metadata["stages"]["score_generation"]["status"],
            "stale",
        )

        stages_run = []
        def stage_runner(project_id, stage) -> None:
            stages_run.append(stage.stage_id)
            output_path = self.directory / stage.output_relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if stage.stage_id == "lyrics_alignment":
                self._write_alignment("sun")
            elif stage.stage_id == "score_generation":
                self._generate_score()
            else:
                output_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "project_id": project_id,
                        }
                    ),
                    encoding="utf-8",
                )

        final_state = run_guidance(
            self.project_id,
            stage_runner=stage_runner,
        )
        updated_xml = musicxml_path.read_text(encoding="utf-8")
        self.assertEqual(final_state["state"], "guidance_ready")
        self.assertEqual(
            stages_run[:4],
            [
                "lyrics_alignment",
                "technique_analysis",
                "vocal_dynamics_v1",
                "score_generation",
            ],
        )
        self.assertIn("sun!", updated_xml)
        self.assertNotIn("moon!", updated_xml)
        self.assertEqual(
            self._music_signature(musicxml_path),
            original_signature,
        )
        current_project = build_project_result(self.project_id)
        self.assertTrue(current_project["score"]["current"])
        self.assertIn("?v=", current_project["assets"]["musicxml"])
        self.assertIn("download=1", current_project["assets"]["musicxml_download"])
        self.assertEqual(
            current_project["score"]["download_filename"],
            "score-lyric-sync-test-vocal-score.musicxml",
        )
        self.assertNotEqual(
            current_project["assets"]["musicxml"],
            original_musicxml_url,
        )
        self.assertNotIn("navigation", current_project["score"])
        self.assertTrue(current_project["assets"]["midi"])
        self.assertIn("?v=", current_project["assets"]["midi"])
        self.assertFalse(
            (self.score_directory / "score_navigation.json").exists()
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), VocalisHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            for asset_name in ("musicxml", "midi"):
                with urllib.request.urlopen(
                    f"{base}/projects/{self.project_id}/asset/{asset_name}"
                ) as response:
                    self.assertEqual(response.status, 200)
                    self.assertTrue(response.read())
            with urllib.request.urlopen(
                f"{base}/projects/{self.project_id}/asset/musicxml?download=1"
            ) as response:
                self.assertEqual(
                    response.headers.get_content_type(),
                    "application/vnd.recordare.musicxml+xml",
                )
                self.assertIn(
                    'attachment; filename="score-lyric-sync-test-vocal-score.musicxml"',
                    response.headers["Content-Disposition"],
                )
                self.assertEqual(response.read(), musicxml_path.read_bytes())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        warning_document = json.loads(
            (
                self.score_directory
                / "lyric_attachment_warnings.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(warning_document["warning_count"], 1)
        self.assertEqual(
            warning_document["warnings"][0]["word"],
            "now",
        )

        musicxml_path.unlink()
        missing_score = build_project_result(self.project_id)
        self.assertFalse(missing_score["score"]["current"])
        self.assertEqual(missing_score["assets"]["musicxml"], "")
        self.assertEqual(missing_score["assets"]["musicxml_download"], "")
        self.assertNotIn("navigation", missing_score["score"])


if __name__ == "__main__":
    unittest.main()
