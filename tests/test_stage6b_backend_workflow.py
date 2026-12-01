from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from app.local_api import (
    JOBS,
    JOBS_LOCK,
    VocalisHandler,
    build_project_result,
    reserve_guidance_job,
)
from http.server import ThreadingHTTPServer
from app.project_api_data import (
    build_aggregate_analysis,
    build_lyrics_payload,
    build_phrase_evidence,
)
from app.project_workflow import (
    PROJECTS_ROOT,
    atomic_write_text,
    confirm_lyrics,
    load_workflow_state,
    save_lyric_draft,
    save_workflow_state,
    validate_project_id,
)
from app.run_project_guidance import GUIDANCE_STAGES, run_guidance


class Stage6BBackendWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
        self.directory = Path(
            tempfile.mkdtemp(prefix="stage6b_test_", dir=PROJECTS_ROOT)
        )
        self.project_id = self.directory.name
        (self.directory / "working" / "lyrics").mkdir(
            parents=True, exist_ok=True
        )
        (self.directory / "working" / "analysis").mkdir(
            parents=True, exist_ok=True
        )
        (self.directory / "logs").mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": 1,
            "project_id": self.project_id,
            "title": "Stage 6B Test",
            "created_at_utc": "2026-07-16T00:00:00+00:00",
            "updated_at_utc": "2026-07-16T00:00:00+00:00",
            "source_audio": {
                "original_filename": "test.mp3",
                "stored_path": (
                    f"data/projects/{self.project_id}/input/original.mp3"
                ),
            },
            "settings": {"lyrics_language": "en"},
            "stages": {
                "lyrics_correction": {
                    "status": "pending",
                    "started_at_utc": None,
                    "completed_at_utc": None,
                    "error": None,
                }
            },
            "outputs": {},
        }
        (self.directory / "project.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    def tearDown(self) -> None:
        with JOBS_LOCK:
            JOBS.pop(self.project_id, None)
        shutil.rmtree(self.directory, ignore_errors=True)

    def write_json(self, relative: str, document: dict) -> Path:
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_legacy_corrected_file_is_not_inferred_as_confirmed(self) -> None:
        corrected = (
            self.directory
            / "working"
            / "lyrics"
            / "corrected_lyrics.txt"
        )
        corrected.write_text("Existing lyric text\n", encoding="utf-8")

        state = load_workflow_state(self.project_id)

        self.assertEqual(state["lyric_review"]["status"], "unknown")
        self.assertIsNone(
            state["lyric_review"]["confirmed_lyrics_sha256"]
        )

    def test_saving_draft_preserves_machine_and_corrected_lyrics(self) -> None:
        lyric_directory = self.directory / "working" / "lyrics"
        automatic = lyric_directory / "automatic_lyrics_draft.txt"
        corrected = lyric_directory / "corrected_lyrics.txt"
        automatic.write_text("Machine version\n", encoding="utf-8")
        corrected.write_text("Legacy version\n", encoding="utf-8")

        result = save_lyric_draft(
            self.project_id, ["Edited", "but not confirmed"]
        )

        self.assertFalse(result["confirmed"])
        self.assertEqual(
            automatic.read_text(encoding="utf-8"), "Machine version\n"
        )
        self.assertEqual(
            corrected.read_text(encoding="utf-8"), "Legacy version\n"
        )
        state = load_workflow_state(self.project_id)
        self.assertEqual(state["state"], "lyrics_draft_saved")
        self.assertEqual(state["lyric_review"]["status"], "draft_saved")

    def test_confirmation_is_explicit_and_records_hash(self) -> None:
        save_lyric_draft(self.project_id, ["One line", "Second line"])

        result = confirm_lyrics(self.project_id)
        state = load_workflow_state(self.project_id)

        self.assertTrue(result["confirmed"])
        self.assertEqual(state["lyric_review"]["status"], "confirmed")
        self.assertIsNotNone(
            state["lyric_review"]["confirmed_at_utc"]
        )
        self.assertEqual(state["state"], "awaiting_lyrics_review")
        self.assertEqual(
            (
                self.directory
                / "working"
                / "lyrics"
                / "corrected_lyrics.txt"
            ).read_text(encoding="utf-8"),
            "One line\nSecond line\n",
        )

    def test_project_and_phrase_path_validation(self) -> None:
        for value in ("../secret", "bad/path", "C:\\secret", ""):
            with self.assertRaises(ValueError):
                validate_project_id(value)
        with self.assertRaises(ValueError):
            build_phrase_evidence(self.project_id, "../line_01")

    def test_lyrics_payload_does_not_treat_legacy_text_as_confirmed(self) -> None:
        lyric_directory = self.directory / "working" / "lyrics"
        (lyric_directory / "corrected_lyrics.txt").write_text(
            "Legacy text\n", encoding="utf-8"
        )
        self.write_json(
            "working/lyrics/automatic_lyrics.json",
            {
                "model": "medium.en",
                "primary_source": "vocals",
                "primary_transcript": "Machine text",
                "source_agreement": 0.8,
                "review_required": True,
                "review_reasons": {"low_confidence_words": 1},
                "candidates": [
                    {
                        "source": "vocals",
                        "segments": [
                            {
                                "text": "Machine text",
                                "start_s": 1.0,
                                "end_s": 2.0,
                                "words": [
                                    {"text": "Machine", "probability": 0.8},
                                    {"text": "text", "probability": 0.9},
                                ],
                            }
                        ],
                    }
                ],
            },
        )

        payload = build_lyrics_payload(self.project_id)

        self.assertFalse(payload["confirmed"])
        self.assertIsNone(payload["confirmed_lyrics"])
        self.assertEqual(payload["machine_transcript"], "Machine text")
        self.assertEqual(payload["current_editable_draft"], "Legacy text")
        self.assertEqual(payload["lines"][0]["start_time_s"], 1.0)

    def prepare_current_analysis(self) -> None:
        confirm_lyrics(self.project_id, ["A hopeful line"])
        state = load_workflow_state(self.project_id)
        lyric_hash = state["lyric_review"]["confirmed_lyrics_sha256"]
        state["state"] = "guidance_ready"
        state["experimental_analysis"]["status"] = "completed"
        state["experimental_analysis"][
            "current_lyrics_sha256"
        ] = lyric_hash
        save_workflow_state(self.project_id, state)
        self.write_json(
            "working/lyrics/word_alignment.json",
            {
                "lines": [
                    {
                        "line_id": "line_01",
                        "text": "A hopeful line",
                        "start_s": 1.0,
                        "end_s": 3.0,
                        "words": [],
                    }
                ]
            },
        )
        self.write_json(
            "working/analysis/emotion/lyric_quality_gate.json",
            {
                "phrases": [
                    {
                        "phrase_id": "line_01",
                        "lyrics_source": "corrected",
                        "transcript_quality_status": "verified",
                        "transcript_quality_score": 0.9,
                        "review_reasons": [],
                    }
                ]
            },
        )
        self.write_json(
            (
                "working/analysis/emotion/"
                "emotion_analysis_goemotions_experimental.json"
            ),
            {
                "phrases": [
                    {
                        "phrase_id": "line_01",
                        "emotion_status": "final",
                        "primary_emotion": "hope",
                        "secondary_emotions": [
                            {"emotion": "tenderness", "score": 0.4}
                        ],
                        "valence": 0.7,
                        "arousal": 0.4,
                        "emotional_intensity": 0.6,
                        "confidence": 0.8,
                    }
                ]
            },
        )
        self.write_json(
            (
                "working/analysis/recommendations/"
                "technique_recommendations_stage5b1_experimental.json"
            ),
            {
                "phrases": [
                    {
                        "phrase_id": "line_01",
                        "recommendation_count": 1,
                        "recommendations": [
                            {
                                "technique_id": "delayed_vibrato",
                                "final_suitability_score": 0.8,
                            }
                        ],
                    }
                ]
            },
        )
        self.write_json(
            (
                "working/analysis/recommendations/coaching/stage5c1/"
                "coaching_cards_stage5c1_presentation.json"
            ),
            {
                "phrases": [
                    {
                        "phrase_id": "line_01",
                        "display_card": {
                            "target": "hopeful",
                            "technique": "Delayed vibrato",
                            "feeling": "Keep the hope restrained.",
                            "image": "See light through a distant window.",
                            "try": "Delay vibrato until the final sustained vowel.",
                            "why": "The delayed release supports the phrase shape.",
                            "alternative": None,
                            "compatible_addition": None,
                        },
                        "repeated_from_phrase_id": None,
                        "same_core_guidance": False,
                    }
                ]
            },
        )
        self.write_json(
            (
                "working/analysis/guidance/learner_v1/"
                "learner_guidance_v1.json"
            ),
            {
                "schema_version": 1,
                "artifact_version": "learner_guidance_v1",
                "status": "production",
                "project_id": self.project_id,
                "phrases": [
                    {
                        "phrase_id": "line_01",
                        "emotional_intention": "hopeful and open",
                        "important_words": ["hopeful"],
                        "detected_vocal_approach": {
                            "label": "no reliable technique detected",
                            "confidence": "insufficient_evidence",
                            "confidence_score": None,
                            "source": "vocal_technique_cnn",
                            "model_label": None,
                        },
                        "suggested_approach": [
                            "Keep the line connected and let the intensity rise gradually."
                        ],
                        "why_this_fits": (
                            "The word “hopeful” supports a hopeful and open delivery."
                        ),
                        "overall_confidence": "medium",
                        "confidence": {
                            "state": "medium",
                            "score": 0.7,
                            "weakest_component": "emotion",
                            "components": {"emotion": 0.8},
                        },
                        "recommendation": None,
                        "repeat": {
                            "repeated_from_phrase_id": None,
                            "same_core_guidance": False,
                            "changed_musical_context": None,
                        },
                    }
                ],
            },
        )

    def test_aggregate_analysis_maps_presentation_fields(self) -> None:
        self.prepare_current_analysis()

        result = build_aggregate_analysis(self.project_id)
        phrase = result["phrases"][0]

        self.assertTrue(result["experimental"])
        self.assertFalse(result["accuracy_validated"])
        self.assertEqual(phrase["ui_state"], "final")
        self.assertEqual(phrase["emotion"]["primary"], "hope")
        self.assertEqual(
            phrase["guidance"]["technique"], "Delayed vibrato"
        )
        self.assertEqual(
            phrase["guidance"]["try"],
            "Delay vibrato until the final sustained vowel.",
        )
        self.assertEqual(
            phrase["learner_guidance"]["emotional_intention"],
            "hopeful and open",
        )

    def test_changed_draft_blocks_stale_aggregate_results(self) -> None:
        self.prepare_current_analysis()
        save_lyric_draft(self.project_id, ["Changed lyric"])

        result = build_aggregate_analysis(self.project_id)

        self.assertFalse(result["current_for_confirmed_lyrics"])
        self.assertEqual(result["phrases"], [])
        self.assertEqual(
            result["availability"]["presentation"]["status"], "stale"
        )

    def test_coordinator_is_idempotent_for_current_outputs(self) -> None:
        confirm_lyrics(self.project_id, ["Confirmed lyric"])
        calls = []

        def fake_runner(project_id, stage):
            calls.append(stage.stage_id)
            self.write_json(
                stage.output_relative_path,
                {
                    "schema_version": 1,
                    "status": "test",
                    "project_id": project_id,
                },
            )

        first = run_guidance(
            self.project_id, stage_runner=fake_runner
        )
        second = run_guidance(
            self.project_id, stage_runner=fake_runner
        )

        self.assertEqual(
            calls, [stage.stage_id for stage in GUIDANCE_STAGES]
        )
        self.assertEqual(first["state"], "guidance_ready")
        self.assertEqual(second["state"], "guidance_ready")

    def test_failed_guidance_stage_is_identified_and_resume_skips_completed(
        self,
    ) -> None:
        confirm_lyrics(self.project_id, ["Confirmed lyric"])
        calls: list[str] = []
        failed_once = False
        failing_stage = "emotion_context"

        def resumable_runner(project_id, stage):
            nonlocal failed_once
            calls.append(stage.stage_id)
            if stage.stage_id == failing_stage and not failed_once:
                failed_once = True
                raise RuntimeError("simulated interruption")
            self.write_json(
                stage.output_relative_path,
                {
                    "schema_version": 1,
                    "status": "test",
                    "project_id": project_id,
                },
            )

        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            run_guidance(self.project_id, stage_runner=resumable_runner)
        failed = load_workflow_state(self.project_id)
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["failed_stage"], failing_stage)

        resumed = run_guidance(
            self.project_id, stage_runner=resumable_runner
        )
        self.assertEqual(resumed["state"], "guidance_ready")
        self.assertEqual(calls.count("lyrics_alignment"), 1)
        self.assertEqual(calls.count("score_generation"), 1)
        self.assertEqual(calls.count(failing_stage), 2)

    def test_learner_guidance_remains_available_without_legacy_presentation(
        self,
    ) -> None:
        self.prepare_current_analysis()
        presentation = (
            self.directory
            / "working/analysis/recommendations/coaching/stage5c1/"
            "coaching_cards_stage5c1_presentation.json"
        )
        presentation.unlink()

        result = build_aggregate_analysis(self.project_id)

        self.assertEqual(
            result["availability"]["presentation"]["status"],
            "not_run",
        )
        self.assertEqual(result["phrases"][0]["ui_state"], "final")
        self.assertEqual(
            result["availability"]["learner_guidance"]["status"],
            "available",
        )

    def test_core_note_midi_is_available_before_score_generation(self) -> None:
        note_midi = self.directory / "output/scores/vocal_notes.mid"
        note_midi.parent.mkdir(parents=True, exist_ok=True)
        note_midi.write_bytes(b"MThd")
        metadata_path = self.directory / "project.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["outputs"]["note_midi"] = note_midi.relative_to(
            PROJECTS_ROOT.parent.parent
        ).as_posix()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        result = build_project_result(self.project_id)

        self.assertFalse(result["score"]["current"])
        self.assertIn("/asset/note_midi?", result["assets"]["midi"])

    def test_local_api_exposes_status_lyrics_and_draft_save(self) -> None:
        lyric_directory = self.directory / "working" / "lyrics"
        self.write_json(
            "working/lyrics/automatic_lyrics.json",
            {
                "model": "medium.en",
                "primary_source": "vocals",
                "primary_transcript": "Machine lyric",
                "candidates": [],
            },
        )
        (lyric_directory / "automatic_lyrics_draft.txt").write_text(
            "Machine lyric\n", encoding="utf-8"
        )
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), VocalisHandler
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(
                f"{base}/projects/{self.project_id}/status"
            ) as response:
                status = json.loads(response.read())
            self.assertEqual(status["lyric_review_status"], "review_required")

            with urllib.request.urlopen(
                f"{base}/projects/{self.project_id}/lyrics"
            ) as response:
                lyrics = json.loads(response.read())
            self.assertEqual(lyrics["machine_transcript"], "Machine lyric")

            body = json.dumps(
                {
                    "language": "en",
                    "lines": ["Edited draft"],
                    "confirm": False,
                }
            ).encode("utf-8")
            request = urllib.request.Request(
                f"{base}/projects/{self.project_id}/lyrics",
                data=body,
                method="PUT",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as response:
                saved = json.loads(response.read())
            self.assertFalse(saved["confirmed"])
            self.assertEqual(
                load_workflow_state(self.project_id)["state"],
                "lyrics_draft_saved",
            )
            with self.assertRaises(urllib.error.HTTPError) as context:
                urllib.request.urlopen(
                    f"{base}/projects/{self.project_id}/score-navigation"
                )
            self.assertEqual(context.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_local_api_confirmation_is_explicit(self) -> None:
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), VocalisHandler
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        body = json.dumps(
            {
                "language": "en",
                "lines": ["Explicitly confirmed lyric"],
                "confirm": True,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            (
                f"http://127.0.0.1:{server.server_port}/projects/"
                f"{self.project_id}/lyrics"
            ),
            data=body,
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request) as response:
                result = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertTrue(result["confirmed"])
            state = load_workflow_state(self.project_id)
            self.assertEqual(
                state["lyric_review"]["status"], "confirmed"
            )
            self.assertEqual(state["state"], "awaiting_lyrics_review")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_duplicate_guidance_runs_are_rejected_atomically(self) -> None:
        self.assertTrue(reserve_guidance_job(self.project_id))
        self.assertFalse(reserve_guidance_job(self.project_id))
        with JOBS_LOCK:
            self.assertEqual(
                JOBS[self.project_id]["status"],
                "starting_guidance",
            )

    def test_atomic_state_write_retries_transient_windows_lock(self) -> None:
        target = self.directory / "working" / "retry_state.json"
        original_replace = Path.replace
        attempts = 0

        def flaky_replace(source: Path, destination: Path):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient file lock")
            return original_replace(source, destination)

        with mock.patch.object(Path, "replace", flaky_replace):
            atomic_write_text(target, '{"status":"saved"}\n')

        self.assertEqual(attempts, 2)
        self.assertEqual(
            target.read_text(encoding="utf-8"),
            '{"status":"saved"}\n',
        )


if __name__ == "__main__":
    unittest.main()
