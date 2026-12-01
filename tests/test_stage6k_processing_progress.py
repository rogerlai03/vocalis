from __future__ import annotations

import unittest

from app.project_workflow import workflow_public_view


class ProcessingProgressWorkflowViewTests(unittest.TestCase):
    def test_guidance_ready_is_terminal_even_with_optional_legacy_stage(self) -> None:
        state = {
            "schema_version": 1,
            "project_id": "legacy_ready",
            "state": "guidance_ready",
            "current_stage": None,
            "completed_stages": ["lyrics_alignment", "score_generation"],
            "failed_stage": None,
            "created_at_utc": "2026-07-21T10:00:00+00:00",
            "updated_at_utc": "2026-07-21T10:05:00+00:00",
            "lyric_review": {"status": "confirmed"},
            "core_processing": {
                "status": "completed",
                "stages": {"ingestion": {"status": "completed"}},
            },
            "experimental_analysis": {
                "status": "completed",
                "stages": {
                    "lyrics_alignment": {"status": "completed"},
                    "vocal_dynamics_v1": {
                        "status": "pending",
                        "output_available": False,
                    },
                    "score_generation": {"status": "completed"},
                },
            },
        }
        self.assertEqual(workflow_public_view(state)["progress"], 100)

    def test_public_view_exposes_real_stage_timestamps(self) -> None:
        state = {
            "schema_version": 1,
            "project_id": "progress_demo",
            "state": "core_processing",
            "current_stage": "ingestion",
            "completed_stages": ["project_created"],
            "failed_stage": None,
            "error_message": None,
            "created_at_utc": "2026-07-21T10:00:00+00:00",
            "updated_at_utc": "2026-07-21T10:00:02+00:00",
            "lyric_review": {"status": "review_required"},
            "core_processing": {
                "status": "running",
                "stages": {
                    "project_created": {
                        "status": "completed",
                        "started_at_utc": "2026-07-21T10:00:00+00:00",
                        "completed_at_utc": "2026-07-21T10:00:00+00:00",
                        "error": None,
                        "output_available": True,
                    },
                    "ingestion": {
                        "status": "running",
                        "started_at_utc": "2026-07-21T10:00:01+00:00",
                        "completed_at_utc": None,
                        "error": None,
                        "output_available": False,
                    },
                },
            },
            "experimental_analysis": {
                "status": "not_started",
                "stages": {},
            },
        }
        view = workflow_public_view(state)
        self.assertEqual(
            view["created_at_utc"], "2026-07-21T10:00:00+00:00"
        )
        ingestion = next(
            stage for stage in view["stages"] if stage["id"] == "ingestion"
        )
        self.assertEqual(
            ingestion["started_at_utc"], "2026-07-21T10:00:01+00:00"
        )
        self.assertIsNone(ingestion["completed_at_utc"])
        self.assertNotIn("model_or_configuration", ingestion)

    def test_failed_workflow_never_reports_full_completion(self) -> None:
        state = {
            "schema_version": 1,
            "project_id": "failed_demo",
            "state": "failed",
            "current_stage": None,
            "completed_stages": [],
            "failed_stage": "vocal_separation",
            "error_message": "Separation stopped.",
            "created_at_utc": "2026-07-21T10:00:00+00:00",
            "updated_at_utc": "2026-07-21T10:01:00+00:00",
            "lyric_review": {"status": "review_required"},
            "core_processing": {
                "status": "failed",
                "stages": {
                    "vocal_separation": {
                        "status": "failed",
                        "started_at_utc": "2026-07-21T10:00:10+00:00",
                        "completed_at_utc": "2026-07-21T10:01:00+00:00",
                        "error": "Separation stopped.",
                        "output_available": False,
                    }
                },
            },
            "experimental_analysis": {"status": "not_started", "stages": {}},
        }
        view = workflow_public_view(state)
        self.assertEqual(view["failed_stage"], "vocal_separation")
        self.assertLess(view["progress"], 100)


if __name__ == "__main__":
    unittest.main()
