from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from app.analysis_provenance import (
    create_fresh_analysis_provenance,
    load_provenance,
    record_stage,
)
from app.project_job_control import release_project_job, reserve_project_job
from app.project_workflow import workflow_public_view
from app.safe_persistence import (
    PersistenceWriteError,
    atomic_write_text,
    cleanup_abandoned_temps,
)


class WindowsPersistenceReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_concurrent_provenance_transactions_preserve_all_stages(self) -> None:
        create_fresh_analysis_provenance(
            self.root,
            project_id="concurrent_demo",
            uploaded_filename="song.mp3",
            audio_sha256="a" * 64,
            created_at_utc="2026-07-22T00:00:00+00:00",
            settings={},
        )
        threads = [
            threading.Thread(
                target=record_stage,
                args=(self.root, f"stage_{index}", "completed"),
            )
            for index in range(12)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3)
        document = load_provenance(self.root)
        self.assertEqual(
            {item["stage_id"] for item in document["pipeline_stages"]},
            {f"stage_{index}" for index in range(12)},
        )

    def test_unique_same_directory_temp_names_and_closed_handle(self) -> None:
        target = self.root / "analysis_provenance.json"
        seen: list[Path] = []
        original_replace = Path.replace

        def inspect_replace(source: Path, destination: Path):
            seen.append(source)
            self.assertEqual(source.parent, destination.parent)
            # Reopening for append confirms the temporary writer is closed.
            with source.open("a", encoding="utf-8"):
                pass
            return original_replace(source, destination)

        with mock.patch.object(Path, "replace", inspect_replace):
            atomic_write_text(target, "first")
            atomic_write_text(target, "second")
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0].name, seen[1].name)
        self.assertTrue(all(name.name.startswith(".analysis_provenance.json.") for name in seen))

    def test_transient_permission_error_retries_then_succeeds(self) -> None:
        target = self.root / "state.json"
        original_replace = Path.replace
        attempts = 0

        def flaky_replace(source: Path, destination: Path):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise PermissionError("simulated Windows sharing violation")
            return original_replace(source, destination)

        with mock.patch.object(Path, "replace", flaky_replace), mock.patch(
            "app.safe_persistence.time.sleep"
        ):
            atomic_write_text(target, '{"saved":true}\n')
        self.assertEqual(attempts, 3)
        self.assertTrue(json.loads(target.read_text(encoding="utf-8"))["saved"])

    def test_persistent_permission_error_preserves_valid_target(self) -> None:
        target = self.root / "analysis_provenance.json"
        target.write_text('{"valid":true}\n', encoding="utf-8")
        with mock.patch.object(
            Path,
            "replace",
            side_effect=PermissionError("locked"),
        ), mock.patch("app.safe_persistence.time.sleep"):
            with self.assertRaises(PersistenceWriteError):
                atomic_write_text(target, '{"valid":false}\n')
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"valid": True})
        self.assertEqual(list(self.root.glob(".analysis_provenance.json.*.tmp")), [])

    def test_abandoned_temp_cleanup_is_target_scoped(self) -> None:
        target = self.root / "analysis_provenance.json"
        abandoned = self.root / ".analysis_provenance.json.old.tmp"
        unrelated = self.root / ".pipeline_status.json.old.tmp"
        abandoned.write_text("old", encoding="utf-8")
        unrelated.write_text("keep", encoding="utf-8")
        old = time.time() - 7200
        os.utime(abandoned, (old, old))
        os.utime(unrelated, (old, old))
        self.assertEqual(cleanup_abandoned_temps(target), 1)
        self.assertFalse(abandoned.exists())
        self.assertTrue(unrelated.exists())

    def test_duplicate_project_processing_reservation_is_rejected(self) -> None:
        first = reserve_project_job(self.root, "initial")
        self.assertIsNotNone(first)
        self.assertIsNone(reserve_project_job(self.root, "initial"))
        release_project_job(self.root, first)
        second = reserve_project_job(self.root, "initial")
        self.assertIsNotNone(second)
        release_project_job(self.root, second)

    def test_public_failure_removes_raw_path_and_exception(self) -> None:
        state = {
            "schema_version": 1,
            "project_id": "demo",
            "state": "failed",
            "current_stage": None,
            "failed_stage": "project_persistence",
            "error_message": (
                "PermissionError: C:\\Users\\grey\\song\\analysis_provenance.json.tmp"
            ),
            "lyric_review": {"status": "review_required"},
            "core_processing": {"stages": {}, "status": "failed"},
            "experimental_analysis": {"stages": {}, "status": "not_started"},
            "completed_stages": [],
        }
        view = workflow_public_view(state)
        self.assertEqual(view["failure_category"], "Saving project progress")
        self.assertNotIn("PermissionError", view["error"])
        self.assertNotIn("C:\\", view["error"])
        self.assertNotIn(".tmp", view["error"])
        self.assertLess(view["progress"], 100)


if __name__ == "__main__":
    unittest.main()
