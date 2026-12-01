from __future__ import annotations

import json
import hashlib
import shutil
import tempfile
import threading
import unittest
import urllib.request
import uuid
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from app.analysis_provenance import (
    create_fresh_analysis_provenance,
    load_provenance,
    record_lyrics_source,
    record_stage,
)
from app.local_api import (
    JOBS,
    JOBS_LOCK,
    PROJECTS_ROOT,
    PROJECT_ROOT,
    VocalisHandler,
    fresh_project_id,
    prepare_fresh_project,
)
from app.project_workflow import PROJECT_ID_PATTERN


class FreshAnalysisWorkflowTests(unittest.TestCase):
    def test_real_project_preparation_creates_new_manifest_and_provenance(
        self,
    ) -> None:
        project_id = f"stage6b_prepare_{uuid.uuid4().hex[:10]}"
        uploads = PROJECT_ROOT / "data" / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        upload_path = uploads / f"{project_id}.wav"
        with wave.open(str(upload_path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16_000)
            audio.writeframes(b"\x00\x00" * 1_600)
        digest = hashlib.sha256(upload_path.read_bytes()).hexdigest()
        directory = PROJECTS_ROOT / project_id
        try:
            prepare_fresh_project(
                project_id,
                upload_path,
                "Fresh test",
                "same.wav",
                digest,
                [],
            )
            metadata = json.loads(
                (directory / "project.json").read_text(encoding="utf-8")
            )
            workflow = json.loads(
                (directory / "working" / "pipeline_status.json").read_text(
                    encoding="utf-8"
                )
            )
            provenance = load_provenance(directory)

            self.assertTrue(metadata["settings"]["fresh_analysis"])
            self.assertEqual(workflow["state"], "core_processing")
            self.assertEqual(
                workflow["core_processing"]["stages"]["project_created"][
                    "status"
                ],
                "completed",
            )
            self.assertEqual(provenance["audio_sha256"], digest)
            self.assertFalse(provenance["previous_project_outputs_reused"])
            self.assertTrue((directory / "input" / "original.wav").exists())
        finally:
            upload_path.unlink(missing_ok=True)
            resolved = directory.resolve()
            self.assertEqual(resolved.parent, PROJECTS_ROOT.resolve())
            if directory.exists():
                shutil.rmtree(directory)

    def test_project_ids_are_unique_even_for_identical_filenames(self) -> None:
        first = fresh_project_id("same song.mp3")
        second = fresh_project_id("same song.mp3")

        self.assertNotEqual(first, second)
        self.assertRegex(first, PROJECT_ID_PATTERN)
        self.assertRegex(second, PROJECT_ID_PATTERN)
        self.assertTrue(first.startswith("same_song_"))

    def test_provenance_explicitly_forbids_previous_project_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            create_fresh_analysis_provenance(
                directory,
                project_id="fresh_demo",
                uploaded_filename="song.mp3",
                audio_sha256="a" * 64,
                created_at_utc="2026-07-19T00:00:00+00:00",
                settings={
                    "note_transcription_backend": "basic_pitch",
                    "lyrics_backend": "medium.en",
                    "technique_checkpoint": "checkpoint.pt",
                },
                duplicate_project_ids=["older_copy"],
            )
            record_stage(directory, "ingestion", "running")
            record_stage(directory, "ingestion", "completed")
            record_lyrics_source(
                directory,
                source="machine_transcript_confirmed",
                machine_generated=True,
                user_corrected=False,
                confirmed_at_utc="2026-07-19T00:01:00+00:00",
            )
            result = load_provenance(directory)

        self.assertTrue(result["fresh_analysis"])
        self.assertFalse(result["previous_project_outputs_reused"])
        self.assertFalse(result["previous_lyrics_reused"])
        self.assertFalse(result["annotation_database_used"])
        self.assertFalse(result["previous_project_data_loaded"])
        self.assertFalse(result["duplicate_audio_notice"]["results_reused"])
        self.assertEqual(result["pipeline_stages"][0]["status"], "completed")

    def test_upload_endpoint_always_requests_independent_projects(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), VocalisHandler)
        server_thread = threading.Thread(
            target=server.serve_forever, daemon=True
        )
        server_thread.start()
        captures: list[tuple] = []

        def capture_prepare(*arguments):
            captures.append(arguments)

        try:
            with (
                mock.patch(
                    "app.local_api.prepare_fresh_project",
                    side_effect=capture_prepare,
                ),
                mock.patch("app.local_api.process_project", return_value=None),
                mock.patch(
                    "app.local_api.matching_audio_projects",
                    return_value=["older_project"],
                ),
            ):
                responses = []
                for _ in range(2):
                    request = urllib.request.Request(
                        (
                            f"http://127.0.0.1:{server.server_port}/analyze"
                            "?filename=same.mp3&title=Same&fresh_analysis=true"
                        ),
                        data=b"same-audio-content",
                        method="POST",
                        headers={"Content-Type": "audio/mpeg"},
                    )
                    with urllib.request.urlopen(request) as response:
                        responses.append(json.loads(response.read()))

            self.assertNotEqual(
                responses[0]["project_id"], responses[1]["project_id"]
            )
            self.assertTrue(responses[0]["fresh_analysis"])
            self.assertFalse(responses[0]["previous_project_outputs_reused"])
            self.assertEqual(
                responses[0]["duplicate_audio_notice"][
                    "matching_previous_project_ids"
                ],
                ["older_project"],
            )
            self.assertEqual(len(captures), 2)
            self.assertNotEqual(captures[0][0], captures[1][0])
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=2)
            with JOBS_LOCK:
                for response in locals().get("responses", []):
                    JOBS.pop(response["project_id"], None)

    def test_delete_endpoint_removes_only_the_explicit_project(self) -> None:
        project_id = f"stage6b_delete_{uuid.uuid4().hex[:10]}"
        directory = PROJECTS_ROOT / project_id
        directory.mkdir(parents=True)
        (directory / "project.json").write_text("{}", encoding="utf-8")
        server = ThreadingHTTPServer(("127.0.0.1", 0), VocalisHandler)
        server_thread = threading.Thread(
            target=server.serve_forever, daemon=True
        )
        server_thread.start()
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/projects/{project_id}",
            method="DELETE",
        )
        try:
            with urllib.request.urlopen(request) as response:
                result = json.loads(response.read())
            self.assertTrue(result["deleted"])
            self.assertFalse(directory.exists())
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=2)
            if directory.exists():
                shutil.rmtree(directory)


if __name__ == "__main__":
    unittest.main()
