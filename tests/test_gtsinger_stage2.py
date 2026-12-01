from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import wave

from app.prepare_gtsinger_manifests import (
    BASE_SPLITS,
    ENGLISH_FOLDS,
    FIELDNAMES,
    assign_without_song_leakage,
    emotion_values,
    load_rows,
    overlap_report,
    transform_item,
)
from scripts.download_gtsinger_english import (
    download_file, parse_languages, should_download_audio, valid_wav,
)


class GTSingerStage2Tests(unittest.TestCase):
    def test_required_metadata_fields_are_declared(self) -> None:
        required = {
            "singer_id", "language", "song_id", "recording_id",
            "technique_labels", "original_emotion_label",
            "normalized_emotion_label", "emotion_label_status",
            "singing_method", "pace", "vocal_range", "word_text",
            "word_start_s", "word_end_s", "word_duration_s", "phoneme",
            "phoneme_start_s", "phoneme_end_s", "phoneme_duration_s",
            "phoneme_to_word", "note_pitch", "note_duration", "audio_path",
            "source_metadata_path",
        }
        self.assertTrue(required.issubset(FIELDNAMES))

    def test_suspicious_emotion_remains_traceable(self) -> None:
        self.assertEqual(emotion_values("hsadappy"), ("hsadappy", "hsadappy", "suspicious_unknown"))

    def test_language_selection(self) -> None:
        self.assertEqual(parse_languages(["English"]), ["English"])
        self.assertEqual(parse_languages(["English,French"]), ["English", "French"])
        self.assertEqual(len(parse_languages(["all"])), 9)
        with self.assertRaises(ValueError):
            parse_languages(["Klingon"])

    def test_dry_run_and_metadata_only_never_download_audio(self) -> None:
        self.assertFalse(should_download_audio(metadata_only=False, estimate_only=False, dry_run=True))
        self.assertFalse(should_download_audio(metadata_only=True, estimate_only=False, dry_run=False))
        self.assertFalse(should_download_audio(metadata_only=False, estimate_only=True, dry_run=False))
        self.assertTrue(should_download_audio(metadata_only=False, estimate_only=False, dry_run=False))

    def test_valid_existing_audio_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(b"\0\0" * 160)
            self.assertTrue(valid_wav(path))
            self.assertEqual(download_file("unused.wav", path, valid_wav), "skipped")

    def test_missing_labels_are_masked(self) -> None:
        item = {
            "item_name": "English#S#Breathy#Song#Unknown_Group#0001",
            "language": "English", "singer": "S", "wav_fn": "English/S/a.wav",
            "txt": ["la"], "word_durs": [1.0], "ph": ["l", "a"],
            "ph_durs": [0.2, 0.8], "ph2words": [0, 0],
            "ep_pitches": [60], "ep_notedurs": [1.0], "ep_types": [0],
            "breathy_tech": [1, 1],
        }
        row = transform_item(item, Path("English/metadata.json"))
        self.assertEqual(json.loads(row["technique_labels"]), ["breathy"])
        self.assertEqual(json.loads(row["known_technique_labels"]), ["breathy"])
        self.assertIn("vibrato", json.loads(row["unknown_technique_labels"]))
        self.assertNotIn("vibrato", json.loads(row["confirmed_negative_labels"]))

    def test_base_and_folds_are_singer_and_song_independent(self) -> None:
        rows = load_rows({"English"})
        for assignments in [BASE_SPLITS, *ENGLISH_FOLDS.values()]:
            splits, _ = assign_without_song_leakage(rows, assignments)
            report = overlap_report(splits, include_hashes=False)
            self.assertTrue(report["passed"])
            for singer, split in assignments.items():
                observed = {row["singer_id"] for row in splits[split]}
                self.assertIn(singer, observed)
            test_singers = {row["singer_id"] for row in splits["test"]}
            train_singers = {row["singer_id"] for row in splits["train"]}
            self.assertFalse(test_singers & train_singers)


if __name__ == "__main__":
    unittest.main()
