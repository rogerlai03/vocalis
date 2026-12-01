import unittest

from app.experimental.prepare_project_emotion_context import build_context_records


class EmotionContextTests(unittest.TestCase):
    def test_context_includes_neighbouring_lyrics_and_empty_emotion_fields(self) -> None:
        lines = [
            {"line_id": "line_01", "text": "first line", "start_s": 0.0, "end_s": 1.0},
            {"line_id": "line_02", "text": "second line", "start_s": 1.0, "end_s": 2.0},
        ]
        notes = [
            {"start_time_s": "1.1", "end_time_s": "1.8", "pitch_midi": "60"},
        ]
        records = build_context_records(lines, notes, [], [], 2.0)
        self.assertEqual(records[1]["text_context"]["previous_phrase"], "first line")
        self.assertEqual(records[1]["musical_context"]["note_count"], 1)
        self.assertIsNone(records[1]["emotion_annotation"]["primary_emotion"])


if __name__ == "__main__":
    unittest.main()
