import ast
from pathlib import Path
import unittest

from app.experimental.analyze_project_emotions import (
    choose_labels,
    derive_vad,
    normalize_scores,
    salient_words,
)
from app.experimental.prepare_project_emotion_context import build_context_records


class _Tokenizer:
    mask_token = "<mask>"


class _MaskingModel:
    tokenizer = _Tokenizer()

    def predict(self, texts):
        return [{"sadness": 0.35}, {"sadness": 0.70}][: len(texts)]


class ExperimentalEmotionTests(unittest.TestCase):
    def test_normalized_mapping_and_multilabel_output(self) -> None:
        normalized = normalize_scores({"love": 0.8, "sadness": 0.6})
        self.assertGreater(normalized["tenderness"], 0.7)
        self.assertGreater(normalized["sadness"], 0.5)
        decision = choose_labels(normalized)
        self.assertIsInstance(decision["secondary_emotions"], list)
        self.assertGreaterEqual(len(decision["secondary_emotions"]), 1)

    def test_uncertain_output(self) -> None:
        decision = choose_labels(normalize_scores({"neutral": 0.8, "joy": 0.1}))
        self.assertEqual(decision["primary_emotion"], "ambiguous")
        self.assertEqual(decision["uncertainty_status"], "uncertain_or_ambiguous")

    def test_vad_bounds(self) -> None:
        for value in derive_vad({"anger": 0.9, "joy": 0.2}):
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_phrase_and_word_alignment_are_preserved(self) -> None:
        line = {
            "line_id": "line_01", "text": "I miss you", "start_s": 1.0, "end_s": 2.0,
            "words": [{"text": "miss", "start_s": 1.2, "end_s": 1.5, "score": 0.9, "match_status": "aligned"}],
        }
        record = build_context_records([line], [], [], [], 3.0)[0]
        self.assertEqual(record["phrase_id"], "line_01")
        self.assertEqual(record["aligned_words"][0]["start_time_s"], 1.2)
        self.assertEqual(record["phrase_duration_s"], 1.0)

    def test_salient_word_output_preserves_timing(self) -> None:
        record = {
            "lyrics": "miss you",
            "aligned_words": [
                {"word": "miss", "word_index": 0, "start_time_s": 1.0, "end_time_s": 1.2},
                {"word": "you", "word_index": 1, "start_time_s": 1.2, "end_time_s": 1.5},
            ],
            "text_context": {"previous_phrase": None, "current_phrase": "miss you", "next_phrase": None},
            "song_context": {"normalized_song_position": 0.5},
        }
        evidence = salient_words(_MaskingModel(), record, {"sadness": 0.8}, "sadness")
        self.assertEqual(evidence[0]["word"], "miss")
        self.assertEqual(evidence[0]["start_time_s"], 1.0)

    def test_module_has_no_cloud_imports(self) -> None:
        source_path = Path(__file__).parents[1] / "app" / "experimental" / "analyze_project_emotions.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        modules = {
            node.names[0].name.split(".")[0] if isinstance(node, ast.Import) else node.module.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "module", "") is not None
        }
        self.assertTrue({"google", "azure", "boto3", "openai"}.isdisjoint(modules))


if __name__ == "__main__":
    unittest.main()
