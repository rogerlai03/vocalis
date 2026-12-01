import unittest

from app.experimental.analyze_project_registers import REGISTER_LABELS, decide_register


class RegisterDecisionTests(unittest.TestCase):
    def test_register_label_order_is_stable(self) -> None:
        self.assertEqual(REGISTER_LABELS, ("chest", "mixed", "head_or_falsetto_dominant", "uncertain"))


    def test_positive_chest_evidence_is_required(self) -> None:
        result = decide_register(0.20, 0.10, 0.10)
        self.assertEqual(result["predicted_register"], "uncertain")
        self.assertIn("uncertain", result["probabilities"])
        self.assertGreater(result["confidence"], 0.0)


    def test_strong_unconflicted_chest_is_accepted_for_review(self) -> None:
        result = decide_register(0.80, 0.10, 0.10)
        self.assertEqual(result["predicted_register"], "chest")
        self.assertTrue(result["manual_review_recommended"])


    def test_mixed_and_falsetto_decisions(self) -> None:
        mixed = decide_register(0.20, 0.70, 0.10)
        falsetto = decide_register(0.20, 0.10, 0.98)
        self.assertEqual(mixed["predicted_register"], "mixed")
        self.assertEqual(falsetto["predicted_register"], "head_or_falsetto_dominant")


    def test_conflicting_sources_are_uncertain(self) -> None:
        result = decide_register(0.80, 0.70, 0.10)
        self.assertEqual(result["predicted_register"], "uncertain")
        self.assertTrue(result["conflict_detected"])


if __name__ == "__main__":
    unittest.main()
