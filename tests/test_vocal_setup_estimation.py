from __future__ import annotations

import copy
import unittest

from app.experimental.estimate_vocal_setup import (
    SETUP_LABELS,
    build_vocal_setup_estimates,
    estimate_phrase_setup,
    phrase_note_evidence,
)


def notes(
    *, position: float = 0.5, coverage: float = 0.8
) -> dict[str, float | int]:
    return {
        "note_count": 3,
        "voiced_coverage": coverage,
        "mean_pitch_midi": 64.0,
        "song_relative_pitch_position": position,
    }


def technique(
    mixed: float,
    falsetto: float,
    **extra: object,
) -> dict[str, object]:
    return {
        "status": "confident",
        "probabilities": {
            "mixed_voice": mixed,
            "falsetto": falsetto,
        },
        **extra,
    }


RANGE = {
    "method": "test_song_relative_range",
    "low_midi": 52.0,
    "high_midi": 72.0,
    "note_count": 20,
}


class VocalSetupEstimationTests(unittest.TestCase):
    def test_supported_user_facing_categories_are_stable(self) -> None:
        self.assertEqual(
            SETUP_LABELS,
            (
                "chest_voice",
                "mixed_voice",
                "head_voice",
                "falsetto",
                "head_or_falsetto_dominant",
            ),
        )

    def test_raw_uncertainty_is_preserved_separately(self) -> None:
        raw = {
            "predicted_register": "uncertain",
            "confidence": 0.71,
            "conflict_detected": False,
            "manual_review_recommended": True,
            "probabilities": {
                "chest": 0.2,
                "mixed": 0.4,
                "head_or_falsetto_dominant": 0.1,
            },
        }
        result = estimate_phrase_setup(
            raw, technique(0.55, 0.1), notes(), RANGE
        )
        self.assertEqual(result["raw_register_label"], "uncertain")
        self.assertEqual(result["raw_register_confidence"], 0.71)
        self.assertEqual(
            result["estimated_setup"]["label"], "mixed_voice"
        )

    def test_emotion_and_selected_technique_cannot_determine_register(self) -> None:
        base = technique(0.52, 0.2)
        decorated = copy.deepcopy(base)
        decorated.update(
            {
                "emotion": {"primary": "joy"},
                "display_technique": {"label": "falsetto"},
                "selected_technique": "belt",
            }
        )
        first = estimate_phrase_setup(None, base, notes(), RANGE)
        second = estimate_phrase_setup(None, decorated, notes(), RANGE)
        self.assertEqual(first, second)

    def test_relative_range_not_absolute_midi_drives_pitch_support(self) -> None:
        line = {"start_s": 0.0, "end_s": 1.0}
        low_song = phrase_note_evidence(
            line,
            [{"start_time_s": 0.0, "end_time_s": 0.8, "pitch_midi": 60}],
            {"low_midi": 50, "high_midi": 70},
        )
        high_song = phrase_note_evidence(
            line,
            [{"start_time_s": 0.0, "end_time_s": 0.8, "pitch_midi": 75}],
            {"low_midi": 65, "high_midi": 85},
        )
        self.assertEqual(
            low_song["song_relative_pitch_position"],
            high_song["song_relative_pitch_position"],
        )
        first = estimate_phrase_setup(None, technique(0.55, 0.2), low_song, RANGE)
        second = estimate_phrase_setup(None, technique(0.55, 0.2), high_song, RANGE)
        self.assertEqual(
            first["estimated_setup"]["confidence_score"],
            second["estimated_setup"]["confidence_score"],
        )

    def test_weak_but_usable_evidence_is_labelled_low_confidence(self) -> None:
        result = estimate_phrase_setup(
            None, technique(0.28, 0.2), notes(), RANGE
        )["estimated_setup"]
        self.assertTrue(result["available"])
        self.assertEqual(result["confidence"], "low")
        self.assertTrue(result["user_facing_name"].startswith("Likely "))

    def test_insufficient_voiced_audio_remains_unavailable(self) -> None:
        result = estimate_phrase_setup(
            None, technique(0.8, 0.1), notes(coverage=0.05), RANGE
        )["estimated_setup"]
        self.assertFalse(result["available"])
        self.assertIsNone(result["label"])
        self.assertEqual(result["user_facing_name"], "Vocal setup unavailable")

    def test_head_voice_and_falsetto_are_separate_when_supported(self) -> None:
        head = technique(0.1, 0.15)
        head["probabilities"]["head_voice"] = 0.88
        falsetto = technique(0.1, 0.86)
        self.assertEqual(
            estimate_phrase_setup(None, head, notes(position=0.8), RANGE)[
                "estimated_setup"
            ]["label"],
            "head_voice",
        )
        self.assertEqual(
            estimate_phrase_setup(
                None, falsetto, notes(position=0.8), RANGE
            )["estimated_setup"]["label"],
            "falsetto",
        )

    def test_combined_upper_label_is_used_when_distinction_is_weak(self) -> None:
        ambiguous = technique(0.1, 0.55)
        ambiguous["probabilities"]["head_voice"] = 0.50
        result = estimate_phrase_setup(
            None, ambiguous, notes(position=0.8), RANGE
        )["estimated_setup"]
        self.assertEqual(result["label"], "head_or_falsetto_dominant")
        self.assertTrue(
            any(
                "cannot reliably distinguish" in limitation
                for limitation in result["distinction_limitations"]
            )
        )

    def test_chest_is_never_inferred_without_chest_evidence(self) -> None:
        result = estimate_phrase_setup(
            None, technique(0.10, 0.09), notes(position=0.0), RANGE
        )["estimated_setup"]
        self.assertNotEqual(result["label"], "chest_voice")

    def test_results_are_deterministic(self) -> None:
        lines = [
            {"line_id": "line_01", "start_s": 0.0, "end_s": 1.0},
            {"line_id": "line_02", "start_s": 1.2, "end_s": 2.2},
        ]
        techniques = [
            {
                "phrase_id": "source_a",
                "start_time_s": 0.0,
                "end_time_s": 1.0,
                **technique(0.55, 0.2),
            },
            {
                "phrase_id": "source_b",
                "start_time_s": 1.2,
                "end_time_s": 2.2,
                **technique(0.52, 0.2),
            },
        ]
        note_rows = [
            {"start_time_s": 0.0, "end_time_s": 0.8, "pitch_midi": 60},
            {"start_time_s": 1.2, "end_time_s": 2.0, "pitch_midi": 72},
        ]
        self.assertEqual(
            build_vocal_setup_estimates(lines, [], techniques, note_rows),
            build_vocal_setup_estimates(lines, [], techniques, note_rows),
        )


if __name__ == "__main__":
    unittest.main()
