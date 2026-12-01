from __future__ import annotations

import json
from pathlib import Path
import unittest

from app.experimental.recommend_project_techniques import (
    authoritative_lyrics,
    candidate_score,
    choose_target,
    file_sha256,
    phrase_eligibility,
    rank_candidates,
    recommend_project,
    requirement_score,
    transition_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(
    (PROJECT_ROOT / "app" / "config" / "recommendation_scoring.json").read_text(encoding="utf-8")
)
TAXONOMY = json.loads(
    (PROJECT_ROOT / "app" / "config" / "recommendation_techniques.json").read_text(encoding="utf-8")
)
TECHNIQUES = {item["internal_id"]: item for item in TAXONOMY["techniques"]}


def example_emotion(status: str = "final", alignment_score: float = 0.9) -> dict:
    return {
        "phrase_id": "line_01",
        "start_time_s": 1.0,
        "end_time_s": 3.5,
        "lyrics": "I will remember forever",
        "lyrics_source": "automatic",
        "emotion_status": status,
        "primary_emotion": "hope",
        "secondary_emotions": [{"emotion": "tenderness", "score": 0.4}],
        "normalized_emotion_scores": {
            "hope": 0.65,
            "tenderness": 0.4,
            "confidence": 0.25,
            "neutral_or_ambiguous": 0.1,
        },
        "confidence": 0.72,
        "valence": 0.7,
        "arousal": 0.55,
        "emotional_intensity": 0.6,
        "salient_words": [
            {
                "word": "forever",
                "word_index": 3,
                "start_time_s": 2.2,
                "end_time_s": 3.3,
                "salience_score": 0.06,
                "associated_emotion": "hope",
            }
        ],
        "aligned_words": [
            {"word": "I", "word_index": 0, "start_time_s": 1.0, "end_time_s": 1.2, "alignment_score": 0.9},
            {"word": "will", "word_index": 1, "start_time_s": 1.25, "end_time_s": 1.55, "alignment_score": 0.9},
            {"word": "remember", "word_index": 2, "start_time_s": 1.6, "end_time_s": 2.15, "alignment_score": 0.85},
            {"word": "forever", "word_index": 3, "start_time_s": 2.2, "end_time_s": 3.3, "alignment_score": alignment_score},
        ],
        "contextual_input": {"song_position": {"normalized_song_position": 0.75}},
        "preserved_non_nlp_context": {
            "technique": {"probabilities": {"vibrato": 0.7, "straight_tone": 0.4}},
            "register": {"predicted_register": "uncertain", "confidence": 0.6},
        },
    }


def example_quality(allowed: bool = True, source: str = "corrected") -> dict:
    return {
        "phrase_id": "line_01",
        "lyrics": "Corrected lyric line" if source == "corrected" else "Automatic lyric line",
        "lyrics_source": source,
        "transcript_quality_status": "verified" if allowed else "unusable",
        "transcript_quality_score": 0.92 if allowed else 0.1,
        "recommendation_allowed": allowed,
    }


def example_musical(maximum_duration: float = 1.1) -> dict:
    note = {
        "note_id": "note_1",
        "start_time_s": 2.2,
        "end_time_s": 2.2 + maximum_duration,
        "duration_s": maximum_duration,
        "pitch_midi": 69,
        "velocity": 90,
    }
    return {
        "tempo_bpm": 90.0,
        "beat_duration_s": 0.6667,
        "phrase_duration_s": 2.5,
        "note_count": 1,
        "note_coverage_ratio": min(1.0, maximum_duration / 2.5),
        "maximum_note_duration_s": maximum_duration,
        "minimum_pitch_midi": 69,
        "maximum_pitch_midi": 69,
        "mean_pitch_midi": 69.0,
        "pitch_range_semitones": 0,
        "pre_phrase_breathing_space_s": 0.4,
        "post_phrase_breathing_space_s": 0.5,
        "notes": [note],
        "meaningful_pitch_transitions": [],
    }


class Stage5BRecommendationTests(unittest.TestCase):
    def test_unusable_lyrics_receive_no_recommendations(self) -> None:
        allowed, reasons = phrase_eligibility(example_emotion(), example_quality(False))
        self.assertFalse(allowed)
        self.assertTrue(any("recommendation_allowed=false" in reason for reason in reasons))

    def test_blocked_emotion_receives_no_recommendations(self) -> None:
        allowed, reasons = phrase_eligibility(example_emotion("blocked"), example_quality(True))
        self.assertFalse(allowed)
        self.assertIn("emotion status is blocked", reasons)

    def test_provisional_emotion_is_penalized_and_marked(self) -> None:
        emotion = example_emotion("provisional")
        technique = TECHNIQUES["vibrato"]
        candidate = candidate_score(
            technique, CONFIG["technique_profiles"]["vibrato"], emotion,
            example_quality(), "I will remember forever", example_musical(), CONFIG,
        )
        self.assertTrue(candidate["provisional"])
        self.assertIn("provisional_emotion", candidate["penalties"])

    def test_corrected_lyrics_are_preferred(self) -> None:
        text, source = authoritative_lyrics(example_emotion(), example_quality(source="corrected"))
        self.assertEqual(text, "Corrected lyric line")
        self.assertEqual(source, "corrected")

    def test_duration_requirement_is_enforced(self) -> None:
        score, feasible, reasons = requirement_score(
            "long_sustained_note", 0.8, example_musical(0.3),
            example_emotion()["aligned_words"], CONFIG["thresholds"],
        )
        self.assertFalse(feasible)
        self.assertLess(score, 1.0)
        self.assertTrue(reasons)

    def test_word_target_requires_reliable_timing(self) -> None:
        emotion = example_emotion(alignment_score=0.2)
        target, _, _ = choose_target(
            TECHNIQUES["vibrato"], CONFIG["technique_profiles"]["vibrato"],
            emotion, example_quality(), example_musical(), CONFIG,
        )
        self.assertIsNotNone(target)
        self.assertNotEqual(target["target_type"], "word")

    def test_phrase_level_fallback_works(self) -> None:
        emotion = example_emotion()
        emotion["salient_words"] = []
        target, score, reasons = choose_target(
            TECHNIQUES["straight_tone"], CONFIG["technique_profiles"]["straight_tone"],
            emotion, example_quality(), example_musical(), CONFIG,
        )
        self.assertEqual(target["target_type"], "phrase")
        self.assertGreater(score, 0.0)
        self.assertFalse(reasons)

    def test_zero_recommendations_are_allowed(self) -> None:
        candidate = {"technique_id": "straight_tone", "eligible": False, "final_suitability_score": 0.1}
        self.assertEqual(rank_candidates([candidate], CONFIG), [])

    def test_rankings_are_deterministic(self) -> None:
        candidates = [
            {"technique_id": "straight_tone", "eligible": True, "final_suitability_score": 0.8,
             "rejection_reasons": [], "musical_evidence": {}, "alternative_technique_ids": []},
            {"technique_id": "breathy_tone", "eligible": True, "final_suitability_score": 0.75,
             "rejection_reasons": [], "musical_evidence": {}, "alternative_technique_ids": []},
        ]
        first = [item["technique_id"] for item in rank_candidates(json.loads(json.dumps(candidates)), CONFIG)]
        second = [item["technique_id"] for item in rank_candidates(json.loads(json.dumps(candidates)), CONFIG)]
        self.assertEqual(first, second)

    def test_all_score_components_remain_bounded(self) -> None:
        candidate = candidate_score(
            TECHNIQUES["vibrato"], CONFIG["technique_profiles"]["vibrato"],
            example_emotion(), example_quality(), "I will remember forever", example_musical(), CONFIG,
        )
        for name in (
            "final_suitability_score", "emotional_fit_score", "semantic_fit_score",
            "musical_feasibility_score", "target_feasibility_score", "evidence_quality_score",
        ):
            self.assertGreaterEqual(candidate[name], 0.0)
            self.assertLessEqual(candidate[name], 1.0)

    def test_expert_rule_only_techniques_are_identified(self) -> None:
        candidate = candidate_score(
            TECHNIQUES["delayed_vibrato"], CONFIG["technique_profiles"]["delayed_vibrato"],
            example_emotion(), example_quality(), "I will remember forever", example_musical(), CONFIG,
        )
        self.assertEqual(candidate["support_status"], "expert-rule-only")
        self.assertIn("expert_rule_only", candidate["penalties"])

    def test_belt_is_inactive(self) -> None:
        self.assertIn("belt", CONFIG["inactive_techniques"])
        self.assertNotIn("belt", CONFIG["technique_profiles"])

    def test_uncertain_register_blocks_mixed_voice(self) -> None:
        candidate = candidate_score(
            TECHNIQUES["mixed_voice"], CONFIG["technique_profiles"]["mixed_voice"],
            example_emotion(), example_quality(), "I will remember forever", example_musical(), CONFIG,
        )
        self.assertFalse(candidate["eligible"])
        self.assertEqual(candidate["technique_gate_evidence"]["reliability_status"], "blocked")
        self.assertTrue(any("uncertain" in reason for reason in candidate["rejection_reasons"]))

    def test_uncertain_register_blocks_head_or_falsetto(self) -> None:
        candidate = candidate_score(
            TECHNIQUES["head_or_falsetto_dominant"],
            CONFIG["technique_profiles"]["head_or_falsetto_dominant"],
            example_emotion(), example_quality(), "I will remember forever", example_musical(), CONFIG,
        )
        self.assertFalse(candidate["eligible"])
        self.assertEqual(candidate["technique_gate_evidence"]["reliability_status"], "blocked")

    def test_emotion_alone_cannot_create_register_recommendation(self) -> None:
        emotion = example_emotion()
        emotion["primary_emotion"] = "hope"
        emotion["normalized_emotion_scores"] = {"hope": 1.0}
        emotion["confidence"] = 1.0
        candidate = candidate_score(
            TECHNIQUES["mixed_voice"], CONFIG["technique_profiles"]["mixed_voice"],
            emotion, example_quality(), "I will rise forever", example_musical(), CONFIG,
        )
        self.assertFalse(candidate["eligible"])
        self.assertIn("register_evidence_insufficient", candidate["rejection_categories"])

    def test_unreliable_pitch_movement_blocks_controlled_glide(self) -> None:
        musical = example_musical()
        musical["meaningful_pitch_transitions"] = []
        musical["pitch_transition_candidates"] = [
            {"pitch_interval_semitones": 3, "reliability_status": "uncertain", "blocking_reasons": ["large gap"]}
        ]
        candidate = candidate_score(
            TECHNIQUES["portamento_glide"], CONFIG["technique_profiles"]["portamento_glide"],
            example_emotion(), example_quality(), "I will rise forever", musical, CONFIG,
        )
        self.assertFalse(candidate["eligible"])
        self.assertTrue(any("no meaningful pitch transition" in reason for reason in candidate["rejection_reasons"]))

    def test_vibrato_like_fluctuation_is_not_a_glide(self) -> None:
        notes = [
            {"note_id": "a", "start_time_s": 0.0, "end_time_s": 0.3, "duration_s": 0.3,
             "pitch_midi": 69, "pitch_midi_float": 69.0, "confidence_proxy": 0.9},
            {"note_id": "b", "start_time_s": 0.3, "end_time_s": 0.6, "duration_s": 0.3,
             "pitch_midi": 70, "pitch_midi_float": 70.0, "confidence_proxy": 0.9},
        ]
        self.assertEqual(transition_features(notes, [], CONFIG["thresholds"]), [])

    def test_ambiguous_emotion_does_not_automatically_create_straight_tone(self) -> None:
        emotion = example_emotion()
        emotion["primary_emotion"] = "ambiguous"
        emotion["normalized_emotion_scores"] = {"neutral_or_ambiguous": 0.9}
        emotion["salient_words"] = []
        candidate = candidate_score(
            TECHNIQUES["straight_tone"], CONFIG["technique_profiles"]["straight_tone"],
            emotion, example_quality(), "la la", example_musical(), CONFIG,
        )
        self.assertFalse(candidate["eligible"])
        self.assertIn("straight_tone_positive_reason_insufficient", candidate["rejection_categories"])

    def test_conflicting_same_target_techniques_are_explicit_alternatives(self) -> None:
        target = {
            "target_type": "word", "target": "love", "target_start_time_s": 2.0,
            "target_end_time_s": 2.8,
        }

        def ranked_candidate(technique_id: str, score: float) -> dict:
            return {
                "technique_id": technique_id, "eligible": True, "final_suitability_score": score,
                "rejection_reasons": [], "rejection_categories": [], "musical_evidence": {},
                "alternative_technique_ids": [], "compatible_techniques": [], "target": dict(target),
            }

        selected = rank_candidates(
            [ranked_candidate("vibrato", 0.85), ranked_candidate("portamento_glide", 0.8)], CONFIG
        )
        self.assertEqual(selected[0]["relationship"], "primary")
        self.assertEqual(selected[1]["relationship"], "alternative")
        self.assertEqual(selected[1]["alternative_to"], "vibrato")
        self.assertFalse(selected[1]["can_combine"])

    def test_existing_production_project_json_remains_unchanged(self) -> None:
        project_id = "alan_walker_alone_demo"
        project_json = PROJECT_ROOT / "data" / "projects" / project_id / "project.json"
        if not project_json.exists():
            self.skipTest("Existing integration project is unavailable")
        before = file_sha256(project_json)
        output, _ = recommend_project(project_id)
        after = file_sha256(project_json)
        self.assertEqual(before, after)
        self.assertTrue(output["production_integrity"]["unchanged"])
        self.assertEqual(
            output["production_integrity"]["source_sha256_before"],
            output["production_integrity"]["source_sha256_after"],
        )


if __name__ == "__main__":
    unittest.main()
