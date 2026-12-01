from __future__ import annotations

import json
from pathlib import Path

from app.generate_emotional_direction import (
    CONFIG_PATH,
    apply_repeat_consistency,
    build_phrase_direction,
    fuse_emotions,
)
from app.project_api_data import _learner_emotional_direction
from app.project_workflow import POST_REVIEW_STAGE_IDS


CONFIG = json.loads(Path(CONFIG_PATH).read_text(encoding="utf-8"))


def emotion(**scores: float) -> dict:
    normalized = {key: 0.0 for key in CONFIG["emotion_families"]}
    normalized.update(scores)
    return {
        "normalized_emotion_scores": normalized,
        "primary_emotion": max(scores, key=scores.get) if scores else "neutral_or_ambiguous",
        "confidence": max(scores.values()) if scores else 0.1,
        "emotional_intensity": 0.5,
        "transcript_quality_score": 0.95,
        "salient_words": [],
        "contextual_input": {"song_position": {"normalized_song_position": 0.5}},
    }


def phrase_result(
    *, phrase_id: str = "line_01", lyrics: str = "I still wait for you",
    evidence: dict | None = None, audio: dict | None = None,
    musical: dict | None = None,
) -> dict:
    return build_phrase_direction(
        phrase_id=phrase_id,
        lyrics=lyrics,
        previous_lyrics="The night is quiet",
        next_lyrics="I hope you return",
        emotion=evidence or emotion(sadness=0.68, hope=0.28),
        previous_emotion=emotion(sadness=0.4),
        next_emotion=emotion(hope=0.5),
        musical=musical or {
            "note_count": 4, "pitch_direction": "steady",
            "pitch_range_semitones": 3, "maximum_note_duration_s": 0.9,
            "sustained_note": True,
        },
        audio=audio or {
            "intensity_class": "moderate", "dynamic_direction": "steady",
            "relative_rms": 1.0,
        },
        technique={"labels": []}, melismas=[], recommendation={}, coaching={},
        config=CONFIG,
    )


def test_multilabel_emotions_form_compatible_blend() -> None:
    fused = fuse_emotions(
        current=emotion(sadness=0.7, hope=0.3), previous=None,
        following=None, lyrics="I still hope through the pain", config=CONFIG,
    )
    assert fused["primary"] == "sadness"
    assert fused["secondary"] == "hope"


def test_weak_secondary_does_not_distort_result() -> None:
    fused = fuse_emotions(
        current=emotion(sadness=0.72, joy=0.04), previous=None,
        following=None, lyrics="I miss you", config=CONFIG,
    )
    assert fused["primary"] == "sadness"
    assert fused["secondary"] is None


def test_contradictory_label_is_suppressed_without_lyric_contrast() -> None:
    fused = fuse_emotions(
        current=emotion(joy=0.7, sadness=0.35), previous=None,
        following=None, lyrics="I celebrate this moment", config=CONFIG,
    )
    assert fused["secondary"] is None
    assert any(
        item["label"] == "sadness" for item in fused["suppressed_conflicts"]
    )


def test_audio_changes_delivery_not_lyric_meaning() -> None:
    quiet = phrase_result(audio={
        "intensity_class": "quiet", "dynamic_direction": "steady",
        "relative_rms": 0.6,
    })
    strong = phrase_result(audio={
        "intensity_class": "strong", "dynamic_direction": "building",
        "relative_rms": 1.5,
    })
    assert quiet["emotion_evidence"]["primary"] == strong["emotion_evidence"]["primary"]
    assert quiet["delivery_character"] != strong["delivery_character"]


def test_repeated_phrase_preserves_core_and_music_may_change_intensity() -> None:
    first = phrase_result(phrase_id="line_01")
    same = phrase_result(phrase_id="line_02")
    apply_repeat_consistency([first, same], CONFIG)
    assert same["emotional_intention"] == first["emotional_intention"]
    assert same["repeat"]["central_emotion_preserved"]

    changed = phrase_result(
        phrase_id="line_03",
        musical={
            "note_count": 8, "pitch_direction": "rising",
            "pitch_range_semitones": 10, "maximum_note_duration_s": 0.4,
            "sustained_note": False,
        },
        audio={
            "intensity_class": "strong", "dynamic_direction": "building",
            "relative_rms": 1.6,
        },
    )
    apply_repeat_consistency([first, changed], CONFIG)
    assert changed["emotion_evidence"]["primary"] == first["emotion_evidence"]["primary"]
    assert changed["repeat"]["intensity_changed_for_music"]


def test_short_vocalisation_has_no_invented_narrative() -> None:
    result = phrase_result(lyrics="Ooh", evidence=emotion(joy=0.8))
    assert result["short_vocalisation"] is True
    assert result["emotion_evidence"]["primary"] is None
    assert "no fixed lyric meaning" in result["why_this_fits"]


def test_learner_copy_is_grounded_concise_and_hides_calculations() -> None:
    evidence = emotion(sadness=0.7, hope=0.27)
    evidence["salient_words"] = [
        {"word": "wait", "salience_score": 0.9},
        {"word": "invented-place", "salience_score": 0.8},
    ]
    result = phrase_result(evidence=evidence)
    assert result["important_words"] == ["wait"]
    assert len(result["why_this_fits"].split()) <= 25
    learner_text = f'{result["emotional_intention"]} {result["why_this_fits"]}'.lower()
    assert "emotion unclear" not in learner_text
    assert "the nlp result suggests" not in learner_text
    assert "phrase timing supports" not in learner_text
    learner = _learner_emotional_direction(result)
    assert learner is not None
    assert "internal_confidence" not in learner
    assert "emotion_evidence" not in learner
    assert "audio_evidence" not in learner


def test_stage_is_registered_after_stage6d() -> None:
    assert POST_REVIEW_STAGE_IDS[-2:] == (
        "vocal_coaching_v1", "emotional_direction_v2",
    )
