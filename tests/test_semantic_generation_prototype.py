from app.experimental.prototype_local_semantic_guidance import (
    duplicate_summary,
    phrase_prompt,
    quote_is_grounded,
    validate_phrase_output,
    validate_song_output,
)
from app.experimental.prototype_phi_semantic_guidance import extract_json_object


LIMITS = {
    "central_situation": 55,
    "theme": 10,
    "imagery_meaning": 25,
    "journey_stage": 25,
    "simple_lyric_meaning": 32,
    "imagined_situation": 38,
    "emotional_intention": 12,
    "uncertainty_note": 20,
}


def valid_phrase_output():
    return {
        "phrase_id": "line_02",
        "simple_lyric_meaning": "The singer offers reassurance when the other person feels lost.",
        "imagined_situation": "Picture noticing a friend in trouble and deciding to cross the distance to help.",
        "emotional_intention": "Offer steady reassurance.",
        "supporting_phrase_ids": ["line_01", "line_02"],
        "supporting_lyric_quotes": ["I'll sail the world to find you"],
        "confidence": 0.82,
        "uncertainty_note": None,
    }


def test_grounded_phrase_output_is_accepted():
    lines = {
        "line_01": "If you ever find yourself stuck in the middle of the sea",
        "line_02": "I'll sail the world to find you",
    }
    assert not validate_phrase_output(valid_phrase_output(), "line_02", lines, LIMITS)


def test_unsupported_quote_and_phrase_are_rejected():
    output = valid_phrase_output()
    output["supporting_phrase_ids"] = ["line_02", "line_99"]
    output["supporting_lyric_quotes"] = ["A detail that was never supplied"]
    errors = validate_phrase_output(
        output,
        "line_02",
        {"line_02": "I'll sail the world to find you"},
        LIMITS,
    )
    assert any(error.startswith("unsupported_evidence_phrase_ids") for error in errors)
    assert "unsupported_lyric_quote" in errors


def test_model_cannot_add_technique_or_register_fields():
    output = valid_phrase_output()
    output["technique"] = "belt"
    errors = validate_phrase_output(
        output,
        "line_02",
        {"line_01": "If you need me", "line_02": "I'll be there"},
        LIMITS,
    )
    assert "phrase_output_keys_do_not_match_schema" in errors
    assert "prohibited_output_field:technique" in errors


def test_current_phrase_must_be_cited():
    output = valid_phrase_output()
    output["supporting_phrase_ids"] = ["line_01"]
    errors = validate_phrase_output(
        output,
        "line_02",
        {
            "line_01": "I'll sail the world to find you",
            "line_02": "I'll be there",
        },
        LIMITS,
    )
    assert "current_phrase_missing_from_evidence" in errors


def test_quote_matching_preserves_exact_supplied_lyrics():
    lines = {"line_01": "But I can't help falling in love with you"}
    assert quote_is_grounded("falling in love with you", lines, ["line_01"])
    assert not quote_is_grounded("the relationship is ending", lines, ["line_01"])


def test_song_output_rejects_unsupported_evidence():
    output = {
        "central_situation": "A promise of support develops across the song.",
        "themes": [{"theme": "support", "evidence_phrase_ids": ["line_99"]}],
        "imagery": [],
        "emotional_journey": [
            {"stage": "opening", "description": "A problem is introduced.", "evidence_phrase_ids": ["line_01"]}
        ],
        "uncertainties": [],
    }
    errors = validate_song_output(output, {"line_01": "If you need me"}, LIMITS)
    assert any(error.startswith("unsupported_evidence_phrase_ids") for error in errors)


def test_phrase_prompt_excludes_locked_technique_and_register_values():
    bundle = {
        "lines": [
            {"phrase_id": "line_01", "lyrics": "If you need me"},
            {"phrase_id": "line_02", "lyrics": "I'll be there"},
        ],
        "emotion_by_id": {"line_02": {"primary_emotion": "hope"}},
    }
    prompt = phrase_prompt(bundle, "line_02", {"central_situation": "A promise."})
    assert "locked_upstream_snapshot" not in prompt
    assert "mixed_voice" not in prompt
    assert '"technique"' not in prompt
    assert "MUST include the current phrase ID line_02" in prompt
    assert "verbatim substring" in prompt


def test_duplicate_summary_counts_reused_text():
    summary = duplicate_summary(["Same thought.", "same thought", "Different thought."])
    assert summary["total"] == 3
    assert summary["unique"] == 2
    assert summary["phrases_in_exact_duplicate_groups"] == 2


def test_phi_json_extraction_accepts_plain_or_fenced_json():
    assert extract_json_object('{"status":"ok"}') == {"status": "ok"}
    assert extract_json_object('```json\n{"status":"ok"}\n```') == {"status": "ok"}
