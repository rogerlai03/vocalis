from pathlib import Path

from app.experimental.prototype_bart_fusion_song_interpretation import (
    best_supporting_lines,
    ground_interpretation,
    lexical_overlap,
    load_json,
    unsupported_specifics,
)


def sample_lines():
    return [
        {"line_id": "line_01", "text": "I know you are somewhere out there"},
        {"line_id": "line_02", "text": "Talking to the moon"},
        {"line_id": "line_03", "text": "Trying to get to you"},
    ]


def test_lexical_overlap_uses_confirmed_text():
    assert lexical_overlap("The singer is talking to the moon", "Talking to the moon") > 0
    assert lexical_overlap("A wedding in Paris", "Talking to the moon") == 0


def test_unsupported_relationship_is_not_promoted():
    issues = unsupported_specifics("A husband waits for his wife.", "I know you are somewhere out there")
    assert "unsupported_relationship:husband" in issues
    assert "unsupported_relationship:wife" in issues


def test_relationship_is_allowed_only_when_present_in_lyrics():
    assert unsupported_specifics("A friend offers help.", "You can count on a friend") == []


def test_unsupported_number_is_detected():
    assert "unsupported_number:1999" in unsupported_specifics(
        "They met in 1999.", "I remember when we were young"
    )


def test_supporting_lines_preserve_exact_lyrics():
    support = best_supporting_lines("The singer is talking to the moon", sample_lines())
    assert support[0]["line_id"] == "line_02"
    assert support[0]["lyrics"] == "Talking to the moon"


def test_grounder_withholds_unsupported_narrative():
    result = ground_interpretation(
        "A husband meets his wife in Paris in 1999. The singer is talking to the moon.",
        sample_lines(),
    )
    first = result["sentence_grounding_audit"][0]
    assert not first["accepted_as_grounded"]
    assert result["relationship_or_characters"] == []
    assert all("Paris" not in item for item in result["main_themes"])


def test_grounder_withholds_subtle_novel_setting_details():
    result = ground_interpretation(
        "At least we are together at the end of the day.",
        [{"line_id": "line_01", "text": "At least we are together"}],
    )
    audit = result["sentence_grounding_audit"][0]
    assert not audit["accepted_as_grounded"]
    assert audit["unsupported_novel_terms"] == ["day", "end"]
    assert result["possible_central_situation"] is None


def test_grounder_accepts_extractive_grounded_sentence():
    result = ground_interpretation(
        "The singer is talking to the moon and trying to get to you.", sample_lines()
    )
    assert result["sentence_grounding_audit"][0]["accepted_as_grounded"]
    assert result["possible_central_situation"] is not None


def test_output_has_required_song_level_fields():
    result = ground_interpretation("The singer is talking to the moon.", sample_lines())
    required = {
        "possible_central_situation", "main_themes", "relationship_or_characters",
        "recurring_imagery", "emotional_atmosphere", "emotional_progression",
        "important_turning_points", "supporting_lyric_lines", "uncertainty_notes",
        "sentence_grounding_audit",
    }
    assert set(result) == required


def test_prototype_is_isolated_from_project_json():
    source = Path("app/experimental/prototype_bart_fusion_song_interpretation.py").read_text(
        encoding="utf-8"
    )
    config = load_json(Path("app/config/bart_fusion_feasibility.json"))
    assert '"project.json"' not in source
    assert config["status"] == "experimental_not_production"
    assert config["paths"]["output_directory"].startswith("data/evaluation/")
