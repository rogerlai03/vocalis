from __future__ import annotations

from pathlib import Path

from app.local_api import active_score_state, learner_download_filename


def test_download_filename_is_readable_and_sanitised() -> None:
    assert learner_download_filename(
        'Talking: to the Moon? / "Live"', "musicxml"
    ) == "talking-to-the-moon-live-vocal-score.musicxml"
    assert learner_download_filename("愛 / Song", "musicxml") == (
        "song-vocal-score.musicxml"
    )


def test_active_score_requires_confirmed_matching_lyrics(tmp_path: Path) -> None:
    score = tmp_path / "score.musicxml"
    score.write_text("<score-partwise/>", encoding="utf-8")
    state = {
        "lyric_review": {
            "status": "confirmed",
            "confirmed_lyrics_sha256": "current",
        },
        "experimental_analysis": {
            "stages": {
                "score_generation": {
                    "status": "completed",
                    "input_lyrics_sha256": "current",
                    "output_available": True,
                }
            }
        },
    }
    current, status, _ = active_score_state(state, score)
    assert current is True
    assert status == "available"

    state["experimental_analysis"]["stages"]["score_generation"][
        "input_lyrics_sha256"
    ] = "old"
    current, status, message = active_score_state(state, score)
    assert current is False
    assert status == "failed"
    assert "music sheet" in message.lower()


def test_unconfirmed_and_running_states_are_learner_friendly(
    tmp_path: Path,
) -> None:
    score = tmp_path / "score.musicxml"
    score.write_text("<score-partwise/>", encoding="utf-8")
    state = {
        "lyric_review": {"status": "review_required"},
        "experimental_analysis": {
            "stages": {"score_generation": {"status": "pending"}}
        },
    }
    assert active_score_state(state, score)[1:] == (
        "lyrics_review_required",
        "Finish reviewing the lyrics to generate the music sheet.",
    )
    state["lyric_review"] = {
        "status": "confirmed", "confirmed_lyrics_sha256": "current"
    }
    state["experimental_analysis"]["stages"]["score_generation"] = {
        "status": "running", "input_lyrics_sha256": "current"
    }
    assert active_score_state(state, score)[1] == "preparing"

