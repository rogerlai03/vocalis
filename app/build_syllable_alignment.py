from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "whisperx_corrected"
    / "sample_corrected_alignment.json"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "whisperx_corrected"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "sample_syllable_alignment.json"
)

OUTPUT_CSV = (
    OUTPUT_DIRECTORY
    / "sample_syllable_alignment.csv"
)


# Prototype pronunciation-aware syllabification.
#
# These are based on how the words are pronounced,
# rather than ordinary written-word hyphenation.
SYLLABLE_DICTIONARY: dict[str, list[str]] = {
    "forever": ["for", "ev", "er"],
    "together": ["to", "geth", "er"],
    "anywhere": ["an", "y", "where"],
    "whenever": ["when", "ev", "er"],
    "apart": ["a", "part"],
    "alone": ["a", "lone"],
}


def normalize_text(text: str) -> str:
    """Keep only English alphabetic characters."""

    return re.sub(
        pattern=r"[^a-z]",
        repl="",
        string=text.lower(),
    )


def load_alignment() -> dict[str, Any]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Alignment file not found: {INPUT_FILE}"
        )

    return json.loads(
        INPUT_FILE.read_text(
            encoding="utf-8"
        )
    )


def flatten_words(
    alignment_data: dict[str, Any],
) -> list[dict[str, Any]]:
    words = []

    for segment in alignment_data["segments"]:
        for word in segment.get("words", []):
            if (
                word.get("start") is None
                or word.get("end") is None
            ):
                continue

            words.append(word)

    return words


def flatten_characters(
    alignment_data: dict[str, Any],
) -> list[dict[str, Any]]:
    characters = []

    for segment in alignment_data["segments"]:
        for character in segment.get("chars", []):
            if (
                character.get("start") is None
                or character.get("end") is None
            ):
                continue

            normalized_character = normalize_text(
                str(character.get("char", ""))
            )

            if not normalized_character:
                continue

            character_copy = dict(character)

            character_copy["normalized_char"] = (
                normalized_character
            )

            characters.append(character_copy)

    return characters


def build_expected_word_metadata(
    lyrics_lines: list[str],
) -> list[dict[str, Any]]:
    expected_words = []

    for line_number, line_text in enumerate(
        lyrics_lines,
        start=1,
    ):
        line_words = line_text.split()

        for word_number, word_text in enumerate(
            line_words,
            start=1,
        ):
            expected_words.append(
                {
                    "line_number": line_number,
                    "word_number": word_number,
                    "line_text": line_text,
                    "word_text": word_text,
                }
            )

    return expected_words


def get_word_characters(
    word: dict[str, Any],
    all_characters: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    word_start = float(word["start"])
    word_end = float(word["end"])

    tolerance = 0.03

    matching_characters = [
        character
        for character in all_characters
        if (
            float(character["start"])
            >= word_start - tolerance
            and float(character["end"])
            <= word_end + tolerance
        )
    ]

    return sorted(
        matching_characters,
        key=lambda item: float(item["start"]),
    )


def calculate_character_score(
    characters: list[dict[str, Any]],
) -> float | None:
    weighted_score = 0.0
    total_duration = 0.0

    for character in characters:
        score = character.get("score")

        if score is None:
            continue

        start = float(character["start"])
        end = float(character["end"])

        duration = max(
            0.0,
            end - start,
        )

        weighted_score += (
            float(score) * duration
        )

        total_duration += duration

    if total_duration <= 0:
        return None

    return weighted_score / total_duration


def proportional_syllable_boundaries(
    word_start: float,
    word_end: float,
    syllables: list[str],
) -> list[tuple[float, float]]:
    normalized_lengths = [
        max(
            1,
            len(normalize_text(syllable)),
        )
        for syllable in syllables
    ]

    total_length = sum(
        normalized_lengths
    )

    word_duration = (
        word_end - word_start
    )

    boundaries = []
    current_start = word_start
    completed_length = 0

    for index, syllable_length in enumerate(
        normalized_lengths
    ):
        completed_length += syllable_length

        if index == len(syllables) - 1:
            current_end = word_end
        else:
            current_end = (
                word_start
                + word_duration
                * completed_length
                / total_length
            )

        boundaries.append(
            (
                current_start,
                current_end,
            )
        )

        current_start = current_end

    return boundaries


def split_word_into_syllables(
    word: dict[str, Any],
    word_text: str,
    characters: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    normalized_word = normalize_text(
        word_text
    )

    syllables = SYLLABLE_DICTIONARY.get(
        normalized_word,
        [word_text],
    )

    word_start = float(
        word["start"]
    )

    word_end = float(
        word["end"]
    )

    word_score = word.get(
        "score"
    )

    # Monosyllabic words keep their complete
    # word-level timestamp.
    if len(syllables) == 1:
        return [
            {
                "syllable": syllables[0],
                "syllable_index": 1,
                "syllable_count": 1,
                "start_time_s": word_start,
                "end_time_s": word_end,
                "duration_s": (
                    word_end - word_start
                ),
                "alignment_score": (
                    float(word_score)
                    if word_score is not None
                    else None
                ),
                "timing_method": (
                    "word_alignment"
                ),
            }
        ]

    normalized_characters = "".join(
        character["normalized_char"]
        for character in characters
    )

    normalized_syllables = [
        normalize_text(syllable)
        for syllable in syllables
    ]

    expected_character_sequence = "".join(
        normalized_syllables
    )

    results = []

    if (
        normalized_characters
        == normalized_word
        == expected_character_sequence
    ):
        character_position = 0

        for syllable_index, (
            syllable,
            normalized_syllable,
        ) in enumerate(
            zip(
                syllables,
                normalized_syllables,
                strict=True,
            ),
            start=1,
        ):
            syllable_length = len(
                normalized_syllable
            )

            syllable_characters = characters[
                character_position:
                character_position
                + syllable_length
            ]

            syllable_start = float(
                syllable_characters[0][
                    "start"
                ]
            )

            syllable_end = float(
                syllable_characters[-1][
                    "end"
                ]
            )

            syllable_score = (
                calculate_character_score(
                    syllable_characters
                )
            )

            results.append(
                {
                    "syllable": syllable,
                    "syllable_index": (
                        syllable_index
                    ),
                    "syllable_count": (
                        len(syllables)
                    ),
                    "start_time_s": (
                        syllable_start
                    ),
                    "end_time_s": (
                        syllable_end
                    ),
                    "duration_s": (
                        syllable_end
                        - syllable_start
                    ),
                    "alignment_score": (
                        syllable_score
                    ),
                    "timing_method": (
                        "character_alignment"
                    ),
                }
            )

            character_position += (
                syllable_length
            )

        return results

    # Fallback if the aligned characters cannot
    # be mapped exactly to the written syllables.
    proportional_boundaries = (
        proportional_syllable_boundaries(
            word_start=word_start,
            word_end=word_end,
            syllables=syllables,
        )
    )

    for syllable_index, (
        syllable,
        boundaries,
    ) in enumerate(
        zip(
            syllables,
            proportional_boundaries,
            strict=True,
        ),
        start=1,
    ):
        syllable_start, syllable_end = (
            boundaries
        )

        results.append(
            {
                "syllable": syllable,
                "syllable_index": (
                    syllable_index
                ),
                "syllable_count": (
                    len(syllables)
                ),
                "start_time_s": (
                    syllable_start
                ),
                "end_time_s": (
                    syllable_end
                ),
                "duration_s": (
                    syllable_end
                    - syllable_start
                ),
                "alignment_score": (
                    float(word_score)
                    if word_score is not None
                    else None
                ),
                "timing_method": (
                    "proportional_fallback"
                ),
            }
        )

    return results


def format_optional_score(
    score: float | None,
) -> str:
    if score is None:
        return "N/A"

    return f"{score:.3f}"


def main() -> None:
    alignment_data = load_alignment()

    aligned_words = flatten_words(
        alignment_data
    )

    all_characters = flatten_characters(
        alignment_data
    )

    lyrics_lines = alignment_data[
        "lyrics_lines"
    ]

    expected_metadata = (
        build_expected_word_metadata(
            lyrics_lines
        )
    )

    if len(aligned_words) != len(
        expected_metadata
    ):
        raise ValueError(
            "The number of aligned words does not "
            "match the corrected lyric words. "
            f"Aligned: {len(aligned_words)}, "
            f"Expected: {len(expected_metadata)}"
        )

    syllable_results = []
    syllable_id = 1

    for word_index, (
        aligned_word,
        metadata,
    ) in enumerate(
        zip(
            aligned_words,
            expected_metadata,
            strict=True,
        ),
        start=1,
    ):
        word_text = metadata[
            "word_text"
        ]

        word_characters = (
            get_word_characters(
                aligned_word,
                all_characters,
            )
        )

        word_syllables = (
            split_word_into_syllables(
                word=aligned_word,
                word_text=word_text,
                characters=word_characters,
            )
        )

        for syllable in word_syllables:
            syllable_results.append(
                {
                    "syllable_id": (
                        f"syllable_"
                        f"{syllable_id:03d}"
                    ),
                    "line_number": metadata[
                        "line_number"
                    ],
                    "word_index": word_index,
                    "word_number_in_line": (
                        metadata[
                            "word_number"
                        ]
                    ),
                    "word": word_text,
                    **syllable,
                }
            )

            syllable_id += 1

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_data = {
        "audio_file": alignment_data[
            "audio_file"
        ],
        "lyrics_file": alignment_data[
            "lyrics_file"
        ],
        "method": (
            "corrected lyrics with WhisperX "
            "character-based syllable estimation"
        ),
        "word_count": len(
            aligned_words
        ),
        "syllable_count": len(
            syllable_results
        ),
        "syllables": syllable_results,
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            output_data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_fields = [
        "syllable_id",
        "line_number",
        "word_index",
        "word_number_in_line",
        "word",
        "syllable",
        "syllable_index",
        "syllable_count",
        "start_time_s",
        "end_time_s",
        "duration_s",
        "alignment_score",
        "timing_method",
    ]

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=csv_fields,
        )

        writer.writeheader()

        for result in syllable_results:
            writer.writerow(
                result
            )

    print(
        f"Aligned words: "
        f"{len(aligned_words)}"
    )

    print(
        f"Estimated syllables: "
        f"{len(syllable_results)}"
    )

    print(
        "\nMultisyllabic word boundaries:"
    )

    multisyllabic_words = {
        result["word_index"]
        for result in syllable_results
        if result["syllable_count"] > 1
    }

    for word_index in sorted(
        multisyllabic_words
    ):
        word_results = [
            result
            for result in syllable_results
            if result["word_index"]
            == word_index
        ]

        word_text = word_results[0][
            "word"
        ]

        print(
            f"\n{word_text}"
        )

        for result in word_results:
            score_text = (
                format_optional_score(
                    result[
                        "alignment_score"
                    ]
                )
            )

            print(
                f"  "
                f"{result['syllable']:<8} "
                f"{result['start_time_s']:>7.3f}s"
                f" – "
                f"{result['end_time_s']:>7.3f}s"
                f" | "
                f"{score_text}"
                f" | "
                f"{result['timing_method']}"
            )

    fallback_count = sum(
        result["timing_method"]
        == "proportional_fallback"
        for result in syllable_results
    )

    print(
        f"\nFallback syllables: "
        f"{fallback_count}"
    )

    print(
        f"Created: {OUTPUT_CSV}"
    )

    print(
        f"Created: {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()