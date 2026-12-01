from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import whisperx
from whisperx.audio import SAMPLE_RATE


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "separated"
    / "htdemucs"
    / "sample"
    / "vocals.wav"
)

LYRICS_FILE = (
    PROJECT_ROOT
    / "data"
    / "input"
    / "sample_lyrics.txt"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "whisperx_corrected"
)

OUTPUT_JSON = (
    OUTPUT_DIRECTORY
    / "sample_corrected_alignment.json"
)

DEVICE = "cuda"
LANGUAGE = "en"


def json_converter(value: Any) -> Any:
    """Convert NumPy values into normal JSON-compatible values."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Cannot serialize object of type {type(value).__name__}"
    )


def load_lyrics() -> list[str]:
    lines = [
        line.strip()
        for line in LYRICS_FILE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not lines:
        raise ValueError(
            f"No lyrics were found in {LYRICS_FILE}"
        )

    return lines


def display_value(
    word: dict,
    key: str,
) -> str:
    value = word.get(key)

    if value is None:
        return "   N/A"

    return f"{float(value):7.3f}"


def main() -> None:
    if not AUDIO_FILE.exists():
        raise FileNotFoundError(
            f"Audio file not found: {AUDIO_FILE}"
        )

    if not LYRICS_FILE.exists():
        raise FileNotFoundError(
            f"Lyrics file not found: {LYRICS_FILE}"
        )

    lyrics_lines = load_lyrics()
    complete_transcript = " ".join(lyrics_lines)

    print(f"Loading audio: {AUDIO_FILE}")

    audio = whisperx.load_audio(
        str(AUDIO_FILE)
    )

    audio_duration = (
        len(audio) / SAMPLE_RATE
    )

    # The complete corrected transcript is aligned
    # against the complete vocal recording.
    transcript_segments = [
        {
            "start": 0.0,
            "end": audio_duration,
            "text": complete_transcript,
        }
    ]

    print(
        f"Audio duration: {audio_duration:.3f}s"
    )

    print(
        f"Corrected lyric lines: "
        f"{len(lyrics_lines)}"
    )

    print("Loading English alignment model...")

    alignment_model, alignment_metadata = (
        whisperx.load_align_model(
            language_code=LANGUAGE,
            device=DEVICE,
        )
    )

    print("Performing corrected-lyrics alignment...")

    aligned_result = whisperx.align(
        transcript=transcript_segments,
        model=alignment_model,
        align_model_metadata=alignment_metadata,
        audio=audio,
        device=DEVICE,
        interpolate_method="nearest",
        return_char_alignments=True,
        print_progress=True,
    )

    aligned_words = []

    for segment in aligned_result["segments"]:
        for word in segment.get(
            "words",
            [],
        ):
            aligned_words.append(word)

    output_data = {
        "audio_file": str(AUDIO_FILE),
        "lyrics_file": str(LYRICS_FILE),
        "language": LANGUAGE,
        "audio_duration_s": round(
            audio_duration,
            6,
        ),
        "lyrics_lines": lyrics_lines,
        "complete_transcript": complete_transcript,
        "aligned_word_count": len(
            aligned_words
        ),
        "segments": aligned_result[
            "segments"
        ],
        "words": aligned_words,
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            output_data,
            indent=2,
            ensure_ascii=False,
            default=json_converter,
        ),
        encoding="utf-8",
    )

    print("\nCorrected word timestamps:")
    print(
        f"{'Word':<14}"
        f"{'Start':>9}"
        f"{'End':>9}"
        f"{'Score':>9}"
    )

    print("-" * 41)

    unaligned_count = 0

    for word in aligned_words:
        if (
            word.get("start") is None
            or word.get("end") is None
        ):
            unaligned_count += 1

        word_text = str(
            word.get("word", "")
        )

        print(
            f"{word_text:<14}"
            f"{display_value(word, 'start'):>9}"
            f"{display_value(word, 'end'):>9}"
            f"{display_value(word, 'score'):>9}"
        )

    print(
        f"\nAligned words: "
        f"{len(aligned_words) - unaligned_count}"
    )

    print(
        f"Unaligned words: "
        f"{unaligned_count}"
    )

    print(f"Created: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()