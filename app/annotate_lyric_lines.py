import json
import time
import winsound
from pathlib import Path

import soundfile as sf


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
    / "working"
    / "sample_lyrics.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_lyrics_line_timing.json"
)


def main() -> None:
    lyrics_data = json.loads(
        LYRICS_FILE.read_text(encoding="utf-8")
    )

    audio_duration = sf.info(AUDIO_FILE).duration
    lines = lyrics_data["lines"]

    print("\nYou will hear the isolated vocal.")
    print("Press Enter whenever each displayed lyric line begins.")
    print("This only needs to be approximate for now.\n")

    for line in lines:
        print(f"- {line['text']}")

    input("\nPress Enter when you are ready...")

    print("\nStarting in:")

    for number in range(3, 0, -1):
        print(number)
        time.sleep(1)

    playback_start = time.perf_counter()

    winsound.PlaySound(
        str(AUDIO_FILE),
        winsound.SND_FILENAME | winsound.SND_ASYNC,
    )

    recorded_times = []

    for line in lines:
        input(f"\nPress Enter when this line STARTS:\n{line['text']}\n")

        elapsed = time.perf_counter() - playback_start
        elapsed = min(elapsed, audio_duration)

        recorded_times.append(elapsed)
        print(f"Recorded: {elapsed:.3f} seconds")

    # Stop playback after the final marker.
    winsound.PlaySound(None, 0)

    for index, line in enumerate(lines):
        line["start"] = round(recorded_times[index], 3)

        if index + 1 < len(lines):
            line["end"] = round(recorded_times[index + 1], 3)
        else:
            line["end"] = round(audio_duration, 3)

    lyrics_data["audio_file"] = AUDIO_FILE.name
    lyrics_data["audio_duration"] = round(audio_duration, 3)
    lyrics_data["timing_method"] = "manual_line_onset_annotation"

    OUTPUT_FILE.write_text(
        json.dumps(
            lyrics_data,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nRecorded lyric lines:")

    for line in lines:
        print(
            f"{line['start']:>6.3f}s – "
            f"{line['end']:>6.3f}s | "
            f"{line['text']}"
        )

    print(f"\nCreated: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()