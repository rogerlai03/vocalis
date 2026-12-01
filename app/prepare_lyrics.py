import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "input" / "sample_lyrics.txt"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_lyrics.json"
)


def extract_words(line: str) -> list[str]:
    """Extract words while preserving contractions such as I'm."""
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", line)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Lyrics file not found: {INPUT_FILE}")

    lines = [
        line.strip()
        for line in INPUT_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    structured_lines = []

    word_number = 1

    for line_number, line in enumerate(lines, start=1):
        words = []

        for word in extract_words(line):
            words.append(
                {
                    "word_id": f"word_{word_number:03d}",
                    "text": word,
                    "start": None,
                    "end": None,
                }
            )

            word_number += 1

        structured_lines.append(
            {
                "line_id": f"line_{line_number:02d}",
                "text": line,
                "start": None,
                "end": None,
                "words": words,
            }
        )

    output = {
        "source_file": INPUT_FILE.name,
        "line_count": len(structured_lines),
        "word_count": word_number - 1,
        "lines": structured_lines,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(output, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Lines: {output['line_count']}")
    print(f"Words: {output['word_count']}")
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()