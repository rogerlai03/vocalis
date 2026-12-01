"""Explicitly confirm an existing project's lyric text for development use."""

from __future__ import annotations

import argparse

from app.project_workflow import confirm_lyrics
from app.run_project_guidance import run_guidance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--run-guidance",
        action="store_true",
        help="Start the post-review coordinator after confirmation.",
    )
    arguments = parser.parse_args()
    result = confirm_lyrics(
        arguments.project_id,
        lines=None,
        language=arguments.language,
        confirmation_method="development_migration_command",
    )
    print(f"Project: {arguments.project_id}")
    print("Existing lyric text confirmed without modification.")
    print(f"Lyrics changed: {result['lyrics_changed']}")
    print(f"Archived experimental artifacts: {result['archived_artifact_count']}")
    if arguments.run_guidance:
        state = run_guidance(arguments.project_id)
        print(f"Guidance workflow: {state['state']}")
    else:
        print(
            "Run post-review analysis with: "
            f"python -m app.run_project_guidance {arguments.project_id}"
        )


if __name__ == "__main__":
    main()

