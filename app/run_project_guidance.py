"""Run the resumable post-lyric-review analysis workflow.

The coordinator invokes existing modules as separate stages. It does not
duplicate alignment, emotion, recommendation, or coaching logic.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.project_workflow import (
    PROJECT_ROOT,
    PROJECTS_ROOT,
    load_workflow_state,
    mark_stage,
    project_directory,
    save_workflow_state,
    utc_now,
)


WHISPER_PYTHON = (
    PROJECT_ROOT / ".venv-whisperx" / "Scripts" / "python.exe"
)


@dataclass(frozen=True)
class GuidanceStage:
    stage_id: str
    module: str
    output_relative_path: str
    environment: str = "main"
    arguments: tuple[str, ...] = ()


# Context preparation precedes lyric-quality assessment because the existing
# quality module evaluates aligned phrase records from the context artifact.
GUIDANCE_STAGES = (
    GuidanceStage(
        "lyrics_alignment",
        "app.align_project_lyrics",
        "working/lyrics/word_alignment.json",
        environment="whisperx",
        arguments=("--language", "en"),
    ),
    GuidanceStage(
        "technique_analysis",
        "app.analyze_project_techniques",
        "working/analysis/techniques/technique_analysis.json",
    ),
    GuidanceStage(
        "vocal_dynamics_v1",
        "app.analyze_vocal_dynamics",
        "working/analysis/dynamics/vocal_dynamics_v1.json",
    ),
    GuidanceStage(
        "score_generation",
        "app.generate_project_score",
        "output/scores/lead_vocal_annotated.musicxml",
    ),
    GuidanceStage(
        "emotion_context",
        "app.experimental.prepare_project_emotion_context",
        "working/analysis/emotion/contextual_english_phrase_inputs.json",
    ),
    GuidanceStage(
        "lyric_quality",
        "app.experimental.assess_project_lyric_quality",
        "working/analysis/emotion/lyric_quality_gate.json",
    ),
    GuidanceStage(
        "emotion_inference",
        "app.experimental.analyze_project_emotions",
        (
            "working/analysis/emotion/"
            "emotion_analysis_goemotions_experimental.json"
        ),
    ),
    GuidanceStage(
        "recommendations_stage5b1",
        "app.experimental.recommend_project_techniques",
        (
            "working/analysis/recommendations/"
            "technique_recommendations_stage5b1_experimental.json"
        ),
    ),
    GuidanceStage(
        "coaching_stage5c",
        "app.experimental.generate_project_coaching_cards",
        (
            "working/analysis/recommendations/coaching/"
            "coaching_cards_stage5c_experimental.json"
        ),
    ),
    GuidanceStage(
        "coaching_presentation_stage5c1",
        "app.experimental.polish_project_coaching_cards",
        (
            "working/analysis/recommendations/coaching/stage5c1/"
            "coaching_cards_stage5c1_presentation.json"
        ),
    ),
    GuidanceStage(
        "learner_guidance_v1",
        "app.generate_learner_guidance",
        (
            "working/analysis/guidance/learner_v1/"
            "learner_guidance_v1.json"
        ),
    ),
    GuidanceStage(
        "vocal_coaching_v1",
        "app.generate_vocal_coaching",
        (
            "working/analysis/guidance/vocal_coaching_v1/"
            "vocal_coaching_v1.json"
        ),
    ),
    GuidanceStage(
        "emotional_direction_v2",
        "app.generate_emotional_direction",
        (
            "working/analysis/guidance/emotional_direction_v2/"
            "emotional_direction_v2.json"
        ),
    ),
)


def _python_for(stage: GuidanceStage) -> Path:
    if stage.environment == "whisperx":
        if not WHISPER_PYTHON.exists():
            raise FileNotFoundError(
                "WhisperX environment is required for corrected-lyrics "
                f"alignment: {WHISPER_PYTHON}"
            )
        return WHISPER_PYTHON
    return Path(sys.executable)


def _append_log(project_id: str, text: str) -> None:
    log_path = (
        PROJECTS_ROOT / project_id / "logs" / "guidance_pipeline.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(text)


def run_stage_module(project_id: str, stage: GuidanceStage) -> None:
    python = _python_for(stage)
    command = [
        str(python),
        "-m",
        stage.module,
        project_id,
        *stage.arguments,
    ]
    environment = os.environ.copy()
    environment.update(
        {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    )
    environment["PATH"] = os.pathsep.join(
        [
            str(PROJECT_ROOT / ".venv" / "Scripts"),
            str(PROJECT_ROOT / ".venv-whisperx" / "Scripts"),
            environment.get("PATH", ""),
        ]
    )
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    _append_log(
        project_id,
        (
            f"\n=== {utc_now()} {stage.stage_id} ===\n"
            f"Command: {' '.join(command)}\n"
            f"{result.stdout}\n{result.stderr}\n"
        ),
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        message = (
            detail[-1]
            if detail
            else f"{stage.module} exited with code {result.returncode}"
        )
        raise RuntimeError(message)


def _read_output_metadata(path: Path) -> Any:
    if not path.exists() or path.suffix.lower() != ".json":
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    model = document.get("model")
    generation = document.get("generation")
    return {
        "schema_version": document.get("schema_version"),
        "status": document.get("status"),
        "model": model,
        "checkpoint": document.get("checkpoint"),
        "threshold_policy": document.get("threshold_policy"),
        "generation": generation,
        "taxonomy_id": document.get("taxonomy_id"),
        "scoring_configuration_id": document.get(
            "scoring_configuration_id"
        ),
        "language": document.get("language"),
        "device": document.get("device"),
    }


def _can_skip_stage(
    stage: GuidanceStage,
    stage_record: dict[str, Any],
    confirmed_hash: str,
    output_path: Path,
) -> bool:
    return (
        stage_record.get("status") == "completed"
        and stage_record.get("input_lyrics_sha256") == confirmed_hash
        and output_path.exists()
    )


def run_guidance(
    project_id: str,
    *,
    force: bool = False,
    stage_runner: Callable[[str, GuidanceStage], None] = run_stage_module,
) -> dict[str, Any]:
    directory = project_directory(project_id)
    state = load_workflow_state(project_id)
    lyric_review = state.get("lyric_review", {})
    if lyric_review.get("status") != "confirmed":
        raise RuntimeError(
            "Lyrics must be explicitly confirmed before guidance analysis."
        )
    confirmed_hash = lyric_review.get("confirmed_lyrics_sha256")
    if not confirmed_hash:
        raise RuntimeError("Confirmed lyric hash is missing.")

    state["state"] = "post_review_processing"
    state["current_stage"] = None
    state["failed_stage"] = None
    state["error_message"] = None
    state["experimental_analysis"]["status"] = "running"
    save_workflow_state(project_id, state)

    for stage in GUIDANCE_STAGES:
        state = load_workflow_state(project_id)
        record = state["experimental_analysis"]["stages"][stage.stage_id]
        output_path = directory / stage.output_relative_path
        if (
            not force
            and _can_skip_stage(
                stage, record, confirmed_hash, output_path
            )
        ):
            continue

        mark_stage(
            project_id,
            stage.stage_id,
            "running",
            group="experimental_analysis",
            input_lyrics_sha256=confirmed_hash,
        )
        try:
            stage_runner(project_id, stage)
            if not output_path.exists():
                raise FileNotFoundError(
                    f"Expected stage output was not created: "
                    f"{stage.output_relative_path}"
                )
            metadata = _read_output_metadata(output_path)
            mark_stage(
                project_id,
                stage.stage_id,
                "completed",
                group="experimental_analysis",
                input_lyrics_sha256=confirmed_hash,
                output_available=True,
                model_or_configuration=metadata,
            )
            state = load_workflow_state(project_id)
            if metadata:
                state["experimental_analysis"][
                    "model_and_configuration_versions"
                ][stage.stage_id] = metadata
                save_workflow_state(project_id, state)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            mark_stage(
                project_id,
                stage.stage_id,
                "failed",
                group="experimental_analysis",
                error=message,
                input_lyrics_sha256=confirmed_hash,
                output_available=output_path.exists(),
            )
            raise

    state = load_workflow_state(project_id)
    state["state"] = "guidance_ready"
    state["current_stage"] = None
    state["failed_stage"] = None
    state["error_message"] = None
    state["experimental_analysis"].update(
        {
            "status": "completed",
            "current_lyrics_sha256": confirmed_hash,
            "stale_since_utc": None,
        }
    )
    save_workflow_state(project_id, state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun all stages even when current outputs are valid.",
    )
    arguments = parser.parse_args()
    state = run_guidance(arguments.project_id, force=arguments.force)
    print(f"Project: {arguments.project_id}")
    print(f"Workflow state: {state['state']}")
    print(
        "Completed post-review stages: "
        + ", ".join(
            stage.stage_id
            for stage in GUIDANCE_STAGES
            if state["experimental_analysis"]["stages"][
                stage.stage_id
            ]["status"]
            == "completed"
        )
    )


if __name__ == "__main__":
    main()
