from __future__ import annotations

from pathlib import Path

from app.analyze_project_techniques import DEFAULT_CHECKPOINT
from app.model_config import (
    PRODUCTION_TECHNIQUE_CHECKPOINT,
    PRODUCTION_TECHNIQUE_CHECKPOINT_NAME,
    record_technique_checkpoint,
)


def test_production_checkpoint_is_the_calibrated_multidataset_model() -> None:
    assert PRODUCTION_TECHNIQUE_CHECKPOINT_NAME == "vocal_multidataset_calibrated.pt"
    assert DEFAULT_CHECKPOINT == PRODUCTION_TECHNIQUE_CHECKPOINT
    assert PRODUCTION_TECHNIQUE_CHECKPOINT.exists()


def test_analysis_records_the_checkpoint_actually_used() -> None:
    metadata: dict = {"settings": {"technique_checkpoint": "stale.pt"}}
    selected = Path("models/checkpoints/experimental_override.pt")

    record_technique_checkpoint(metadata, selected)

    assert metadata["settings"]["technique_checkpoint"] == selected.name
    assert metadata["settings"]["technique_checkpoint_path"].endswith(
        "models/checkpoints/experimental_override.pt"
    )
