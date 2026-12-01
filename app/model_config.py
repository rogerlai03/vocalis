"""Single source of truth for models used by the production pipeline.

Experimental register models must not be added here until they have passed the
Stage 3 evaluation gates.  Keeping this module lightweight lets project
creation record production metadata without importing PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PRODUCTION_TECHNIQUE_CHECKPOINT_NAME = "vocal_multidataset_calibrated.pt"
PRODUCTION_TECHNIQUE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / PRODUCTION_TECHNIQUE_CHECKPOINT_NAME
)


def record_technique_checkpoint(
    project_metadata: dict[str, Any],
    checkpoint_path: Path,
) -> None:
    """Record the checkpoint actually used for a successful analysis run."""

    resolved = checkpoint_path.resolve()
    try:
        stored_path = resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        stored_path = str(resolved)

    settings = project_metadata.setdefault("settings", {})
    settings["technique_checkpoint"] = resolved.name
    settings["technique_checkpoint_path"] = stored_path

