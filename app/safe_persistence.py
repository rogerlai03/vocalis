"""Windows-safe persistence primitives for mutable per-project artifacts."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class PersistenceWriteError(OSError):
    """Raised after a bounded atomic-replacement retry is exhausted."""


_LOCK_REGISTRY_GUARD = threading.Lock()
_PROJECT_LOCKS: dict[str, threading.RLock] = {}
DEFAULT_RETRY_DELAYS = (0.02, 0.05, 0.10, 0.20, 0.40)
ABANDONED_TEMP_AGE_SECONDS = 60 * 60


def _project_key(project_directory: Path) -> str:
    return os.path.normcase(str(project_directory.resolve()))


def project_lock(project_directory: Path) -> threading.RLock:
    """Return the shared in-process lock for one project directory."""

    key = _project_key(project_directory)
    with _LOCK_REGISTRY_GUARD:
        return _PROJECT_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def project_write_lock(project_directory: Path) -> Iterator[None]:
    """Keep one project's read-modify-write transaction indivisible."""

    with project_lock(project_directory):
        yield


def read_text(path: Path, *, encoding: str = "utf-8") -> str:
    with path.open("r", encoding=encoding) as handle:
        return handle.read()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(read_text(path))


def _temp_pattern(path: Path) -> str:
    return f".{path.name}.*.tmp"


def cleanup_abandoned_temps(
    path: Path,
    *,
    older_than_seconds: float = ABANDONED_TEMP_AGE_SECONDS,
    now: float | None = None,
) -> int:
    """Remove only old unique temps for this target; never touch the target."""

    removed = 0
    cutoff = (time.time() if now is None else now) - older_than_seconds
    if not path.parent.exists():
        return removed
    for candidate in path.parent.glob(_temp_pattern(path)):
        try:
            if candidate.is_file() and candidate.stat().st_mtime < cutoff:
                candidate.unlink()
                removed += 1
        except (FileNotFoundError, PermissionError, OSError):
            # Another writer or Windows scanner may still own this temp.
            continue
    return removed


def atomic_write_text(
    path: Path,
    text: str,
    *,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
) -> None:
    """Write via a unique same-directory temp and atomically replace target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    cleanup_abandoned_temps(path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        # fdopen owns and closes the descriptor before replacement begins.
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())

        for attempt in range(len(retry_delays) + 1):
            try:
                temporary.replace(path)
                return
            except PermissionError as error:
                if attempt >= len(retry_delays):
                    raise PersistenceWriteError(
                        f"Could not persist mutable artifact after {attempt + 1} attempts."
                    ) from error
                time.sleep(retry_delays[attempt])
    finally:
        # Failed replacement leaves the previous valid target untouched.
        try:
            temporary.unlink(missing_ok=True)
        except (PermissionError, OSError):
            pass


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
