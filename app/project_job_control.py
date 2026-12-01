"""Cross-process reservation for one active processing job per project."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from app.safe_persistence import read_json


LOCK_FILENAME = ".processing-job.lock"


def job_lock_path(project_directory: Path) -> Path:
    return project_directory / "working" / LOCK_FILENAME


def _pid_is_running(pid: object) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _remove_abandoned_lock(path: Path) -> bool:
    try:
        payload = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        payload = {}
    if payload and _pid_is_running(payload.get("pid")):
        return False
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def reserve_project_job(project_directory: Path, job_kind: str) -> str | None:
    """Return a reservation token, or None when another process owns it."""

    path = job_lock_path(project_directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    payload = json.dumps(
        {"pid": os.getpid(), "token": token, "job_kind": job_kind},
        separators=(",", ":"),
    ).encode("utf-8")
    for attempt in range(2):
        try:
            descriptor = os.open(
                path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError:
            if attempt == 0 and _remove_abandoned_lock(path):
                continue
            return None
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return token
    return None


def release_project_job(project_directory: Path, token: str | None) -> None:
    if not token:
        return
    path = job_lock_path(project_directory)
    try:
        payload = read_json(path)
        if payload.get("token") != token:
            return
        path.unlink(missing_ok=True)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return
