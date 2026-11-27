"""Host-wide request slots shared by this checkout's LLM clients."""

from __future__ import annotations

import fcntl
import os
import threading
import time
from pathlib import Path


MAX_INFLIGHT_REQUESTS = 7
_local = threading.local()


def request_limit() -> int:
    try:
        limit = int(os.getenv("EVAL_MAX_INFLIGHT", str(MAX_INFLIGHT_REQUESTS)))
    except ValueError as exc:
        raise ValueError("EVAL_MAX_INFLIGHT must be an integer from 1 to 7") from exc
    if not 1 <= limit <= MAX_INFLIGHT_REQUESTS:
        raise ValueError("EVAL_MAX_INFLIGHT must be an integer from 1 to 7")
    return limit


def _lock_directory() -> Path:
    root = Path(__file__).resolve().parents[1]
    override = os.getenv("EVAL_REQUEST_LOCK_DIR")
    if override:
        directory = Path(override).expanduser()
        return directory if directory.is_absolute() else root / directory
    # Resolve from the source file, not a screen session's cwd or TMPDIR.
    return root / "tmp" / "request_slots" / str(os.getuid())


class RequestSlot:
    def __init__(self, fd: int):
        self.fd = fd

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def acquire_request_slot() -> RequestSlot:
    limit = request_limit()
    directory = _lock_directory()
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(
            f"Cannot create request lock directory {directory}; check permissions or "
            "set EVAL_REQUEST_LOCK_DIR to the same writable directory in every session"
        ) from exc
    # Each thread opens its own descriptor. flock releases slots even on SIGKILL.
    while True:
        for index in range(limit):
            fd = os.open(directory / f"{index}.lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return RequestSlot(fd)
            except BlockingIOError:
                os.close(fd)
            except BaseException:
                os.close(fd)
                raise
        time.sleep(0.05)


def limited_request(fn, *args, **kwargs):
    # mem0's batch methods may call their wrapped single-item method inline.
    if getattr(_local, "owner_pid", None) == os.getpid():
        return fn(*args, **kwargs)
    slot = acquire_request_slot()
    _local.owner_pid = os.getpid()
    try:
        return fn(*args, **kwargs)
    finally:
        _local.owner_pid = None
        slot.close()
