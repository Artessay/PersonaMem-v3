#!/usr/bin/env python3
"""Offline executable standing in for the eval wrapper's Python process."""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ["FAKE_REPO_ROOT"])
from evaluation.process_control import managed_process_pool, run_cli


def request_worker():
    path = Path(os.environ["FAKE_PID_DIR"])
    (path / f"worker-{os.getpid()}").touch()
    time.sleep(60)


def main():
    (Path(os.environ["FAKE_PID_DIR"]) / f"runner-{os.getpid()}").touch()
    code = os.getenv("FAKE_EXIT_CODE")
    if code is not None:
        return int(code)
    with managed_process_pool(1) as pool:
        pool.submit(request_worker).result()
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
