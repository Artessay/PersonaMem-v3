"""Bounded shutdown of evaluation workers and their process groups."""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager


def _arm_parent_death(parent_pid: int) -> None:
    if sys.platform == "linux":
        # A killed parent must not leave API-calling workers behind.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "could not set worker parent-death signal")
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGTERM)


def _init_worker(parent_pid: int) -> None:
    os.setsid()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _arm_parent_death(parent_pid)


def _signal_worker(process, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        try:
            os.kill(process.pid, signum)
        except ProcessLookupError:
            pass


def _abort_pool(pool: ProcessPoolExecutor) -> None:
    # Capture handles before shutdown clears them; never wait for queued work.
    processes = list((pool._processes or {}).values())
    manager = pool._executor_manager_thread
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        _signal_worker(process, signal.SIGTERM)
    deadline = time.monotonic() + 2
    for process in processes:
        process.join(timeout=max(0, deadline - time.monotonic()))
    # Also reap descendants whose worker exited before its children did.
    for process in processes:
        _signal_worker(process, signal.SIGKILL)
    for process in processes:
        process.join(timeout=1)
    if manager is not None:
        manager.join(timeout=2)


@contextmanager
def managed_process_pool(max_workers: int):
    pool = ProcessPoolExecutor(max_workers=max_workers,
                               mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init_worker,
                               initargs=(os.getpid(),))
    try:
        yield pool
    except BaseException:
        _abort_pool(pool)
        raise
    else:
        pool.shutdown(wait=True)


class EvaluationInterrupted(KeyboardInterrupt):
    def __init__(self, signum: int):
        self.exit_code = 128 + signum


def run_cli(main) -> int:
    watchdog = None

    def interrupt(signum, frame):
        nonlocal watchdog
        # A second Ctrl+C must not interrupt worker cleanup itself.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # Third-party thread pools (notably mem0) can block their own __exit__.
        watchdog = threading.Timer(8, os._exit, args=(128 + signum,))
        watchdog.daemon = True
        watchdog.start()
        raise EvaluationInterrupted(signum)

    previous = {sig: signal.signal(sig, interrupt)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        supervisor = os.getenv("PM3_SUPERVISOR_PID")
        if supervisor:
            _arm_parent_death(int(supervisor))
        return main()
    except KeyboardInterrupt as exc:
        print("[run_eval] stopped; saved results are kept for --resume.",
              file=sys.stderr, flush=True)
        code = getattr(exc, "exit_code", 130)
        if watchdog is not None:
            # main() has closed its result file; bypass unrelated atexit threads.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
        return code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
