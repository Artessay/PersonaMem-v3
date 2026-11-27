"""Offline thread/process regressions for the shared API request cap."""

import multiprocessing as mp
import os
import signal
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from evaluation.request_limits import _lock_directory, acquire_request_slot, limited_request, request_limit


def _load_slots(directory, start, active, peak):
    os.environ["EVAL_REQUEST_LOCK_DIR"] = directory
    os.environ["EVAL_MAX_INFLIGHT"] = "7"

    def request():
        with active.get_lock():
            active.value += 1
            peak.value = max(peak.value, active.value)
        time.sleep(0.1)
        with active.get_lock():
            active.value -= 1

    start.wait(5)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: limited_request(request), range(8)))


def _hold_slot(directory, ready):
    os.environ["EVAL_REQUEST_LOCK_DIR"] = directory
    os.environ["EVAL_MAX_INFLIGHT"] = "1"
    slot = acquire_request_slot()
    ready.set()
    time.sleep(60)
    slot.close()


class RequestLimitTests(unittest.TestCase):
    def test_default_directory_is_project_local_and_independent_of_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("evaluation.request_limits.__file__", str(root / "evaluation/request_limits.py")), \
                    patch("evaluation.request_limits.os.getuid", return_value=1234):
                for session in ("screen-a", "screen-b"):
                    with self.subTest(session=session), patch.dict(os.environ, {
                        "TMPDIR": str(root / session),
                    }, clear=True), patch("os.getcwd", return_value=str(root / session)):
                        self.assertEqual(_lock_directory(), root / "tmp/request_slots/1234")

    def test_relative_override_is_project_relative_and_absolute_override_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("evaluation.request_limits.__file__", str(root / "evaluation/request_limits.py")):
                for override, expected in (("tmp/custom", root / "tmp/custom"),
                                           (str(root / "absolute"), root / "absolute")):
                    with self.subTest(override=override), patch.dict(os.environ, {
                        "EVAL_REQUEST_LOCK_DIR": override,
                    }):
                        self.assertEqual(_lock_directory(), expected)

    def test_project_local_directory_is_created_and_used(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), \
                patch("evaluation.request_limits.__file__", str(Path(directory) / "evaluation/request_limits.py")):
            self.assertEqual(limited_request(lambda: "ok"), "ok")
            self.assertTrue((_lock_directory() / "0.lock").is_file())

    def test_inaccessible_directory_fails_without_splitting_the_limit(self):
        with patch("evaluation.request_limits.Path.mkdir", side_effect=PermissionError("not writable")), \
                patch("evaluation.request_limits.os.open") as open_slot:
            with self.assertRaisesRegex(OSError, "Cannot create request lock directory.*EVAL_REQUEST_LOCK_DIR"):
                acquire_request_slot()
            open_slot.assert_not_called()

    def test_default_and_invalid_limits(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(request_limit(), 7)
        for value in ("0", "8", "-1", "bad"):
            with self.subTest(value=value), patch.dict(os.environ, {"EVAL_MAX_INFLIGHT": value}):
                with self.assertRaises(ValueError):
                    request_limit()

    def test_nested_mem0_calls_do_not_acquire_twice(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EVAL_REQUEST_LOCK_DIR": directory, "EVAL_MAX_INFLIGHT": "1",
        }):
            self.assertEqual(limited_request(lambda: limited_request(lambda: "ok")), "ok")
            self.assertEqual(limited_request(lambda: "next"), "next")

    def test_separate_processes_and_threads_share_seven_slots(self):
        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            start, active, peak = ctx.Event(), ctx.Value("i", 0), ctx.Value("i", 0)
            processes = [ctx.Process(target=_load_slots, args=(directory, start, active, peak))
                         for _ in range(4)]
            try:
                for process in processes:
                    process.start()
                start.set()
                for process in processes:
                    process.join(15)
                    self.assertEqual(process.exitcode, 0)
                self.assertEqual(peak.value, 7)
                self.assertEqual(active.value, 0)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.kill()
                        process.join(5)

    def test_killed_process_releases_its_slot(self):
        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EVAL_REQUEST_LOCK_DIR": directory, "EVAL_MAX_INFLIGHT": "1",
        }):
            ready = ctx.Event()
            process = ctx.Process(target=_hold_slot, args=(directory, ready))
            process.start()
            try:
                self.assertTrue(ready.wait(5))
                os.kill(process.pid, signal.SIGKILL)
                process.join(5)
                self.assertEqual(process.exitcode, -signal.SIGKILL)
                self.assertEqual(limited_request(lambda: "released"), "released")
            finally:
                if process.is_alive():
                    process.kill()
                    process.join(5)


if __name__ == "__main__":
    unittest.main()
