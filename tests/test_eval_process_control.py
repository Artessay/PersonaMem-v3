"""Offline regressions for Ctrl+C, termination, and parent death."""

import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.process_control import managed_process_pool, run_cli


def _alive(pid):
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().split(")", 1)[1].split()[0]
        return state != "Z"
    except FileNotFoundError:
        return False


def _worker(directory, ignore_term=False):
    if ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (Path(directory) / f"worker-{os.getpid()}").touch()
    time.sleep(60)


def _worker_with_child(directory):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (Path(directory) / f"worker-{child.pid}").touch()
    _worker(directory)


def _fake_eval_worker(payload):
    row = payload["row"]
    directory = payload["run_dir_str"]
    if row["query_id"] != "q0":
        _worker(directory)
    return {"query_id": row["query_id"], "seq": row["seq"], "user_id": "115",
            "task_type": row["task_type"], "ts": row["ts"], "metrics_json": "{}",
            "status": "ok", "duration_ms": 1, "error": "", "agent_response": "saved answer"}


def _scenario(name, directory):
    def main():
        if name == "thread":
            with ThreadPoolExecutor(1) as pool:
                pool.submit(_worker, directory)
                time.sleep(60)
        elif name == "eval":
            from evaluation import run_eval
            backend = Path(directory) / "backend" / "115"
            backend.mkdir(parents=True)
            items = [{"query_id": f"q{i}", "task_type": "personalized_recommendation",
                      "ts": 100 + i, "instance_full": {}} for i in range(4)]
            (backend / "test.json").write_text(json.dumps(items))
            argv = ["run_eval", "--user_id", "115", "--mode", "llm_longctx", "--workers", "2",
                    "--backend_dir", str(backend.parent), "--run_dir", directory]
            with patch.object(sys, "argv", argv), patch.object(run_eval, "tqdm", None), \
                    patch.object(run_eval, "_build_llm_clients", return_value=(None, None)), \
                    patch.object(run_eval, "_run_one_in_worker", _fake_eval_worker):
                return run_eval.main()
        else:
            with managed_process_pool(2) as pool:
                if name == "descendant":
                    futures = [pool.submit(_worker_with_child, directory)]
                else:
                    futures = [pool.submit(_worker, directory, name == "stubborn") for _ in range(2)]
                for future in futures:
                    future.result()
        return 0

    sys.exit(run_cli(main))


class ProcessControlTests(unittest.TestCase):
    def _run_stop(self, scenario, signum, expected):
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        "--scenario", scenario, directory], cwd=ROOT,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            workers = []
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    workers = [int(p.name.split("-")[1]) for p in Path(directory).glob("worker-*")]
                    if workers:
                        break
                    self.assertIsNone(process.poll(), "test harness exited before starting workers")
                    time.sleep(0.05)
                self.assertTrue(workers)
                if scenario == "eval":
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        result = Path(directory) / "results.csv"
                        if result.exists() and "saved answer" in result.read_text():
                            break
                        time.sleep(0.05)
                    self.assertIn("saved answer", result.read_text())
                started = time.monotonic()
                os.kill(process.pid, signum)
                stdout, stderr = process.communicate(timeout=15)
                workers = [int(p.name.split("-")[1]) for p in Path(directory).glob("worker-*")]
                self.assertEqual(process.returncode, expected, stdout + stderr)
                self.assertLess(time.monotonic() - started, 12)
                for _ in range(100):
                    if all(not _alive(pid) for pid in workers if pid != process.pid):
                        break
                    time.sleep(0.05)
                self.assertTrue(all(not _alive(pid) for pid in workers), workers)
                if scenario == "eval":
                    with result.open() as fh:
                        rows = list(csv.DictReader(fh))
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["agent_response"], "saved answer")
            finally:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=5)
                for pid in workers:
                    if _alive(pid):
                        os.kill(pid, signal.SIGKILL)

    def test_one_ctrl_c_stops_pool(self):
        self._run_stop("pool", signal.SIGINT, 130)

    def test_sigterm_stops_pool(self):
        self._run_stop("pool", signal.SIGTERM, 143)

    def test_stubborn_workers_are_killed(self):
        self._run_stop("stubborn", signal.SIGINT, 130)

    def test_worker_descendants_are_stopped(self):
        self._run_stop("descendant", signal.SIGINT, 130)

    def test_sigkill_of_parent_stops_workers_on_linux(self):
        self._run_stop("pool", signal.SIGKILL, -signal.SIGKILL)

    def test_blocked_third_party_thread_pool_has_a_deadline(self):
        self._run_stop("thread", signal.SIGINT, 130)

    def test_real_eval_shutdown_preserves_completed_rows(self):
        self._run_stop("eval", signal.SIGINT, 130)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--scenario":
        _scenario(sys.argv[2], sys.argv[3])
    else:
        unittest.main()
