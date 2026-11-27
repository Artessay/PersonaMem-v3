"""Stop the full-cohort driver without contacting any model endpoint."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _alive(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().split(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class CommandFullShutdownTests(unittest.TestCase):
    def _run(self, signum=None, exit_code=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copyfile(ROOT / "command_full.sh", root / "command_full.sh")
            shutil.copyfile(ROOT / "scripts/run_eval_wrapper.sh", root / "scripts/run_eval_wrapper.sh")
            bindir = root / "bin"
            bindir.mkdir()
            shutil.copyfile(ROOT / "tests/fixtures/fake_eval_process.py", bindir / "python")
            (bindir / "python").chmod(0o755)
            piddir = root / "pids"
            piddir.mkdir()
            env = {**os.environ, "PATH": f"{bindir}:{Path(sys.executable).parent}:{os.environ['PATH']}",
                   "FAKE_REPO_ROOT": str(ROOT), "FAKE_PID_DIR": str(piddir),
                   "MODES": "llm_longctx", "USERS": "1 2", "FORCE": "1", "DRY_RUN": "0"}
            env.pop("WRAPPER_DRY_RUN", None)
            if exit_code is not None:
                env["FAKE_EXIT_CODE"] = str(exit_code)
            process = subprocess.Popen(["bash", "command_full.sh"], cwd=root, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                if signum is not None:
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline and not list(piddir.glob("worker-*")):
                        self.assertIsNone(process.poll(), "driver exited before starting its worker")
                        time.sleep(0.05)
                    self.assertTrue(list(piddir.glob("worker-*")))
                    os.kill(process.pid, signum)
                stdout, stderr = process.communicate(timeout=15)
                expected = -signal.SIGKILL if signum == signal.SIGKILL else (exit_code or 128 + signum)
                self.assertEqual(process.returncode, expected, stdout + stderr)
                self.assertIn("[run ] llm_longctx", stdout)
                self.assertNotIn(".2.stderr", stdout)
                pids = [int(path.name.split("-")[1]) for path in piddir.iterdir()]
                for _ in range(200):
                    if all(not _alive(pid) for pid in pids):
                        break
                    time.sleep(0.05)
                self.assertTrue(all(not _alive(pid) for pid in pids), pids)
            finally:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=5)
                for path in piddir.iterdir():
                    pid = int(path.name.split("-")[1])
                    if _alive(pid):
                        os.kill(pid, signal.SIGKILL)

    def test_one_ctrl_c_stops_driver_and_workers(self):
        self._run(signum=signal.SIGINT)

    def test_sigterm_stops_driver_and_workers(self):
        self._run(signum=signal.SIGTERM)

    def test_killed_driver_does_not_leave_a_runner(self):
        self._run(signum=signal.SIGKILL)

    def test_interrupted_child_does_not_launch_next_persona(self):
        self._run(exit_code=130)


if __name__ == "__main__":
    unittest.main()
