"""Offline integration coverage of successful parallel and ordered queues."""

import csv
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evaluation import run_eval


def _complete_row(payload):
    row = payload["row"]
    if run_eval._is_sequential(row["task_type"], payload["mode"]):
        overlay = Path(payload["run_dir_str"]) / "writes.jsonl"
        with overlay.open("a") as fh:
            fh.write(row["query_id"] + "\n")
    time.sleep(0.01)
    return {"query_id": row["query_id"], "seq": row["seq"], "user_id": "115",
            "task_type": row["task_type"], "ts": row["ts"], "metrics_json": "{}",
            "status": "ok", "duration_ms": 1, "error": "", "agent_response": "answer"}


class RunEvalPoolTests(unittest.TestCase):
    def test_successful_parallel_and_sequential_results_are_saved(self):
        for mode in ("llm_longctx", "mcp_agent"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                backend = root / "backend" / "115"
                backend.mkdir(parents=True)
                items = [{"query_id": f"q{i}", "task_type": task,
                          "ts": 100 + i, "instance_full": {}}
                         for i, task in enumerate(["personalized_recommendation"] * 3
                                                  + ["agentic_send_post"] * 3)]
                (backend / "test.json").write_text(json.dumps(items))
                run_dir = root / "run"
                argv = ["run_eval", "--user_id", "115", "--mode", mode,
                        "--backend_dir", str(backend.parent), "--run_dir", str(run_dir), "--workers", "2"]
                with patch.object(sys, "argv", argv), patch.object(run_eval, "tqdm", None), \
                        patch.object(run_eval, "_build_llm_clients", return_value=(None, None)), \
                        patch.object(run_eval, "_run_one_in_worker", _complete_row), \
                        redirect_stdout(io.StringIO()):
                    self.assertEqual(run_eval.main(), 0)
                with (run_dir / "results.csv").open() as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual({r["query_id"] for r in rows}, {r["query_id"] for r in items})
                self.assertTrue(all(r["status"] == "ok" for r in rows))
                self.assertEqual(json.loads((run_dir / "summary.json").read_text())["n_queries_run"], 6)
                if mode == "mcp_agent":
                    self.assertEqual((run_dir / "writes.jsonl").read_text().splitlines(), ["q3", "q4", "q5"])

    def test_worker_default_is_four_and_invalid_counts_are_rejected(self):
        argv = ["run_eval", "--user_id", "115", "--run_dir", "unused"]
        with patch.object(sys, "argv", argv):
            self.assertEqual(run_eval._parse_args().workers, 4)
        with patch.object(sys, "argv", [*argv, "--workers", "0"]), \
                patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            run_eval._parse_args()


if __name__ == "__main__":
    unittest.main()
