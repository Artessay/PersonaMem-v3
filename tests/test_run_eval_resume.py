"""Offline integration tests for reuse-first evaluation resumes."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import run_eval
from evaluation.backend_query import APPS, materialize_snapshot
from evaluation.mem0_backend import Mem0ReuseError


class RunEvalResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.backend = self.root / "backend"
        (self.backend / "115").mkdir(parents=True)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.items = [{"query_id": f"q{i}", "task_type": "personalized_recommendation",
                       "ts": 100 + i, "instance_full": {}} for i in range(2)]
        (self.backend / "115" / "test.json").write_text(json.dumps(self.items))

    def write_results(self, count=2, status="ok", response="saved answer"):
        with (self.run_dir / "results.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=run_eval.RESULTS_COLUMNS)
            writer.writeheader()
            for i, item in enumerate(self.items[:count]):
                writer.writerow({**{k: item[k] for k in ("query_id", "task_type", "ts")},
                                 "seq": i, "user_id": "115", "status": status,
                                 "agent_response": response,
                                 "metrics_json": json.dumps({"input_tokens": 5, "output_tokens": 2})})

    def write_summary(self, mode):
        summary = {
            "user_id": "115", "mode": mode, "model": "offline", "history_scope": "full",
            "n_queries_run": 1, "persona_totals": {
                "memory_build_input_tokens": 10, "memory_build_output_tokens": 3,
                "memory_build_calls": 1, "api_calls": 2,
            },
            "generated_at": "2020-01-01T00:00:00+00:00",
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary))

    def run_main(self, mode, *extra):
        argv = ["run_eval", "--user_id", "115", "--mode", mode,
                "--backend_dir", str(self.backend), "--run_dir", str(self.run_dir),
                "--model", "offline", "--judge_model", "offline", "--workers", "1",
                "--resume", "--retry_failed", "--retry_empty", *extra]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(run_eval, "tqdm", None), \
                patch.object(run_eval, "BackendQuery") as backend, \
                redirect_stdout(output), redirect_stderr(output):
            code = run_eval.main()
            backend.return_value.get_events.assert_not_called()
        return code, output.getvalue()

    def test_completed_runs_skip_all_expensive_preparation_and_refresh_summary(self):
        for mode in ("llm_longctx", "llm_memory", "mem0", "mcp_agent", "claude_code", "codex"):
            canonical = {"claude_code": "agent_tools", "codex": "codex_agent"}.get(mode, mode)
            with self.subTest(mode=mode):
                self.write_results()
                self.write_summary(canonical)
                before = (self.run_dir / "results.csv").read_bytes()
                with patch.object(run_eval, "_build_llm_clients", side_effect=AssertionError("model initialized")), \
                        patch("evaluation.memory_builder.build_checkpoints", side_effect=AssertionError("memory rebuilt")), \
                        patch("evaluation.mem0_backend.Mem0Backend", side_effect=AssertionError("store opened")):
                    code, output = self.run_main(mode)
                self.assertEqual(code, 0)
                self.assertIn("no pending queries", output)
                self.assertEqual((self.run_dir / "results.csv").read_bytes(), before)
                summary = json.loads((self.run_dir / "summary.json").read_text())
                self.assertEqual(summary["n_queries_run"], 2)
                self.assertEqual(summary["persona_totals"]["memory_build_calls"], 1)
                self.assertEqual(summary["persona_totals"]["api_calls"], 2)
                self.assertEqual(summary["persona_totals"]["total_tokens"], 27)
                if mode == "mem0":
                    self.assertEqual(summary["memory_store_completed_at"], "2020-01-01T00:00:00+00:00")
                self.assertFalse((self.run_dir / "mem0_store").exists())

    def test_failed_and_empty_rows_are_still_retried(self):
        for status, response in (("error", ""), ("ok", "")):
            with self.subTest(status=status):
                self.write_results(count=1)
                with (self.run_dir / "results.csv").open("a", newline="") as fh:
                    csv.DictWriter(fh, fieldnames=run_eval.RESULTS_COLUMNS).writerow({
                        "query_id": "q1", "task_type": "personalized_recommendation",
                        "ts": 101, "status": status, "agent_response": response,
                    })
                with patch.object(run_eval, "_build_llm_clients", return_value=(None, None)) as clients, \
                        patch.object(run_eval, "dispatch_single", return_value={"agent_response": "retried"}) as dispatch:
                    code, _ = self.run_main("llm_longctx")
                self.assertEqual(code, 0)
                clients.assert_called_once()
                dispatch.assert_called_once()
                with (self.run_dir / "results.csv").open() as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[-1]["agent_response"], "retried")

    def test_build_only_is_not_skipped_when_answers_are_complete(self):
        self.write_results()
        with patch.object(run_eval, "_build_llm_clients", side_effect=RuntimeError("preparation reached")):
            with self.assertRaisesRegex(RuntimeError, "preparation reached"):
                self.run_main("llm_memory", "--build_only")

    def test_plain_resume_reuses_mem0_without_an_additional_flag(self):
        self.write_results(count=1)
        (self.run_dir / "mem0_store").mkdir()
        with patch.object(run_eval, "_build_llm_clients", return_value=(None, None)), \
                patch.object(run_eval, "dispatch_single", return_value={"agent_response": "new answer"}), \
                patch("evaluation.mem0_backend.validate_reusable_store", return_value={
                    "n_events": 5, "n_chunks": 2, "n_memories": 3, "reused_store": True,
                }) as validate, patch("evaluation.mem0_backend.Mem0Backend") as backend:
            code, output = self.run_main("mem0")
        self.assertEqual(code, 0)
        self.assertIn("REUSING existing store", output)
        validate.assert_called_once()
        self.assertFalse(backend.call_args.kwargs["fresh"])
        backend.return_value.build.assert_not_called()

    def test_invalid_mem0_cache_fails_without_opening_or_deleting_it(self):
        self.write_results(count=1)
        store = self.run_dir / "mem0_store"
        store.mkdir()
        sentinel = store / "saved-data"
        sentinel.write_text("preserve me")
        with patch.object(run_eval, "_build_llm_clients", return_value=(None, None)), \
                patch("evaluation.mem0_backend.validate_reusable_store",
                      side_effect=Mem0ReuseError("incomplete store")), \
                patch("evaluation.mem0_backend.Mem0Backend") as backend:
            code, output = self.run_main("mem0")
        self.assertEqual(code, 1)
        self.assertIn("incomplete store", output)
        backend.assert_not_called()
        self.assertEqual(sentinel.read_text(), "preserve me")

    def write_unfinished_mem0_state(self):
        store = self.run_dir / "mem0_store"
        store.mkdir()
        (store / "build_state.json").write_text(json.dumps({"status": "building", "resumable": True}))

    def run_unfinished_mem0(self, plan, build_error=None):
        self.write_results(count=1)
        self.write_unfinished_mem0_state()
        with patch.object(run_eval, "_build_llm_clients", return_value=(None, None)), \
                patch.object(run_eval, "dispatch_single", return_value={"agent_response": "new answer"}), \
                patch("evaluation.mem0_backend.plan_resume", return_value=plan), \
                patch("evaluation.mem0_backend.validate_reusable_store",
                      side_effect=AssertionError("unfinished store validated")), \
                patch("evaluation.mem0_backend.Mem0Backend") as backend:
            backend.return_value.build.side_effect = build_error
            backend.return_value.build.return_value = {"n_events": 5, "n_chunks": 2, "n_memories": 3}
            code, output = self.run_main("mem0")
        return code, output, backend

    @staticmethod
    def resume_plan(**overrides):
        from evaluation.mem0_backend import ResumePlan
        return ResumePlan(**{"t_max": 500, "completed_chunks": 8, "context_messages": [],
                             "legacy": False, "chunk_timestamps": [100] * 8, **overrides})

    def test_unfinished_mem0_store_is_resumed_from_its_checkpoint(self):
        plan = self.resume_plan()
        code, output, backend = self.run_unfinished_mem0((plan, ""))
        self.assertEqual(code, 0)
        self.assertIn("RESUMING unfinished store", output)
        self.assertIn("reusing 8 finished chunks", output)
        self.assertFalse(backend.call_args.kwargs["fresh"])
        self.assertEqual(backend.return_value.build.call_args.args[1], 500)
        self.assertIs(backend.return_value.build.call_args.kwargs["resume"], plan)

    def test_legacy_unfinished_mem0_store_is_resumed_and_labelled(self):
        plan = self.resume_plan(legacy=True, completed_chunks=2, chunk_timestamps=[100, 200])
        code, output, backend = self.run_unfinished_mem0((plan, ""))
        self.assertEqual(code, 0)
        self.assertIn("reusing 2 finished chunks, legacy store", output)
        self.assertFalse(backend.call_args.kwargs["fresh"])

    def test_incompatible_unfinished_mem0_store_is_rebuilt(self):
        code, output, backend = self.run_unfinished_mem0((None, "the source event history changed"))
        self.assertEqual(code, 0)
        self.assertIn("discarding unfinished store (the source event history changed)", output)
        self.assertTrue(backend.call_args.kwargs["fresh"])
        self.assertFalse(backend.return_value.build.call_args.kwargs["resume"])

    def test_mem0_build_failure_exits_cleanly_for_a_later_resume(self):
        code, output, _ = self.run_unfinished_mem0(
            (self.resume_plan(), ""), build_error=RuntimeError("chunk 3/9 failed; rerun with --resume"))
        self.assertEqual(code, 1)
        self.assertIn("mem0 build failed", output)
        self.assertNotIn("Traceback", output)

    def test_existing_filesystem_snapshot_is_reused_without_reading_backend(self):
        snapshot_root = self.root / "snapshots"
        snapshot = snapshot_root / "115" / "T_100"
        snapshot.mkdir(parents=True)
        for app in APPS:
            (snapshot / f"{app}.json").write_text("[]")
        (snapshot / "calendar.json").write_text("{}")
        backend = Mock()
        self.assertEqual(materialize_snapshot(backend, "115", 100, snapshot_root), snapshot)
        backend.get_events.assert_not_called()
        backend.get_calendar_modifications.assert_not_called()


if __name__ == "__main__":
    unittest.main()
