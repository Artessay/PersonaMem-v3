"""Offline regressions for request deadlines and OpenAI-compatible retries.

Run: python -m unittest discover -s tests -p test_query_llm_retry.py -v
"""

import io
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import APITimeoutError, APIConnectionError, InternalServerError
from query_llm import QueryLLM
from evaluation import run_eval
from evaluation.memory_builder import MemoryBuildError, MemoryLedger


class QueryLLMRetryTests(unittest.TestCase):
    def _client(self, **settings):
        with patch.object(QueryLLM, "_setup_client"), patch("query_llm.load_dotenv"):
            client = QueryLLM({"models": {"llm_model": "fake-model"}, **settings})
        client.model = "fake-model"
        return client

    def test_defaults_remain_unchanged_for_answer_clients(self):
        client = self._client()
        self.assertEqual(client.request_timeout_s, 180)
        self.assertEqual(client.request_deadline_s, 200)
        self.assertEqual(client.max_timeout_retries, 1)

    def test_custom_timeout_reaches_openai_and_azure_clients(self):
        for azure in (False, True):
            env = {"OPENAI_KEY": "fake-key"}
            if azure:
                env.update(AZURE_OPENAI_ENDPOINT="https://example.invalid",
                           AZURE_OPENAI_KEY="fake-key", AZURE_OPENAI_API_VERSION="fake-version")
            with self.subTest(azure=azure), patch.dict(os.environ, env, clear=True), \
                    patch("query_llm.load_dotenv"), patch("query_llm.OpenAI") as openai, \
                    patch("query_llm.AzureOpenAI") as azure_openai, redirect_stdout(io.StringIO()):
                client = QueryLLM({"models": {"llm_model": "fake-model"},
                                   "request_timeout_s": 600, "max_timeout_retries": 3})
                constructor = azure_openai if azure else openai
                self.assertEqual(constructor.call_args.kwargs["timeout"], 600)
                self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
                self.assertEqual(client.request_deadline_s, 620)

    def test_sdk_timeout_retries_three_times_and_then_succeeds(self):
        client = self._client(request_timeout_s=300, max_timeout_retries=3)
        response = object()
        error = APITimeoutError(request=Mock())
        with patch.object(client, "_create_with_deadline", side_effect=[error] * 3 + [response]) as create, \
                patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()) as log:
            self.assertIs(client._openai_create_with_retry({"model": client.model}), response)
        self.assertEqual(create.call_count, 4)
        self.assertEqual(create.call_args.kwargs["deadline_s"], 320)
        self.assertEqual(sleep.call_args_list, [call(2), call(4), call(8)])
        self.assertIn("transient retry 3/3", log.getvalue())

    def test_timeout_exhaustion_raises_instead_of_returning_none(self):
        client = self._client(max_timeout_retries=2)
        error = TimeoutError("deadline exceeded")
        with patch.object(client, "_create_with_deadline", side_effect=error) as create, \
                patch("query_llm.time.sleep"), redirect_stdout(io.StringIO()):
            with self.assertRaises(TimeoutError):
                client._openai_create_with_retry({})
        self.assertEqual(create.call_count, 3)

    def test_connection_and_server_errors_are_retried(self):
        client = self._client(max_timeout_retries=2)
        errors = [APIConnectionError(request=Mock()),
                  InternalServerError("unavailable", response=Mock(status_code=503), body=None)]
        response = object()
        with patch.object(client, "_create_with_deadline", side_effect=errors + [response]), \
                patch("query_llm.time.sleep"), redirect_stdout(io.StringIO()):
            self.assertIs(client._openai_create_with_retry({}), response)

    def test_total_attempt_limit_always_raises_last_error(self):
        client = self._client(max_timeout_retries=10)
        scenarios = [
            [TimeoutError("timed out"), TimeoutError("timed out")],
            [RuntimeError("429 retry in 1s"), TimeoutError("timed out")],
            [RuntimeError("429 retry in 1s"), RuntimeError("unsupported temperature")],
        ]
        for errors in scenarios:
            with self.subTest(errors=errors), \
                    patch.object(client, "_create_with_deadline", side_effect=errors), \
                    patch("query_llm.time.sleep"), redirect_stdout(io.StringIO()):
                with self.assertRaises(type(errors[-1])):
                    client._openai_create_with_retry({"temperature": 0}, max_retries=2)

    def test_permanent_error_is_not_retried(self):
        client = self._client()
        with patch.object(client, "_create_with_deadline", side_effect=ValueError("401 invalid key")) as create, \
                patch("query_llm.time.sleep") as sleep:
            with self.assertRaises(ValueError):
                client._openai_create_with_retry({})
        create.assert_called_once()
        sleep.assert_not_called()

    def test_rate_limits_do_not_consume_timeout_retry_budget(self):
        client = self._client(max_timeout_retries=1)
        response = object()
        with patch.object(client, "_create_with_deadline", side_effect=[
                RuntimeError("429 retry in 1s"), TimeoutError("timed out"), response]), \
                patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            self.assertIs(client._openai_create_with_retry({}), response)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    def test_unsupported_temperature_fallback_still_works(self):
        client = self._client()
        kwargs = {"temperature": 0}
        response = object()
        with patch.object(client, "_create_with_deadline", side_effect=[
                RuntimeError("unsupported temperature"), response]), patch("query_llm.time.sleep") as sleep:
            self.assertIs(client._openai_create_with_retry(kwargs), response)
        self.assertNotIn("temperature", kwargs)
        sleep.assert_not_called()

    def test_hard_deadline_returns_without_waiting_for_stalled_request(self):
        client = self._client()
        release = threading.Event()
        finished = threading.Event()

        def stalled(**kwargs):
            try:
                release.wait(2)
                return "late response"
            finally:
                finished.set()

        client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=stalled)))
        try:
            with self.assertRaises(TimeoutError):
                client._create_with_deadline({}, deadline_s=0.01)
            self.assertFalse(finished.is_set())
        finally:
            release.set()
            self.assertTrue(finished.wait(2))

    def test_invalid_configuration_is_rejected(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self._client(request_timeout_s=timeout)
        with self.assertRaises(ValueError):
            self._client(max_timeout_retries=-1)


class EvalMemoryBuilderTests(unittest.TestCase):
    def test_cli_rejects_invalid_builder_settings(self):
        invalid = [("--memory_builder_timeout", "0"),
                   ("--memory_builder_timeout", "nan"),
                   ("--memory_builder_max_retries", "-1")]
        for flag, value in invalid:
            argv = ["run_eval.py", "--user_id", "synthU", "--run_dir", "/tmp/unused", flag, value]
            with self.subTest(flag=flag, value=value), patch.object(sys, "argv", argv), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                run_eval._parse_args()
            self.assertEqual(exc.exception.code, 2)

    def _run_build_only(self, root, error=None):
        backend, run_dir = root / "backend", root / "run"
        user_dir = backend / "synthU"
        user_dir.mkdir(parents=True)
        (user_dir / "test.json").write_text("[]")
        argv = ["run_eval.py", "--user_id", "synthU", "--mode", "llm_memory",
                "--model", "fake-model", "--backend_dir", str(backend),
                "--run_dir", str(run_dir), "--build_only", "--resume",
                "--memory_builder_timeout", "600", "--memory_builder_max_retries", "4"]
        ledger = MemoryLedger(user_id="synthU", checkpoints={86400: "fake memory"})
        with patch.object(sys, "argv", argv), \
                patch.object(run_eval, "_load_queries", return_value=[{"ts": "1000", "query_id": "q1"}]), \
                patch.object(run_eval, "_build_llm_clients", return_value=(None, None)), \
                patch("query_llm.QueryLLM") as constructor, \
                patch("evaluation.memory_builder.build_global_stream", return_value=[{"t": 100}]), \
                patch("evaluation.memory_builder.build_checkpoints", return_value=ledger,
                      side_effect=error) as build, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            constructor.return_value.get_usage_totals.return_value = {"calls": 0}
            result = run_eval.main()
        settings = constructor.call_args.args[0]
        self.assertEqual(settings["request_timeout_s"], 600)
        self.assertEqual(settings["max_timeout_retries"], 4)
        self.assertEqual(build.call_args.kwargs["existing"], {})
        self.assertEqual(build.call_args.kwargs["existing_summaries"], {})
        self.assertFalse((run_dir / "results.csv").exists(), "answer phase unexpectedly started")
        return result, stderr.getvalue()

    def test_cli_passes_builder_settings_without_changing_answer_clients(self):
        with tempfile.TemporaryDirectory() as d:
            result, stderr = self._run_build_only(Path(d))
        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")

    def test_build_failure_exits_cleanly_before_answer_phase(self):
        with tempfile.TemporaryDirectory() as d:
            result, stderr = self._run_build_only(Path(d), error=MemoryBuildError("mock timeout; use --resume"))
        self.assertEqual(result, 1)
        self.assertIn("memory build failed", stderr)
        self.assertIn("--resume", stderr)
        self.assertNotIn("Traceback", stderr)


if __name__ == "__main__":
    unittest.main()
