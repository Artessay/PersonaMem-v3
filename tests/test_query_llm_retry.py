"""Offline regressions for request deadlines and OpenAI-compatible retries.

Run: python -m unittest discover -s tests -p test_query_llm_retry.py -v
"""

import io
import json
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
from openai.types.chat import ChatCompletion
from query_llm import LLMResponseError, QueryLLM
from data_preparation.utils import DEFAULT_LLM_MAX_OUTPUT_TOKENS, resolve_max_output_tokens
from evaluation import run_eval
from evaluation.memory_builder import MemoryBuildError, MemoryLedger


class QueryLLMRetryTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"EVAL_LLM_MAX_OUTPUT_TOKENS": str(DEFAULT_LLM_MAX_OUTPUT_TOKENS)}, clear=True)
        env.start()
        self.addCleanup(env.stop)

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
        self.assertEqual(client.max_output_tokens, 32768)
        self.assertFalse(client.require_content)

    @staticmethod
    def _response(content="<memory>final profile</memory><summary>summary</summary>", *,
                  finish_reason="stop", refusal=None, reasoning="private reasoning sentinel"):
        return ChatCompletion.model_validate({
            "id": "offline-response", "model": "fake-model", "object": "chat.completion", "created": 0,
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content,
                                     "reasoning_content": reasoning, "refusal": refusal}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 32, "total_tokens": 132,
                      "reasoning_tokens": 32, "prompt_tokens_details": {"cached_tokens": 50}},
        })

    def test_empty_reasoning_only_response_is_retried_and_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responses.jsonl"
            client = self._client(require_content=True, max_output_tokens=16384,
                                  response_diagnostics_path=str(path))
            client.is_gemini = client.is_claude = False
            empty = self._response(content="", finish_reason="length")
            good = self._response()
            with patch.object(client, "_create_with_deadline", side_effect=[empty, good]) as create, \
                    patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()) as log:
                result = client.query_llm("private prompt sentinel", temperature=0)
            self.assertEqual(result, good.choices[0].message.content)
            self.assertEqual(create.call_count, 2)
            self.assertEqual(create.call_args.args[0]["max_tokens"], 16384)
            sleep.assert_called_once_with(2)
            details = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(details[0]["content_chars"], 0)
            self.assertEqual(details[0]["finish_reason"], "length")
            self.assertEqual(details[0]["reasoning_tokens"], 32)
            self.assertGreater(details[0]["reasoning_chars"], 0)
            self.assertEqual(details[0]["max_tokens"], 16384)
            self.assertNotIn("private reasoning sentinel", path.read_text() + log.getvalue())
            self.assertNotIn("private prompt sentinel", path.read_text() + log.getvalue())
            self.assertNotIn("final profile", path.read_text() + log.getvalue())
            usage = client.get_usage_totals()
            self.assertEqual(usage["calls"], 2)
            self.assertEqual(usage["input_tokens"], 200)
            self.assertEqual(usage["output_tokens"], 64)
            self.assertEqual(usage["cached_input_tokens"], 100)

    def test_empty_budget_exhaustion_has_useful_metadata(self):
        client = self._client(max_timeout_retries=1)
        with patch.object(client, "_create_with_deadline", return_value=self._response(content="", finish_reason="length")) as create, \
                patch("query_llm.time.sleep"), redirect_stdout(io.StringIO()):
            with self.assertRaises(LLMResponseError) as exc:
                client._openai_create_with_retry({"max_tokens": 32}, require_content=True)
        self.assertEqual(create.call_count, 2)
        self.assertIn('"finish_reason": "length"', str(exc.exception))
        self.assertIn('"reasoning_tokens": 32', str(exc.exception))
        self.assertNotIn("private reasoning sentinel", str(exc.exception))

    def test_empty_stop_and_missing_choices_retry_without_reasoning_fallback(self):
        missing = self._response().model_copy(update={"choices": []})
        for response in (self._response(content=None), missing):
            client = self._client(max_timeout_retries=0)
            with self.subTest(response=response), patch.object(client, "_create_with_deadline", return_value=response), \
                    redirect_stdout(io.StringIO()), self.assertRaises(LLMResponseError):
                client._openai_create_with_retry({}, require_content=True)

    def test_truncated_nonempty_final_memory_is_not_accepted(self):
        client = self._client(max_timeout_retries=0)
        with patch.object(client, "_create_with_deadline", return_value=self._response(finish_reason="length")), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(LLMResponseError, "truncated"):
            client._openai_create_with_retry({}, require_content=True)

    def test_filtered_and_refused_outputs_are_not_retried(self):
        responses = [self._response(content=None, finish_reason="content_filter"),
                     self._response(content=None, refusal="private refusal sentinel")]
        for response in responses:
            client = self._client(max_timeout_retries=3)
            with self.subTest(response=response), patch.object(client, "_create_with_deadline", return_value=response) as create, \
                    patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()):
                with self.assertRaises(LLMResponseError) as exc:
                    client._openai_create_with_retry({}, require_content=True)
            create.assert_called_once()
            sleep.assert_not_called()
            self.assertFalse(exc.exception.retryable)
            self.assertNotIn("private refusal sentinel", str(exc.exception))

    def test_legitimate_empty_answer_remains_allowed_outside_memory_builder(self):
        client = self._client(max_output_tokens=0)
        client.is_gemini = client.is_claude = False
        with patch.object(client, "_create_with_deadline", return_value=self._response(content="")) as create, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(client.query_llm("stay silent"), "")
        create.assert_called_once()
        self.assertNotIn("max_tokens", create.call_args.args[0])
        self.assertNotIn("max_completion_tokens", create.call_args.args[0])
        self.assertEqual(client.get_usage_totals()["calls"], 1)

    def test_gpt_reasoning_budget_uses_max_completion_tokens(self):
        client = self._client(max_output_tokens=16384)
        client.args["models"]["llm_model"] = "gpt-5.5"
        client.is_gemini = client.is_claude = False
        with patch.object(client, "_create_with_deadline", return_value=self._response()) as create, \
                redirect_stdout(io.StringIO()):
            client.query_llm("offline prompt")
        self.assertEqual(create.call_args.args[0]["max_completion_tokens"], 16384)
        self.assertNotIn("max_tokens", create.call_args.args[0])

    def test_nested_reasoning_usage_and_text_part_content(self):
        client = self._client()
        response = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                content=[{"type": "text", "text": "final answer"}], reasoning_content="not an answer"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=6,
                                  completion_tokens_details=SimpleNamespace(reasoning_tokens=4)),
        )
        content, details = client._inspect_openai_response(response, {}, 1)
        self.assertEqual(content, "final answer")
        self.assertEqual(details["reasoning_tokens"], 4)

    def test_metadata_containing_429_does_not_turn_empty_output_into_rate_limit(self):
        client = self._client(max_timeout_retries=0)
        response = self._response(content="").model_copy(update={"id": "response-429"})
        with patch.object(client, "_create_with_deadline", return_value=response) as create, \
                redirect_stdout(io.StringIO()), self.assertRaises(LLMResponseError):
            client._openai_create_with_retry({}, require_content=True)
        create.assert_called_once()

    def test_diagnostics_write_failure_does_not_discard_final_answer(self):
        client = self._client(response_diagnostics_path="/tmp/unused-test-diagnostics")
        response = self._response()
        with patch("builtins.open", side_effect=OSError("write failed")), \
                patch.object(client, "_create_with_deadline", return_value=response), \
                redirect_stdout(io.StringIO()) as log:
            self.assertIs(client._openai_create_with_retry({}, require_content=True), response)
        self.assertIn("could not write response diagnostics", log.getvalue())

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
        request = SimpleNamespace(headers={}, method="POST", url="https://example.invalid")
        error = APITimeoutError(request=request)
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
        request = SimpleNamespace(headers={}, method="POST", url="https://example.invalid")
        errors = [APIConnectionError(request=request),
                  InternalServerError("unavailable", response=SimpleNamespace(
                      status_code=503, headers={}, request=request, history=[], next_request=None), body=None)]
        response = object()
        with patch.object(client, "_create_with_deadline", side_effect=errors + [response]), \
                patch("query_llm.time.sleep"), redirect_stdout(io.StringIO()):
            self.assertIs(client._openai_create_with_retry({}), response)

    def test_rate_limit_backs_off_exponentially_then_succeeds(self):
        client = self._client(max_timeout_retries=0)
        response = object()
        error = RuntimeError("Error code: 429 - concurrent or qps limit exceeded")
        with patch.object(client, "_create_with_deadline", side_effect=[error] * 8 + [response]) as create, \
                patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()) as log:
            self.assertIs(client._openai_create_with_retry({}), response)
        self.assertEqual(create.call_count, 9)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2, 4, 8, 16, 32, 64, 128])
        self.assertIn("retry 8/8 in 128s", log.getvalue())

    def test_rate_limit_is_final_only_after_every_backoff_retry(self):
        client = self._client(max_timeout_retries=10)
        error = RuntimeError("concurrent or qps limit exceeded")
        with patch.object(client, "_create_with_deadline", side_effect=error) as create, \
                patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()) as log:
            with self.assertRaisesRegex(RuntimeError, "qps limit"):
                client._openai_create_with_retry({})
        self.assertEqual(create.call_count, 9)
        self.assertEqual(sleep.call_count, 8)
        self.assertIn("giving up", log.getvalue())

    def test_openai_rate_limit_error_and_long_server_hint(self):
        client = self._client()
        import httpx
        from openai import RateLimitError
        request = httpx.Request("POST", "https://example.invalid")
        error = RateLimitError("Too busy, retry in 20s",
                               response=httpx.Response(429, request=request), body=None)
        response = object()
        with patch.object(client, "_create_with_deadline", side_effect=[error, response]), \
                patch("query_llm.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            self.assertIs(client._openai_create_with_retry({}), response)
        sleep.assert_called_once_with(20.0)

    def test_timeout_budget_is_independent_of_rate_limit_retries(self):
        client = self._client(max_timeout_retries=1)
        scenarios = [
            [TimeoutError("timed out"), TimeoutError("timed out")],
            [RuntimeError("429 retry in 1s"), TimeoutError("timed out"), TimeoutError("timed out")],
        ]
        for errors in scenarios:
            with self.subTest(errors=errors), \
                    patch.object(client, "_create_with_deadline", side_effect=errors), \
                    patch("query_llm.time.sleep"), redirect_stdout(io.StringIO()):
                with self.assertRaises(TimeoutError):
                    client._openai_create_with_retry({"temperature": 0})

    def test_claude_rate_limit_is_retried(self):
        client = self._client()
        client.is_gemini, client.is_claude = False, True
        client.client = Mock()
        client.client.messages.create.side_effect = [
            RuntimeError("429 rate limit"),
            SimpleNamespace(content=[SimpleNamespace(text="answer")],
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1)),
        ]
        with patch("data_preparation.utils.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            self.assertEqual(client.query_llm("question"), "answer")
        sleep.assert_called_once_with(1)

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
        with self.assertRaises(ValueError):
            self._client(max_output_tokens=-1)

    def test_timed_out_request_keeps_slot_until_network_thread_finishes(self):
        release, second_started, first_finished = threading.Event(), threading.Event(), threading.Event()
        client = self._client()
        calls = []

        def create(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "first":
                release.wait(3)
                first_finished.set()
            else:
                second_started.set()
            return "response"

        client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EVAL_REQUEST_LOCK_DIR": directory, "EVAL_MAX_INFLIGHT": "1",
        }):
            second = None
            try:
                with self.assertRaises(TimeoutError):
                    client._create_with_deadline({"model": "first"}, deadline_s=0.01)
                second = threading.Thread(target=client._create_with_deadline,
                                          args=({"model": "second"},))
                second.start()
                self.assertFalse(second_started.wait(0.15))
                release.set()
                self.assertTrue(first_finished.wait(2))
                self.assertTrue(second_started.wait(2))
                second.join(2)
                self.assertEqual(calls, ["first", "second"])
            finally:
                release.set()
                if second is not None:
                    second.join(3)

    def test_default_answer_budget_is_sent_to_qwen(self):
        client = self._client()
        client.is_gemini = client.is_claude = False
        with patch.object(client, "_create_with_deadline", return_value=self._response()) as create, \
                redirect_stdout(io.StringIO()):
            client.query_llm("offline question")
        self.assertEqual(create.call_args.args[0]["max_tokens"], 32768)

    def test_environment_budget_and_explicit_override(self):
        with patch.dict(os.environ, {"EVAL_LLM_MAX_OUTPUT_TOKENS": "16384"}):
            self.assertEqual(self._client().max_output_tokens, 16384)
            self.assertEqual(self._client(max_output_tokens=32768).max_output_tokens, 32768)
            self.assertEqual(self._client(max_output_tokens=0).max_output_tokens, 0)

    def test_dotenv_is_loaded_before_resolving_completion_budget(self):
        def load_env(**kwargs):
            os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"] = "16384"

        with patch.object(QueryLLM, "_setup_client"), patch("query_llm.load_dotenv", side_effect=load_env):
            client = QueryLLM({"models": {"llm_model": "fake-model"}})
        self.assertEqual(client.max_output_tokens, 16384)

    def test_exported_budget_is_not_overwritten_by_dotenv(self):
        from dotenv import load_dotenv

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("EVAL_LLM_MAX_OUTPUT_TOKENS=16384\n")

            def load_env(**kwargs):
                return load_dotenv(path, **kwargs)

            with patch.object(QueryLLM, "_setup_client"), patch("query_llm.load_dotenv", side_effect=load_env):
                client = QueryLLM({"models": {"llm_model": "fake-model"}})
        self.assertEqual(client.max_output_tokens, 32768)

    def test_claude_no_longer_has_a_4096_token_default(self):
        for budget, expected in ((32768, 32768), (16384, 16384), (0, 32768)):
            client = self._client(max_output_tokens=budget)
            client.is_gemini, client.is_claude = False, True
            client.client = Mock()
            client.client.messages.create.return_value = SimpleNamespace(
                content=[SimpleNamespace(text="answer")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=2),
            )
            with self.subTest(budget=budget):
                self.assertEqual(client.query_llm("question"), "answer")
                self.assertEqual(client.client.messages.create.call_args.kwargs["max_tokens"], expected)

    def test_old_global_budget_is_ignored_by_client(self):
        with patch.dict(os.environ, {"LLM_MAX_OUTPUT_TOKENS": "invalid"}):
            self.assertEqual(self._client().max_output_tokens, 32768)
            os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"] = "16384"
            self.assertEqual(self._client().max_output_tokens, 16384)

    def test_gemini_sync_and_cached_config_receive_budget(self):
        class Config(SimpleNamespace):
            def model_copy(self, *, update):
                return Config(**{**vars(self), **update})

        types = SimpleNamespace(GenerateContentConfig=Config)
        for budget in (32768, 0):
            client = self._client(max_output_tokens=budget)
            client.client = Mock()
            for cached in (False, True):
                config = Config(cached_content="offline-cache") if cached else None
                with self.subTest(budget=budget, cached=cached), patch("query_llm.genai_types", types, create=True):
                    client._gemini_generate_with_retry(contents=["offline"], config=config)
                actual = client.client.models.generate_content.call_args.kwargs.get("config")
                if budget:
                    self.assertEqual(actual.max_output_tokens, budget)
                else:
                    self.assertFalse(hasattr(actual, "max_output_tokens"))
                if cached:
                    self.assertEqual(actual.cached_content, "offline-cache")
                    self.assertFalse(hasattr(config, "max_output_tokens"), "caller config was mutated")

    def test_gemini_batch_uses_same_completion_budget(self):
        types = SimpleNamespace(GenerateContentConfig=SimpleNamespace, InlinedRequest=SimpleNamespace)
        for budget in (32768, 0):
            client = self._client(max_output_tokens=budget)
            client.is_gemini = True
            client.client = Mock()
            client.client.batches.create.return_value = SimpleNamespace(
                state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"), name="offline-batch", dest=None,
            )
            with self.subTest(budget=budget), patch("query_llm.genai_types", types, create=True), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(client.query_llm_batch(["q1", "q2"], temperature=0), [None, None])
            requests = client.client.batches.create.call_args.kwargs["src"]
            self.assertEqual(requests[0].config.temperature, 0)
            self.assertEqual(getattr(requests[0].config, "max_output_tokens", 0), budget)


class OutputBudgetConfigTests(unittest.TestCase):
    def test_defaults_overrides_and_zero(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_max_output_tokens(), 32768)
        with patch.dict(os.environ, {"EVAL_LLM_MAX_OUTPUT_TOKENS": "16384"}):
            self.assertEqual(resolve_max_output_tokens(), 16384)
            self.assertEqual(resolve_max_output_tokens(32768), 32768)
            self.assertEqual(resolve_max_output_tokens(0), 0)

    def test_invalid_budget_is_rejected(self):
        for value in (-1, "invalid"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_max_output_tokens(value)

    def test_ordered_environment_overrides_preserve_zero(self):
        env = {"EVAL_LLM_MAX_OUTPUT_TOKENS": "32768", "TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS": "16384"}
        names = ("TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS", "EVAL_LLM_MAX_OUTPUT_TOKENS")
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(resolve_max_output_tokens(env_vars=names), 16384)
            self.assertEqual(resolve_max_output_tokens(24576, env_vars=names), 24576)
            os.environ["TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS"] = "0"
            self.assertEqual(resolve_max_output_tokens(env_vars=names), 0)
            os.environ["TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS"] = ""
            self.assertEqual(resolve_max_output_tokens(env_vars=names), 32768)
            self.assertEqual(resolve_max_output_tokens(env_vars=(), default=16384), 16384)


class EvalMemoryBuilderTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"EVAL_LLM_MAX_OUTPUT_TOKENS": "32768"}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_cli_rejects_invalid_builder_settings(self):
        invalid = [("--memory_builder_timeout", "0"),
                   ("--memory_builder_timeout", "nan"),
                   ("--memory_builder_max_retries", "-1"),
                   ("--memory_builder_max_output_tokens", "-1"),
                   ("--max_output_tokens", "-1"),
                   ("--judge_max_output_tokens", "-1")]
        for flag, value in invalid:
            argv = ["run_eval.py", "--user_id", "synthU", "--run_dir", "/tmp/unused", flag, value]
            with self.subTest(flag=flag, value=value), patch.object(sys, "argv", argv), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                run_eval._parse_args()
            self.assertEqual(exc.exception.code, 2)

    def _run_build_only(self, root, error=None, *, builder_flag=True, expected_budget=24576):
        backend, run_dir = root / "backend", root / "run"
        user_dir = backend / "synthU"
        user_dir.mkdir(parents=True)
        (user_dir / "test.json").write_text("[]")
        argv = ["run_eval.py", "--user_id", "synthU", "--mode", "llm_memory",
                "--model", "fake-model", "--backend_dir", str(backend),
                "--run_dir", str(run_dir), "--build_only", "--resume",
                "--memory_builder_timeout", "600", "--memory_builder_max_retries", "4"]
        if builder_flag:
            argv += ["--memory_builder_max_output_tokens", "24576"]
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
        self.assertEqual(settings["max_output_tokens"], expected_budget)
        self.assertTrue(settings["require_content"])
        self.assertEqual(settings["response_diagnostics_path"], str(run_dir / "memory_builder_responses.jsonl"))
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

    def _args(self, *flags):
        argv = ["run_eval.py", "--user_id", "synthU", "--run_dir", "/tmp/offline-eval",
                "--mode", "llm_memory", *flags]
        with patch.object(sys, "argv", argv):
            return run_eval._parse_args()

    def test_cli_defaults_and_per_role_override(self):
        with patch.dict(os.environ, {"EVAL_LLM_MAX_OUTPUT_TOKENS": "32768"}):
            args = self._args()
            self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                              args.memory_builder_max_output_tokens), (32768, 32768, 32768))
            args = self._args("--max_output_tokens", "0")
            self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                              args.memory_builder_max_output_tokens), (0, 0, 0))
            args = self._args("--max_output_tokens", "16384", "--judge_max_output_tokens", "0",
                              "--memory_builder_max_output_tokens", "32768")
            self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                              args.memory_builder_max_output_tokens), (16384, 0, 32768))

    def test_parent_and_parallel_workers_keep_role_budgets(self):
        args = self._args("--max_output_tokens", "32768", "--judge_max_output_tokens", "0")
        with patch("query_llm.QueryLLM") as constructor:
            run_eval._build_llm_clients(args)
        self.assertEqual([c.args[0]["max_output_tokens"] for c in constructor.call_args_list], [32768, 0])
        row = {"query_id": "q1", "seq": "1", "task_type": "offline-task", "ts": "1000",
               "instance_json": "{}"}
        payload = run_eval._build_payload(row, args, Path("/tmp/offline-eval"), 1, {})
        with patch.dict(os.environ), patch("query_llm.QueryLLM") as constructor, \
                patch("evaluation.run_eval_dispatch.dispatch_single", return_value={"agent_response": "offline answer"}):
            run_eval._run_one_in_worker(payload)
        self.assertEqual([c.args[0]["max_output_tokens"] for c in constructor.call_args_list], [0, 32768])

    def test_eval_answer_and_judge_environment_overrides(self):
        os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"] = "16384"
        args = self._args()
        self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                          args.memory_builder_max_output_tokens), (16384, 16384, 16384))
        os.environ["EVAL_JUDGE_LLM_MAX_OUTPUT_TOKENS"] = "0"
        args = self._args()
        self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                          args.memory_builder_max_output_tokens), (16384, 0, 16384))
        args = self._args("--max_output_tokens", "32768", "--judge_max_output_tokens", "24576",
                          "--memory_builder_max_output_tokens", "0")
        self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                          args.memory_builder_max_output_tokens), (32768, 24576, 0))

    def test_role_environment_budgets_reach_parent_and_workers(self):
        os.environ.update(EVAL_LLM_MAX_OUTPUT_TOKENS="16384", EVAL_JUDGE_LLM_MAX_OUTPUT_TOKENS="24576")
        args = self._args()
        with patch("query_llm.QueryLLM") as constructor:
            run_eval._build_llm_clients(args)
        self.assertEqual([c.args[0]["max_output_tokens"] for c in constructor.call_args_list], [16384, 24576])
        row = {"query_id": "q1", "seq": "1", "task_type": "offline-task", "ts": "1000",
               "instance_json": "{}"}
        payload = run_eval._build_payload(row, args, Path("/tmp/offline-eval"), 1, {})
        with patch.dict(os.environ), patch("query_llm.QueryLLM") as constructor, \
                patch("evaluation.run_eval_dispatch.dispatch_single", return_value={"agent_response": "offline answer"}):
            run_eval._run_one_in_worker(payload)
        self.assertEqual([c.args[0]["max_output_tokens"] for c in constructor.call_args_list], [24576, 16384])

    def test_invalid_environment_budget_fails_before_llm_setup(self):
        for name in ("EVAL_LLM_MAX_OUTPUT_TOKENS", "EVAL_JUDGE_LLM_MAX_OUTPUT_TOKENS",
                     "TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS"):
            with self.subTest(name=name), patch.dict(os.environ, {name: "invalid"}), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                self._args()
            self.assertEqual(exc.exception.code, 2)

    def test_textual_builder_environment_is_separate_from_answer_and_judge(self):
        os.environ.update(EVAL_LLM_MAX_OUTPUT_TOKENS="16384", EVAL_JUDGE_LLM_MAX_OUTPUT_TOKENS="24576",
                          TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS="32768")
        args = self._args()
        self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                          args.memory_builder_max_output_tokens), (16384, 24576, 32768))
        os.environ["TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS"] = "0"
        args = self._args("--max_output_tokens", "32768")
        self.assertEqual(args.memory_builder_max_output_tokens, 0)
        args = self._args("--memory_builder_max_output_tokens", "16384")
        self.assertEqual(args.memory_builder_max_output_tokens, 16384)

    def test_textual_builder_environment_budget_reaches_actual_builder_client(self):
        for value in (16384, 0):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, {"TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS": str(value)}):
                result, _ = self._run_build_only(Path(directory), builder_flag=False, expected_budget=value)
            self.assertEqual(result, 0)

    def test_old_global_environment_variable_does_not_affect_any_eval_budget(self):
        with patch.dict(os.environ, {"LLM_MAX_OUTPUT_TOKENS": "invalid"}):
            args = self._args()
            self.assertEqual((args.max_output_tokens, args.judge_max_output_tokens,
                              args.memory_builder_max_output_tokens), (32768, 32768, 32768))


class StandaloneEvalBudgetTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "EVAL_LLM_MAX_OUTPUT_TOKENS": "16384",
            "EVAL_JUDGE_LLM_MAX_OUTPUT_TOKENS": "24576",
        })
        env.start()
        self.addCleanup(env.stop)

    def test_standalone_rejudge_uses_judge_environment(self):
        from scripts import rejudge_existing

        with patch.object(sys, "argv", ["rejudge", "--judge_model", "offline-model"]), \
                patch("query_llm.QueryLLM", side_effect=RuntimeError("stop before data")) as constructor:
            with self.assertRaisesRegex(RuntimeError, "stop before data"):
                rejudge_existing.main()
        self.assertEqual(constructor.call_args.args[0]["max_output_tokens"], 24576)

    def test_smoke_scripts_keep_generation_and_eval_roles_separate(self):
        from scripts import smoke_anchor_op, smoke_drift_session, smoke_sycophancy

        for module in (smoke_anchor_op, smoke_drift_session, smoke_sycophancy):
            with self.subTest(module=module.__name__), \
                    patch.object(sys, "argv", ["smoke", "--users", "offline-user"]), \
                    patch("query_llm.QueryLLM", side_effect=[Mock(), Mock(), RuntimeError("stop before data")]) as constructor:
                with self.assertRaisesRegex(RuntimeError, "stop before data"):
                    module.main()
            settings = [c.args[0] for c in constructor.call_args_list]
            self.assertNotIn("max_output_tokens", settings[0], "generation should use the default client budget")
            self.assertEqual(settings[1]["max_output_tokens"], 16384)
            self.assertEqual(settings[2]["max_output_tokens"], 24576)


if __name__ == "__main__":
    unittest.main()
