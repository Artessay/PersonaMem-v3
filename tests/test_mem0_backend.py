"""Offline regressions for mem0 native embeddings and extraction budgets.

Run: python -m unittest discover -s tests -p test_mem0_backend.py -v
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.mem0_backend import (
    DEFAULT_MEM0_LLM_MAX_OUTPUT_TOKENS,
    _azure_env,
    _embedder_config,
    _guard_empty_llm_response,
    _install_api_retries,
    _llm_config,
    _mem0_config,
)


class Mem0ConfigTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "OPENAI_API_KEY": "offline-test-key",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
            "MEM0_EMBEDDING_MODEL": "qwen3_embedding_8b",
            "MEM0_EMBEDDING_DIMS": "4096",
            "MEM0_LLM_MODEL": "Qwen3.8-27B-astra",
        }, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_native_dimensions_size_qdrant_but_are_not_sent_to_api(self):
        cfg = _mem0_config(Path("/tmp/offline-mem0-store"), "offline-user")
        self.assertEqual(cfg["vector_store"]["config"]["embedding_model_dims"], 4096)
        self.assertEqual(cfg["embedder"]["config"]["model"], "qwen3_embedding_8b")
        self.assertNotIn("embedding_dims", cfg["embedder"]["config"])

    def test_default_extraction_budget_allows_reasoning_and_json(self):
        cfg = _llm_config(_azure_env(), None)
        self.assertEqual(cfg["config"]["max_tokens"], DEFAULT_MEM0_LLM_MAX_OUTPUT_TOKENS)
        self.assertEqual(cfg["config"]["model"], "Qwen3.8-27B-astra")

    def test_custom_extraction_budget_and_explicit_model(self):
        os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"] = "16384"
        cfg = _llm_config(_azure_env(), "explicit-model")
        self.assertEqual(cfg["config"]["max_tokens"], 16384)
        self.assertEqual(cfg["config"]["model"], "explicit-model")

    def test_azure_keeps_its_provider_and_uses_the_same_budget(self):
        os.environ.update({
            "AZURE_OPENAI_KEY": "offline-azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
            "AZURE_OPENAI_API_VERSION": "offline-version",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "azure-model",
            "MEM0_LLM_MAX_OUTPUT_TOKENS": "4096",
        })
        cfg = _llm_config(_azure_env(), None)
        self.assertEqual(cfg["provider"], "azure_openai")
        self.assertEqual(cfg["config"]["max_tokens"], 4096)
        self.assertEqual(cfg["config"]["model"], "azure-model")

    def test_invalid_extraction_budget_is_rejected(self):
        for value in ("-1", "invalid"):
            with self.subTest(value=value):
                os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"] = value
                with self.assertRaises(ValueError):
                    _llm_config(_azure_env(), None)

    def test_shared_budget_and_mem0_specific_override(self):
        os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"] = "32768"
        self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 32768)
        os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"] = "16384"
        self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 16384)
        os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"] = "0"
        self.assertIsNone(_llm_config(_azure_env(), None)["config"]["max_tokens"])
        del os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"]
        os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"] = "0"
        self.assertIsNone(_llm_config(_azure_env(), None)["config"]["max_tokens"])

    def test_installed_mem0_llm_preserves_large_or_unset_completion_budget(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "MEM0_DIR": directory, "MEM0_TELEMETRY": "False",
        }):
            try:
                from mem0.llms.openai import OpenAILLM
            except ImportError:
                self.skipTest("mem0ai is not installed")
            for budget in ("32768", "0"):
                os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"] = budget
                cfg = _llm_config(_azure_env(), None)["config"]
                with self.subTest(budget=budget), patch("mem0.llms.openai.OpenAI") as client:
                    create = client.return_value.chat.completions.create
                    create.return_value = SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content='{"memory": []}'))])
                    llm = OpenAILLM(cfg)
                    self.assertEqual(llm.generate_response(messages=[]), '{"memory": []}')
                    expected = int(budget) or None
                    self.assertEqual(create.call_args.kwargs.get("max_tokens"), expected)

    def test_installed_embedder_omits_dimensions_for_single_and_batch_requests(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "MEM0_DIR": directory, "MEM0_TELEMETRY": "False",
        }):
            try:
                from mem0.configs.embeddings.base import BaseEmbedderConfig
                from mem0.embeddings.openai import OpenAIEmbedding
            except ImportError:
                self.skipTest("mem0ai is not installed")
            cfg, dims = _embedder_config(_azure_env())
            response = SimpleNamespace(data=[
                SimpleNamespace(index=0, embedding=[0.0] * dims),
            ])
            with patch("mem0.embeddings.openai.OpenAI") as client:
                create = client.return_value.embeddings.create
                create.return_value = response
                embedder = OpenAIEmbedding(BaseEmbedderConfig(**cfg["config"]))
                for action in ("add", "search", "update"):
                    with self.subTest(action=action):
                        vector = embedder.embed("offline\ntest", action)
                        self.assertEqual(len(vector), dims)
                        self.assertNotIn("dimensions", create.call_args.kwargs)
                        self.assertEqual(create.call_args.kwargs["input"], ["offline test"])
                vectors = embedder.embed_batch(["offline\ntest"], "add")
                self.assertEqual(len(vectors[0]), dims)
                self.assertNotIn("dimensions", create.call_args.kwargs)

    def test_mem0_override_wins_over_eval_default(self):
        os.environ.update(EVAL_LLM_MAX_OUTPUT_TOKENS="16384",
                          MEM0_LLM_MAX_OUTPUT_TOKENS="0")
        self.assertIsNone(_llm_config(_azure_env(), None)["config"]["max_tokens"])
        del os.environ["MEM0_LLM_MAX_OUTPUT_TOKENS"]
        self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 16384)
        del os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"]
        self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 32768)

    def test_removed_legacy_budget_is_ignored(self):
        for value in ("24576", "0", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, {"MEM0_LLM_MAX_TOKENS": value}):
                self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 32768)
                with patch.dict(os.environ, {"EVAL_LLM_MAX_OUTPUT_TOKENS": "16384"}):
                    self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 16384)
                with patch.dict(os.environ, {"MEM0_LLM_MAX_OUTPUT_TOKENS": "0"}):
                    self.assertIsNone(_llm_config(_azure_env(), None)["config"]["max_tokens"])

    def test_removed_global_variable_and_textual_override_do_not_affect_mem0(self):
        os.environ.update(LLM_MAX_OUTPUT_TOKENS="invalid", TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS="0")
        self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 32768)
        os.environ["EVAL_LLM_MAX_OUTPUT_TOKENS"] = "16384"
        self.assertEqual(_llm_config(_azure_env(), None)["config"]["max_tokens"], 16384)


class Mem0ResponseGuardTests(unittest.TestCase):
    def test_empty_output_fails_instead_of_becoming_zero_memories(self):
        for value in (None, "", " \n "):
            with self.subTest(value=value):
                llm = SimpleNamespace(generate_response=Mock(return_value=value))
                _guard_empty_llm_response(llm)
                with self.assertRaisesRegex(RuntimeError, "MEM0_LLM_MAX_OUTPUT_TOKENS"):
                    llm.generate_response(messages=[], response_format={"type": "json_object"})

    def test_valid_empty_fact_list_is_still_allowed(self):
        response = '{"memory": []}'
        generate = Mock(return_value=response)
        llm = SimpleNamespace(generate_response=generate)
        _guard_empty_llm_response(llm)
        self.assertEqual(llm.generate_response(messages=[]), response)
        generate.assert_called_once_with(messages=[])

    def test_provider_errors_propagate(self):
        llm = SimpleNamespace(generate_response=Mock(side_effect=ValueError("provider unavailable")))
        _guard_empty_llm_response(llm)
        with self.assertRaisesRegex(ValueError, "provider unavailable"):
            llm.generate_response(messages=[])


class Mem0ApiRetryTests(unittest.TestCase):
    def _memory(self, llm_effects, embed_effects=()):
        llm = SimpleNamespace(generate_response=Mock(side_effect=list(llm_effects)))
        embedder = SimpleNamespace(embed=Mock(side_effect=list(embed_effects)),
                                   embed_batch=Mock(return_value=[[0.0]]))
        return SimpleNamespace(llm=llm, embedding_model=embedder)

    def test_rate_limited_llm_backs_off_then_succeeds(self):
        error = RuntimeError("Error code: 429 - concurrent or qps limit exceeded")
        memory, failures = self._memory([error] * 8 + ['{"memory": []}']), []
        _install_api_retries(memory, failures)
        with patch("data_preparation.utils.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            self.assertEqual(memory.llm.generate_response(messages=[]), '{"memory": []}')
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2, 4, 8, 16, 32, 64, 128])
        self.assertEqual(failures, [])

    def test_exhausted_embedding_retries_are_recorded_for_rollback(self):
        error = RuntimeError("429 too many requests")
        memory, failures = self._memory([], [error] * 9), []
        _install_api_retries(memory, failures)
        with patch("data_preparation.utils.time.sleep"), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "too many requests"):
                memory.embedding_model.embed("text", "add")
        self.assertEqual(memory.embedding_model.embed.__wrapped__.call_count, 9)
        self.assertEqual(len(failures), 1)

    def test_permanent_error_is_not_retried(self):
        memory, failures = self._memory([ValueError("401 invalid key")]), []
        _install_api_retries(memory, failures)
        with patch("data_preparation.utils.time.sleep") as sleep:
            with self.assertRaises(ValueError):
                memory.llm.generate_response(messages=[])
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
