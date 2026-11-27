"""Offline regressions for the evaluation wrapper's default resume flags.

Run: python -m unittest discover -s tests -p test_run_eval_wrapper.py -v
"""

import os
import shlex
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "run_eval_wrapper.sh"
RESUME_FLAGS = ("--resume", "--retry_failed", "--retry_empty", "--prune_invalid")


class RunEvalWrapperTests(unittest.TestCase):
    def _dry_run(self, *args, mode="mem0", overrides=None):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("WRAPPER_")}
        env["WRAPPER_DRY_RUN"] = "1"
        env.update(overrides or {})
        result = subprocess.run(
            ["bash", str(WRAPPER), "--user_id", "115", "--mode", mode,
             "--run_dir", "unused-wrapper-test", *args],
            cwd=ROOT, env=env, capture_output=True, text=True, check=True, timeout=10,
        )
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("[run_eval_wrapper] python -u "))
        return shlex.split(result.stderr)[1:]

    def test_defaults_include_store_reuse_and_existing_resume_flags(self):
        for mode in ("mem0", "llm_memory", "llm_longctx", "mcp_agent", "claude_code", "codex"):
            with self.subTest(mode=mode):
                args = self._dry_run(mode=mode)
                for flag in (*RESUME_FLAGS, "--reuse_mem0_store"):
                    self.assertEqual(args.count(flag), 1)

    def test_explicit_store_reuse_is_not_duplicated(self):
        args = self._dry_run("--reuse_mem0_store")
        self.assertEqual(args.count("--reuse_mem0_store"), 1)

    def test_custom_flags_replace_the_default_flag_list(self):
        args = self._dry_run(overrides={"WRAPPER_FLAGS": " ".join(RESUME_FLAGS)})
        self.assertNotIn("--reuse_mem0_store", args)
        for flag in RESUME_FLAGS:
            self.assertEqual(args.count(flag), 1)

    def test_empty_flags_disable_all_default_resume_flags(self):
        args = self._dry_run(overrides={"WRAPPER_FLAGS": ""})
        for flag in (*RESUME_FLAGS, "--reuse_mem0_store"):
            self.assertNotIn(flag, args)


if __name__ == "__main__":
    unittest.main()
