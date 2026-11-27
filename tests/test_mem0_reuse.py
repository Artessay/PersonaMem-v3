"""Offline coverage for completed and interrupted Mem0 cache reuse."""

import copy
import csv
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import mem0_backend as mem0


class Mem0ReuseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name)
        self.store = self.run_dir / "mem0_store"
        self.db = self.store / "collection" / "u115" / "storage.sqlite"
        self.db.parent.mkdir(parents=True)
        self.db.write_bytes(b"offline saved database")
        self.rows = [{"t": 100, "app": "chatbot", "caption": "event one"},
                     {"t": 150, "app": "chatbot", "caption": "event two"}]
        self.settings = {
            "llm": {"provider": "openai", "config": {
                "model": "offline-model", "max_tokens": 32768, "api_key": "secret"}},
            "embedder": {"provider": "openai", "config": {
                "model": "offline-embedding", "api_key": "secret"}},
            "vector_store": {"config": {"embedding_model_dims": 4096}},
        }
        self.config_patch = patch.object(mem0, "_mem0_config", return_value=self.settings)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        stream_patch = patch.object(mem0, "build_global_stream", return_value=self.rows)
        self.stream = stream_patch.start()
        self.addCleanup(stream_patch.stop)
        self.backend = mem0.Mem0Backend.__new__(mem0.Mem0Backend)
        self.backend.user_id = "115"
        self.backend.store_dir = self.store
        self.backend._cache_config = mem0._cache_config(self.settings)
        self.backend.memory = Mock()
        self.backend.memory.add.return_value = {"results": []}
        self.backend.memory.get_all.return_value = {"results": [{"id": "memory"}]}

    def build(self):
        with patch.object(mem0, "_should_close_chunk", return_value=False):
            return self.backend.build(None, 200, {"builder_model": "offline-model"})

    def validate(self, **kwargs):
        return mem0.validate_reusable_store(
            self.run_dir, None, "115", kwargs.pop("t_max", 200),
            llm_deployment="offline-model", **kwargs,
        )

    def test_completed_store_reuses_without_build_calls_or_credentials_in_metadata(self):
        stats = self.build()
        state = json.loads((self.store / "build_state.json").read_text())
        self.assertEqual(state["status"], "complete")
        self.assertNotIn("secret", json.dumps(state))
        before = self.db.read_bytes()
        calls = self.backend.memory.add.call_count
        self.assertEqual(self.validate(), {**stats, "reused_store": True,
                                         "completed_at": state["completed_at"]})
        self.assertEqual(self.backend.memory.add.call_count, calls)
        self.assertEqual(self.db.read_bytes(), before)

    def test_failed_build_is_not_reused_or_deleted(self):
        self.backend.memory.add.side_effect = TimeoutError("offline timeout")
        with self.assertRaises(TimeoutError):
            self.build()
        state = json.loads((self.store / "build_state.json").read_text())
        self.assertEqual(state["status"], "building")
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "incomplete"):
            self.validate()
        self.assertEqual(self.db.read_bytes(), b"offline saved database")

    def test_changed_model_embeddings_chunks_history_and_timeline_are_rejected(self):
        self.build()
        for section, key, value in (("llm", "model", "different-model"),
                                    ("embedder", "model", "different-embedding")):
            changed = copy.deepcopy(self.settings)
            changed[section]["config"][key] = value
            with self.subTest(section=section), patch.object(mem0, "_mem0_config", return_value=changed):
                with self.assertRaisesRegex(mem0.Mem0ReuseError, "settings changed"):
                    self.validate()
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "chunking settings changed"):
            self.validate(cfg={"chunk_k": 1})
        with patch.object(mem0, "build_global_stream", return_value=[{"t": 100, "caption": "changed"}]):
            with self.assertRaisesRegex(mem0.Mem0ReuseError, "history changed"):
                self.validate()
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "does not cover"):
            self.validate(t_max=201)
        self.assertTrue(self.db.exists())

    def test_complete_store_covers_earlier_queries(self):
        self.build()
        self.stream.reset_mock()
        self.assertTrue(self.validate(t_max=160)["reused_store"])
        self.stream.assert_called_once_with(None, "115", 200)

    def test_corrupt_metadata_and_missing_database_fail_without_rebuilding(self):
        self.build()
        (self.store / "build_state.json").write_text("not json")
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "unreadable"):
            self.validate()
        self.assertTrue(self.db.exists())
        self.db.rename(self.db.with_suffix(".backup"))
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "database is missing"):
            self.validate()
        self.assertFalse(self.db.exists())

    def write_legacy_summary(self):
        now = dt.datetime.now(dt.timezone.utc)
        os.utime(self.db, (now.timestamp() - 60, now.timestamp() - 60))
        (self.run_dir / "summary.json").write_text(json.dumps({
            "user_id": "115", "mode": "mem0", "model": "offline-model",
            "generated_at": now.isoformat(), "persona_totals": {
                "memory_build_events": 2, "memory_build_chunks": 1, "memory_build_memories": 1,
            },
        }))
        with (self.run_dir / "results.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["query_id", "ts"])
            writer.writeheader()
            writer.writerow({"query_id": "last-query", "ts": 199})
        return now

    def test_verified_legacy_store_is_reused_with_a_warning(self):
        self.write_legacy_summary()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertTrue(self.validate()["reused_store"])
        self.assertIn("original embedding settings", output.getvalue())
        self.assertFalse((self.store / "build_state.json").exists())

    def test_legacy_store_modified_after_summary_is_not_reused(self):
        now = self.write_legacy_summary()
        os.utime(self.db, (now.timestamp() + 60, now.timestamp() + 60))
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "modified after"):
            self.validate()
        self.assertTrue(self.db.exists())

    def test_legacy_store_without_completion_evidence_is_not_reused(self):
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "completion cannot be verified"):
            self.validate()
        self.assertTrue(self.db.exists())

    def test_summary_refresh_does_not_make_an_interrupted_legacy_store_complete(self):
        now = self.write_legacy_summary()
        summary_path = self.run_dir / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["memory_store_completed_at"] = summary["generated_at"]
        summary["generated_at"] = (now + dt.timedelta(seconds=120)).isoformat()
        summary_path.write_text(json.dumps(summary))
        os.utime(self.db, (now.timestamp() + 60, now.timestamp() + 60))
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "modified after"):
            self.validate()

    def test_interrupted_metadata_write_preserves_the_previous_completion_marker(self):
        self.build()
        target = self.store / "build_state.json"
        before = target.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("offline interrupted write")):
            with self.assertRaises(OSError):
                mem0._write_build_state(self.store, {"status": "building"})
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(list(self.store.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
