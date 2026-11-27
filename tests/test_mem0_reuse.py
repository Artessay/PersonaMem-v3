"""Offline coverage for completed and interrupted Mem0 cache reuse."""

import copy
import csv
import datetime as dt
import io
import json
import os
import sqlite3
import sys
import threading
from types import SimpleNamespace
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import mem0_backend as mem0


class FakeStore:
    """In-memory stand-in for mem0's qdrant store (list/update/delete/insert)."""

    def __init__(self):
        self.points = {}

    def insert(self, vectors, ids, payloads):
        for point_id, payload in zip(ids, payloads):
            self.points[str(point_id)] = dict(payload)

    def update(self, vector_id, vector=None, payload=None):
        self.points[str(vector_id)].update(payload or {})

    def delete(self, vector_id):
        self.points.pop(str(vector_id), None)

    def list(self, filters=None, top_k=100):
        def match(payload):
            for key, want in (filters or {}).items():
                have = payload.get(key)
                if isinstance(want, dict):
                    if have is None:
                        return False
                    if "gte" in want and have < want["gte"]:
                        return False
                    if "gt" in want and have <= want["gt"]:
                        return False
                elif have != want:
                    return False
            return True
        return ([SimpleNamespace(id=i, payload=dict(p)) for i, p in self.points.items() if match(p)], None)


class FakeMemory:
    """Records adds like mem0: one memory per chunk + rolling message context."""

    def __init__(self):
        self.vector_store = FakeStore()
        self.entity_store = FakeStore()
        conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        conn.execute("CREATE TABLE history (id TEXT, memory_id TEXT)")
        conn.execute("CREATE TABLE messages (id TEXT, session_scope TEXT, role TEXT, "
                      "content TEXT, name TEXT, created_at TEXT)")
        self.db = SimpleNamespace(connection=conn, _lock=threading.Lock(),
                                  get_last_messages=self._last_messages)
        self.add = Mock(side_effect=self._add)
        self.get_all = Mock(side_effect=lambda **_: {"results": list(self.vector_store.points)})
        self.counter = 0

    def _last_messages(self, scope, limit=10):
        rows = self.db.connection.execute(
            "SELECT role, content, name, created_at FROM messages WHERE session_scope = ? "
            "ORDER BY created_at", (scope,)).fetchall()[-limit:]
        return [{"role": r, "content": c, "name": n, "created_at": t} for r, c, n, t in rows]

    def _add(self, messages, metadata, infer, user_id):
        self.counter += 1
        memory_id = f"m{self.counter}"
        self.vector_store.insert([None], [memory_id], [{**metadata, "user_id": user_id}])
        self.entity_store.insert([None], [f"e{self.counter}"],
                                 [{"user_id": user_id, "linked_memory_ids": [memory_id]}])
        self.db.connection.execute("INSERT INTO history VALUES (?, ?)", (memory_id, memory_id))
        for i, message in enumerate(messages):
            self.db.connection.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                (f"{memory_id}-{i}", f"user_id={user_id}", message["role"], message["content"],
                 None, f"{self.counter:04d}-{i:02d}"))
        return {"results": [{"id": memory_id, "event": "ADD"}]}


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
        self.backend.memory = FakeMemory()
        self.backend._api_failures = []

    def build(self, *, chunked=False, resume=False):
        with patch.object(mem0, "_should_close_chunk", return_value=chunked):
            return self.backend.build(None, 200, {"builder_model": "offline-model"}, resume=resume)

    def chunks_on_disk(self):
        return sorted(p[mem0.CHUNK_KEY] for p in self.backend.memory.vector_store.points.values())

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
        with self.assertRaisesRegex(RuntimeError, "--resume") as exc:
            self.build()
        self.assertIsInstance(exc.exception.__cause__, TimeoutError)
        state = json.loads((self.store / "build_state.json").read_text())
        self.assertEqual(state["status"], "building")
        with self.assertRaisesRegex(mem0.Mem0ReuseError, "incomplete"):
            self.validate()
        self.assertEqual(self.db.read_bytes(), b"offline saved database")

    def fail_second_chunk_after_partial_write(self):
        memory = self.backend.memory
        real_add = memory._add

        def add(*args, **kwargs):
            result = real_add(*args, **kwargs)
            if memory.counter == 2:
                raise RuntimeError("Error code: 429 - concurrent or qps limit exceeded")
            return result

        memory.add.side_effect = add

    def test_failed_chunk_is_rolled_back_and_resume_continues(self):
        self.fail_second_chunk_after_partial_write()
        with self.assertRaisesRegex(RuntimeError, "chunk 2/2"):
            self.build(chunked=True)
        memory = self.backend.memory
        self.assertEqual(self.chunks_on_disk(), [0])
        self.assertEqual(list(memory.entity_store.points), ["e1"])
        self.assertEqual(memory.db.connection.execute("SELECT memory_id FROM history").fetchall(), [("m1",)])
        self.assertEqual([m["content"] for m in memory.db.get_last_messages("user_id=115")],
                         [mem0._render_event_line(self.rows[0])])
        state = mem0.read_build_state(self.run_dir)
        self.assertEqual((state["status"], state["completed_chunks"], state["n_chunks_total"]),
                         ("building", 1, 2))
        planned, reason = self.plan()
        self.assertEqual((planned.t_max, planned.completed_chunks, reason), (200, 1, ""))

        memory.add.side_effect = memory._add
        stats = self.build(chunked=True, resume=True)
        self.assertEqual(memory.add.call_count, 3)
        self.assertEqual(self.chunks_on_disk(), [0, 1])
        self.assertEqual(stats["n_chunks"], 2)
        self.assertEqual(self.validate()["reused_store"], True)

    def test_resume_removes_a_chunk_written_before_a_hard_kill(self):
        self.build(chunked=True)
        state = mem0.read_build_state(self.run_dir)
        state.update(status="building", completed_chunks=1,
                     context_messages=state["context_messages"][:1])
        mem0._write_build_state(self.store, state)
        stats = self.build(chunked=True, resume=True)
        self.assertEqual(self.chunks_on_disk(), [0, 1])
        self.assertEqual(stats["n_memories"], 2)
        self.assertEqual(len(self.backend.memory.entity_store.points), 2)

    def make_legacy(self, completed):
        """Rewrite the store/state as an old build that finished `completed` chunks."""
        state = json.loads((self.store / "build_state.json").read_text())
        for key in ("resumable", "n_chunks_total", "completed_chunks", "context_messages"):
            state.pop(key, None)
        state.update(status="building", stats={**state["stats"], "n_chunks": completed})
        mem0._write_build_state(self.store, state)
        for payload in self.backend.memory.vector_store.points.values():
            payload.pop(mem0.CHUNK_KEY, None)
        self.backend.memory.db.connection.execute("DELETE FROM messages")

    def plan(self, t_max=200, chunked=True):
        with patch.object(mem0, "_should_close_chunk", return_value=chunked):
            return mem0.plan_resume(self.run_dir, None, "115", t_max, llm_deployment="offline-model",
                                    cfg={"builder_model": "offline-model"})

    def test_legacy_store_reuses_its_finished_chunks(self):
        self.build(chunked=True)
        self.make_legacy(completed=1)
        plan, reason = self.plan()
        self.assertEqual(reason, "")
        self.assertTrue(plan.legacy)
        self.assertEqual((plan.completed_chunks, plan.t_max), (1, 200))
        self.assertEqual(plan.chunk_timestamps, [100])
        self.assertEqual([m["content"] for m in plan.context_messages],
                         [mem0._render_event_line(self.rows[0])])

        calls = self.backend.memory.add.call_count
        self.build(chunked=True, resume=plan)
        self.assertEqual(self.backend.memory.add.call_count, calls + 1)
        self.assertEqual(self.chunks_on_disk(), [0, 1])
        self.assertEqual(len(self.backend.memory.vector_store.points), 2)
        self.assertTrue(self.validate()["reused_store"])

    def test_legacy_store_drops_only_the_unfinished_chunk(self):
        self.rows[:] = [{"t": 100 + 10 * i, "app": "chatbot", "caption": f"e{i}"} for i in range(3)]
        self.build(chunked=True)
        memory = self.backend.memory
        self.make_legacy(completed=2)
        # The third chunk was written but never counted (crash before the checkpoint).
        memory._add([{"role": "user", "content": "partial"}], {"ts": 120}, True, "115")
        self.assertEqual(len(memory.vector_store.points), 4)

        plan, _ = self.plan()
        self.assertEqual(plan.completed_chunks, 2)
        self.build(chunked=True, resume=plan)
        self.assertEqual(sorted(payload["ts"] for payload in memory.vector_store.points.values()),
                         [100, 110, 120])
        self.assertEqual(self.chunks_on_disk(), [0, 1, 2])

    def test_legacy_chunks_sharing_a_timestamp_are_rebuilt_together(self):
        self.rows[:] = [{"t": 100, "app": "chatbot", "caption": "e0"},
                        {"t": 100, "app": "chatbot", "caption": "e1"}]
        self.build(chunked=True)
        self.make_legacy(completed=1)
        plan, _ = self.plan()
        self.assertEqual(plan.completed_chunks, 0)
        self.build(chunked=True, resume=plan)
        self.assertEqual(len(self.backend.memory.vector_store.points), 2)
        self.assertEqual(self.chunks_on_disk(), [0, 1])

    def test_legacy_progress_beyond_the_plan_is_not_reused(self):
        self.build(chunked=True)
        state = json.loads((self.store / "build_state.json").read_text())
        for key in ("resumable", "n_chunks_total", "completed_chunks", "context_messages"):
            state.pop(key, None)
        state.update(status="building", stats={**state["stats"], "n_chunks": 99})
        mem0._write_build_state(self.store, state)
        planned, reason = self.plan()
        self.assertIsNone(planned)
        self.assertIn("invalid chunk progress", reason)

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
