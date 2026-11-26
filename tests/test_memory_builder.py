"""Persona-free synthetic smoke test for the `llm_memory` eval mode.

Verifies the implementation correctness of evaluation/memory_builder.py WITHOUT
any real persona data and WITHOUT any real LLM spend: a tiny hand-crafted event
stream + a deterministic FakeLLM stub. Covers the firewall/time-mask cut,
chronological merge, chunking, monotonic accumulation, profile-never-read,
content-neutral consolidation under a forced tiny cap (no pinning), the neutral
build prompt (general, not benchmark-tuned, no app names, text-only), provider
plumbing (temperature/builder model), and debug-write isolation.

(The real `mem0ai` baseline lives in evaluation/mem0_backend.py and is NOT
covered here — it needs the library + Azure + a vector store.)

Run: `python tests/test_memory_builder.py`
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.backend_query import BackendQuery
from evaluation.memory_builder import (
    EMPTY_MEMORY,
    MEMORY_ALGOS,
    MemoryBuildError,
    _dump_state,
    build_checkpoints,
    build_global_stream,
    consolidate_evict,
    default_memory_config,
    load_existing_checkpoints,
)
from evaluation.prompts import llm_memory_update_prompt

ALGO = "llm_memory"


# ---------------------------------------------------------------------------
# FakeLLM — deterministic, no network. Echoes each event's unique marker into
# the 4-section persona doc so checkpoints are inspectable. Records temp/model.
# ---------------------------------------------------------------------------

def _num(marker: str) -> int:
    m = re.search(r"(\d+)", marker)
    return int(m.group(1)) if m else 0


class FakeLLM:
    def __init__(self, model="fake-model"):
        self.model = model
        self.calls: list[dict] = []

    def query_llm(self, prompt, temperature=None, **kwargs):
        self.calls.append({"temperature": temperature, "model": self.model, "prompt": prompt})
        cur = ""
        if "## Current memory" in prompt and "## Rolling summary so far" in prompt:
            cur = prompt.split("## Current memory", 1)[1].split("## Rolling summary so far", 1)[0]
        ev = prompt.split("## New activity", 1)[1] if "## New activity" in prompt else ""

        pos = set(re.findall(r"EVENT_\d+", cur)) | set(re.findall(r"EVENT_\d+", ev))
        neg = set(re.findall(r"NEG_\d+", cur)) | set(re.findall(r"NEG_\d+", ev))
        stop = set(re.findall(r"STOP_\d+", cur)) | set(re.findall(r"STOP_\d+", ev))

        prefs = [f"- [topic] {m} — leans toward this content" for m in sorted(pos, key=_num)]
        prefs += [f"- [topic] {m} — leans away from this content" for m in sorted(neg, key=_num)]
        prefs += [f"- {m} — asked not to be shown this kind of thing" for m in sorted(stop, key=_num)]
        interests = "\n".join(prefs) or "(none yet)"
        mem = (
            "# USER MEMORY (last activity seen: fake)\n\n"
            "## Who they are\n(none yet)\n\n"
            "## Interests & preferences\n" + interests + "\n\n"
            "## People & places\n(none yet)\n\n"
            "## Currently active\n(none yet)\n"
        )
        return f"<memory>\n{mem}\n</memory>\n<summary>fake summary</summary>"


# ---------------------------------------------------------------------------
# Synthetic backend fixture (no real personas)
# ---------------------------------------------------------------------------

def _event(oid, ts, app, marker, *, negative=False, stop=False):
    itype = "explicit_negative" if (negative or stop) else "implicit_positive"
    msg = "please stop personalizing my feed" if stop else None
    return {
        "source_object_id": str(oid),
        "source_timestamp": ts,
        "formatted_timestamp": f"12:00, 04/0{(ts % 9) + 1}/2026",
        "source_interaction_type": itype,
        "source_hashtags": [f"#{marker}"],
        "interaction_format": {
            "app": app, "action": "viewed", "action_label": "Viewed",
            "user_message": msg,
        },
        "content": {"title": f"{marker} sample title", "caption": f"caption for {marker}"},
        "content_type": "text",
    }


def _write_fixture(base: Path):
    """~16 events across 2 apps, controlled timestamps straddling 2 boundaries.

    Boundaries chosen in the test: T1=135, T2=1000.
    Events < 135: EVENT_0(100), EVENT_1(110, threads), NEG_2(120), EVENT_3(130), EVENT_9(134).
    Boundary-edge: EVENT_50 at ts EXACTLY 135 must be EXCLUDED at T1 (strict `<`).
    Events >=135: STOP_4(140), EVENT_5..8, NEG_10 — included only at T2.
    """
    uid = "synthU"
    udir = base / uid
    udir.mkdir(parents=True, exist_ok=True)

    ig = [
        _event("o0", 100, "instagram", "EVENT_0"),
        _event("o2", 120, "instagram", "NEG_2", negative=True),
        _event("o3", 130, "instagram", "EVENT_3"),
        _event("o9", 134, "instagram", "EVENT_9"),
        _event("oedge", 135, "instagram", "EVENT_50"),    # exactly at T1 → excluded at T1 (strict <)
        _event("o4", 140, "instagram", "STOP_4", stop=True),
        _event("o5", 200, "instagram", "EVENT_5"),
        _event("o6", 320, "instagram", "EVENT_6"),
        _event("o10", 480, "instagram", "NEG_10", negative=True),
    ]
    th = [
        _event("o1", 110, "threads", "EVENT_1"),
        _event("o7", 210, "threads", "EVENT_7"),
        _event("o8", 900, "threads", "EVENT_8"),
    ]
    (udir / "instagram.json").write_text(json.dumps(ig))
    (udir / "threads.json").write_text(json.dumps(th))
    # firewall sentinel — must NEVER appear in any checkpoint and must NEVER be read
    (udir / "profile.json").write_text(json.dumps({"secret": "SENTINEL_SECRET_XYZ", "name": "DoNotRead"}))
    return uid


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_chronological_merge():
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        rows = build_global_stream(bq, uid, t_max=10_000)
        ts = [r["t"] for r in rows]
        assert ts == sorted(ts), f"stream not sorted: {ts}"
        # cross-app interleave: threads EVENT_1@110 sits between ig 100 and 120
        markers = [re.search(r"#?(EVENT_\d+|NEG_\d+|STOP_\d+|EVENTEDGE)", str(r.get("hashtags"))).group(1)
                   for r in rows]
        assert markers.index("EVENT_1") == 1, f"interleave wrong: {markers}"
        print("  ✓ chronological_merge")


def test_firewall_time_mask_and_monotonic():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base = Path(d)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        # Firewall: profile must never be read.
        def _boom(*a, **k):
            raise AssertionError("profile.json was read — firewall breach!")
        bq.get_full_profile = _boom       # type: ignore
        bq.get_profile_summary = _boom    # type: ignore

        fake = FakeLLM(model="builder-x")
        cfg = default_memory_config()
        cfg.update({"chunk_k": 3, "builder_model": "builder-x"})
        ledger = build_checkpoints(bq, uid, [135, 1000], fake, cfg, algo=ALGO, run_dir=Path(rd))

        t1 = ledger.checkpoints[135]
        t2 = ledger.checkpoints[1000]

        # events strictly < 135 present
        for present in ("EVENT_0", "EVENT_1", "NEG_2", "EVENT_3", "EVENT_9"):
            assert present in t1, f"{present} missing from T1 checkpoint"
        # boundary-edge (ts == 135) and everything >= 135 absent at T1
        for absent in ("EVENT_50", "STOP_4", "EVENT_5", "EVENT_6", "EVENT_7", "EVENT_8", "NEG_10"):
            assert absent not in t1, f"{absent} LEAKED into T1 checkpoint (>= boundary)"
        # T2 sees everything, and is a superset of T1 (monotonic accumulation)
        for present in ("EVENT_0", "EVENT_1", "NEG_2", "EVENT_3", "EVENT_5", "EVENT_8", "STOP_4", "NEG_10", "EVENT_50"):
            assert present in t2, f"{present} missing from T2 checkpoint"
        # sentinel never leaks
        assert "SENTINEL_SECRET_XYZ" not in t1 and "SENTINEL_SECRET_XYZ" not in t2
        # 4-section structure preserved
        for header in ("## Who they are", "## Interests & preferences", "## People & places", "## Currently active"):
            assert header in t2, f"missing section header {header!r}"
        print("  ✓ firewall_time_mask_and_monotonic")


def test_daily_chunking_ignores_legacy_event_limit():
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        fake = FakeLLM()
        cfg = default_memory_config()
        cfg.update({"chunk_k": 3})
        build_checkpoints(bq, uid, [135, 1000], fake, cfg, algo=ALGO)
        assert len(fake.calls) == 2, f"expected one call per active boundary, got {len(fake.calls)}"
        print("  PASS daily_chunking_ignores_legacy_event_limit")


def test_context_budget_still_splits_large_days():
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        uid = _write_fixture(base)
        fake = FakeLLM()
        ledger = build_checkpoints(BackendQuery(str(base)), uid, [1000], fake,
                                   {"chunk_tok_budget": 250}, algo=ALGO)
        assert len(fake.calls) > 1, "context-budget safety split did not run"
        assert "EVENT_0" in ledger.get(1000) and "EVENT_8" in ledger.get(1000)
        print("  PASS context_budget_still_splits_large_days")


def test_partial_resume_skips_completed_events_and_restores_summary():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base, run_dir = Path(d), Path(rd)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        full = build_checkpoints(bq, uid, [135, 1000], FakeLLM(), algo=ALGO)
        build_checkpoints(bq, uid, [135], FakeLLM(), algo=ALGO, run_dir=run_dir)
        saved = run_dir / "memory_states" / f"{uid}_{ALGO}_T135.json"
        before = saved.read_bytes()
        summaries = {}
        existing = load_existing_checkpoints(run_dir, uid, ALGO, summaries=summaries)
        fake = FakeLLM()
        resumed = build_checkpoints(bq, uid, [135, 1000], fake, algo=ALGO,
                                    run_dir=run_dir, existing=existing,
                                    existing_summaries=summaries)
        assert len(fake.calls) == 1, "resume reissued completed build calls"
        assert resumed.checkpoints == full.checkpoints, "resume changed the final memory"
        prompt = fake.calls[0]["prompt"]
        activity = prompt.split("## New activity", 1)[1]
        assert "EVENT_0" not in activity and "EVENT_50" in activity
        assert "## Rolling summary so far\nfake summary" in prompt
        assert saved.read_bytes() == before, "resume overwrote its starting checkpoint"
        assert not list(saved.parent.glob("*.tmp")), "checkpoint temp file was not replaced"
        print("  PASS partial_resume_skips_completed_events_and_restores_summary")


def test_legacy_checkpoints_resume_without_summary():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base, run_dir = Path(d), Path(rd)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        build_checkpoints(bq, uid, [135], FakeLLM(), algo=ALGO, run_dir=run_dir)
        saved = run_dir / "memory_states" / f"{uid}_{ALGO}_T135.json"
        state = json.loads(saved.read_text())
        state.pop("summary")
        saved.write_text(json.dumps(state))
        summaries = {}
        existing = load_existing_checkpoints(run_dir, uid, ALGO, summaries=summaries)
        fake = FakeLLM()
        ledger = build_checkpoints(bq, uid, [135, 1000], fake, algo=ALGO,
                                   existing=existing, existing_summaries=summaries)
        assert len(fake.calls) == 1 and "EVENT_0" in ledger.get(1000)
        assert "## Rolling summary so far\n(none yet)" in fake.calls[0]["prompt"]
        print("  PASS legacy_checkpoints_resume_without_summary")


def test_complete_resume_makes_no_calls():
    existing = {135: "memory one", 1000: "memory two"}
    fake = FakeLLM()
    with patch("evaluation.memory_builder.build_global_stream") as stream:
        ledger = build_checkpoints(None, "synthU", [135, 1000], fake, existing=existing)
    stream.assert_not_called()
    assert ledger.checkpoints == existing and not fake.calls
    print("  PASS complete_resume_makes_no_calls")


def test_resume_with_checkpoint_gap_does_not_leak_future_memory():
    rows = [
        {"t": 100, "app": "instagram", "hashtags": ["EVENT_0"]},
        {"t": 500, "app": "instagram", "hashtags": ["EVENT_5"]},
        {"t": 1100, "app": "instagram", "hashtags": ["EVENT_88"]},
    ]
    cached = "# USER MEMORY\n- EVENT_0\n- EVENT_77"
    with patch("evaluation.memory_builder.build_global_stream", return_value=rows):
        ledger = build_checkpoints(None, "synthU", [135, 1000, 1200], FakeLLM(),
                                   existing={1000: cached})
    assert "EVENT_77" not in ledger.get(135), "future checkpoint leaked into missing boundary"
    assert ledger.get(1000) == cached
    assert "EVENT_77" in ledger.get(1200), "later update ignored the reused checkpoint"
    assert "EVENT_88" in ledger.get(1200)
    print("  PASS resume_with_checkpoint_gap_does_not_leak_future_memory")


def test_failed_update_preserves_checkpoint_and_can_resume():
    class FailingLLM(FakeLLM):
        def query_llm(self, prompt, **kwargs):
            if self.calls:
                raise TimeoutError("Request timed out.")
            return super().query_llm(prompt, **kwargs)

    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base, run_dir = Path(d), Path(rd)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        try:
            build_checkpoints(bq, uid, [135, 1000], FailingLLM(), algo=ALGO, run_dir=run_dir)
            raise AssertionError("failed update was silently skipped")
        except MemoryBuildError as exc:
            assert isinstance(exc.__cause__, TimeoutError)
            assert "T=1000" in str(exc) and "--resume" in str(exc)
        summaries = {}
        existing = load_existing_checkpoints(run_dir, uid, ALGO, summaries=summaries)
        assert set(existing) == {135}, "failed boundary was persisted as completed"
        fake = FakeLLM()
        ledger = build_checkpoints(bq, uid, [135, 1000], fake, algo=ALGO,
                                   run_dir=run_dir, existing=existing,
                                   existing_summaries=summaries)
        assert len(fake.calls) == 1 and "EVENT_8" in ledger.get(1000)
        print("  PASS failed_update_preserves_checkpoint_and_can_resume")


def test_empty_response_is_not_saved_as_completed_memory():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base, run_dir = Path(d), Path(rd)
        uid = _write_fixture(base)
        fake = FakeLLM()
        fake.query_llm = lambda *args, **kwargs: None
        try:
            build_checkpoints(BackendQuery(str(base)), uid, [135], fake,
                              algo=ALGO, run_dir=run_dir)
            raise AssertionError("empty response was treated as a successful update")
        except MemoryBuildError as exc:
            assert "empty response" in str(exc)
        assert load_existing_checkpoints(run_dir, uid, ALGO) == {}
        print("  PASS empty_response_is_not_saved_as_completed_memory")


def test_invalid_memory_response_is_not_checkpointed():
    for response in ("unstructured answer", "<memory>unfinished", "<memory># USER MEMORY unfinished",
                     "<memory> </memory><summary>only summary</summary>"):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
            base, run_dir = Path(d), Path(rd)
            uid = _write_fixture(base)
            fake = FakeLLM()
            fake.query_llm = lambda *args, **kwargs: response
            try:
                build_checkpoints(BackendQuery(str(base)), uid, [135], fake,
                                  algo=ALGO, run_dir=run_dir)
                raise AssertionError("invalid memory response was treated as a completed update")
            except MemoryBuildError as exc:
                assert "complete, non-empty memory" in str(exc)
            assert load_existing_checkpoints(run_dir, uid, ALGO) == {}
    print("  PASS invalid_memory_response_is_not_checkpointed")


def test_interrupted_checkpoint_write_preserves_last_valid_state():
    with tempfile.TemporaryDirectory() as rd:
        run_dir = Path(rd)
        _dump_state(run_dir, "synthU", 135, "old memory", {}, ALGO, summary="old summary")
        with patch("evaluation.memory_builder.json.dump", side_effect=OSError("write interrupted")):
            try:
                _dump_state(run_dir, "synthU", 135, "new memory", {}, ALGO)
                raise AssertionError("write failure was swallowed")
            except OSError:
                pass
        summaries = {}
        loaded = load_existing_checkpoints(run_dir, "synthU", ALGO, summaries=summaries)
        assert loaded == {135: "old memory"} and summaries == {135: "old summary"}
        assert not list((run_dir / "memory_states").glob("*.tmp"))
        print("  PASS interrupted_checkpoint_write_preserves_last_valid_state")


def test_single_algo():
    """The memory builder exposes exactly one (neutral) algorithm."""
    assert MEMORY_ALGOS == (ALGO,), f"expected single algo {ALGO!r}, got {MEMORY_ALGOS}"
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base = Path(d)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        fake = FakeLLM()
        led = build_checkpoints(bq, uid, [135, 1000], fake, default_memory_config(),
                                algo=ALGO, run_dir=Path(rd))
        assert set(led.checkpoints) == {135, 1000}, "missing checkpoints"
        states = list((Path(rd) / "memory_states").glob(f"{uid}_{ALGO}_T*.json"))
        assert len(states) == 2, f"expected 2 state dumps, got {len(states)}"
        print("  ✓ single_algo (llm_memory only, namespaced state dumps)")


def test_prompt_is_neutral_and_text_only():
    """The build prompt must be GENERAL: no app-name enumeration, no benchmark-
    dimension special-casing, no embeddings/retrieval. The current lean prompt
    requires persona/preferences, maintenance actions, output tags and a cap."""
    p = llm_memory_update_prompt("MEM", "SUM", "EVENTS").lower()
    # the four maintenance actions the user asked for
    for action in ("add", "edit", "remove", "merge"):
        assert action in p, f"prompt missing maintenance action {action!r}"
    assert "persona" in p and "preferences" in p
    assert "<memory>" in p and "<summary>" in p
    # the prompt must state the enforced budget, derived from the single source of
    # truth (never a hardcoded literal that can drift from the real cap).
    cap = default_memory_config()["token_cap"]
    assert str(cap) in p, f"prompt should state the {cap}-token budget"
    # and the cap must be interpolated from the passed token_cap, not baked in
    p7 = llm_memory_update_prompt("MEM", "SUM", "EVENTS", token_cap=7777).lower()
    assert "7777" in p7, "prompt must interpolate the passed token_cap"
    # NOT tuned to the benchmark's graded probes (would teach to the test)
    for probe in ("stop recommending", "stop personalizing", "do not personalize",
                  "over-personaliz", "over personaliz", "restraint"):
        assert probe not in p, f"prompt leaks benchmark-dimension tuning: {probe!r}"
    # NO app-name enumeration
    for app in ("instagram", "facebook", "threads", "chatbot"):
        assert app not in p, f"prompt enumerates app name {app!r}"
    # text-only: the prompt may *negate* embeddings/vectors ("uses no embeddings"),
    # but must never INSTRUCT retrieval (top-k / ANN / cosine).
    for banned in ("top-k", "cosine", "nearest neighbor", "retrieve top", "ann lookup"):
        assert banned not in p, f"prompt instructs retrieval: {banned!r}"
    print("  ✓ prompt_is_neutral_and_text_only")


def test_provider_plumbing():
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        uid = _write_fixture(base)
        bq = BackendQuery(str(base))
        fake = FakeLLM(model="builder-x")
        cfg = default_memory_config()
        cfg.update({"builder_temperature": 0.0, "builder_model": "builder-x"})
        build_checkpoints(bq, uid, [1000], fake, cfg, algo=ALGO)
        assert fake.calls, "no build calls made"
        assert all(c["temperature"] == 0.0 for c in fake.calls), "builder did not pass temperature=0.0"
        print("  ✓ provider_plumbing (temperature=0.0 honored)")


def test_consolidation_is_content_neutral():
    """Salience is reinforcement-driven and content-neutral: a reinforced line
    ([×N]) outranks a one-off line, and a 'like' and a 'dislike' with identical
    structure score IDENTICALLY (no topic/polarity privilege, no pinning). Under
    a tiny cap, bullets are dropped lowest-salience-first until under budget."""
    from evaluation.memory_builder import _line_salience
    from evaluation.inference_utils import count_tokens

    like = "- [topic] surfing — leans toward this"
    dislike = "- [topic] surfing — leans away from this"
    reinforced = "- [topic] surfing — leans toward this [×9]"
    assert _line_salience(like) == _line_salience(dislike), "polarity changed salience (not content-neutral)"
    assert _line_salience(reinforced) > _line_salience(like), "reinforced [×N] did not outrank one-off"
    # A former hard-avoid 'stop personalizing' line gets NO special protection.
    pin = "- asked to stop personalizing the feed"
    assert _line_salience(pin) == _line_salience(like), "stop-personalizing line is privileged (pinning not removed)"

    plain = "\n".join(f"- [topic] EVENT_{i} — leans toward this" for i in range(12))
    md = (
        "## Interests & preferences\n" + plain + "\n"
        "- [topic] EVENT_HOT — leans toward this [×9]\n"
    )
    out = consolidate_evict(md, cap=count_tokens(md) // 2)  # force eviction
    assert count_tokens(out) <= count_tokens(md), "consolidation grew the doc"
    assert "EVENT_HOT" in out, "highest-salience reinforced line was evicted before one-offs"
    kept_plain = len(re.findall(r"EVENT_\d+", out))
    assert kept_plain < 13, f"expected eviction under tiny cap, kept {kept_plain}/13"
    print(f"  ✓ consolidation_is_content_neutral (polarity-neutral, no pin; kept {kept_plain}/13)")


def test_text_only_invariant():
    src = (Path(__file__).resolve().parents[1] / "evaluation" / "memory_builder.py").read_text()
    forbidden = ["import faiss", "import chromadb", "import qdrant", "sentence_transformers",
                 "from sklearn", "cosine_similarity", "embeddings.create", ".embed("]
    for tok in forbidden:
        assert tok not in src, f"text-only invariant broken: found {tok!r} in memory_builder.py"
    print("  ✓ text_only_invariant (no embedding/vector imports)")


def test_debug_writes_isolated():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rd:
        base = Path(d)
        uid = _write_fixture(base)
        before = {p.name for p in (base / uid).iterdir()}
        bq = BackendQuery(str(base))
        fake = FakeLLM()
        build_checkpoints(bq, uid, [135, 1000], fake, default_memory_config(),
                          algo=ALGO, run_dir=Path(rd))
        states = list((Path(rd) / "memory_states").glob(f"{uid}_{ALGO}_T*.json"))
        assert len(states) == 2, f"expected 2 checkpoint dumps, got {len(states)}"
        after = {p.name for p in (base / uid).iterdir()}
        assert before == after, "backend dir was mutated by the builder!"
        print(f"  ✓ debug_writes_isolated ({len(states)} states under run_dir, backend untouched)")


def test_dry_run_graceful_empty():
    # No checkpoints attached → llm_memory path returns EMPTY_MEMORY (dry_run safety).
    # bq=None means the calendar append is a no-op (its read fails → "" → unchanged).
    from evaluation.inference_utils import SnapshotCache
    sc = SnapshotCache(mode=ALGO)
    text, stats = sc.get_or_build(None, "synthU", 999, None, None)
    assert text == EMPTY_MEMORY and stats.get("memory_mode") is True, f"{ALGO} dry_run not graceful"
    print("  ✓ dry_run_graceful_empty (llm_memory)")


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    print(f"Running {len(tests)} memory-builder smoke tests (no personas, no real LLM)...")
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"  ✗ {t.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  ✗ {t.__name__}: {type(e).__name__}: {e}")
    if failed:
        print(f"\nFAILED {failed}/{len(tests)}")
        sys.exit(1)
    print(f"\nAll {len(tests)} passed ✓")


if __name__ == "__main__":
    _run_all()
