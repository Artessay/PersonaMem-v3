"""Real `mem0ai` memory baseline (OpenAI by default, Azure only if explicitly configured).

This is the SECOND memory baseline (mode `mem0`), distinct from the in-house
persona/preference text memory (`llm_memory`, in `memory_builder.py`). It wraps
the *real* `mem0ai` library — we do NOT reimplement it:

  - LLM provider  : `openai` by default (`OPENAI_API_KEY`, `OPENAI_BASE_URL`,
                    `MEM0_LLM_MODEL`, default `gpt-5.5`); fact extraction +
                    ADD/UPDATE/DELETE/NOOP decisions — mem0 owns those prompts.
                    Uses `azure_openai` only if `AZURE_OPENAI_DEPLOYMENT_NAME` is
                    explicitly set.
  - embedder      : `openai` by default (`OPENAI_API_KEY`, `OPENAI_BASE_URL`,
                    `MEM0_EMBEDDING_MODEL`, `MEM0_EMBEDDING_DIMS`; default
                    `text-embedding-3-large`, 3072-d). Uses `azure_openai` only if
                    `AZURE_OPENAI_DEPLOYMENT_NAME_EMBED[DING]` is explicitly set.
  - vector store  : local on-disk `qdrant` namespaced per user under the run dir.

Two correctness properties we add on top of the library:

  1. gpt-5.5 is a flagship reasoning deployment that rejects non-default
     `temperature` and `max_tokens` (it wants `max_completion_tokens` only) —
     exactly the param set mem0 already strips for its "reasoning model" path.
     mem0 2.0.4 does NOT classify `gpt-5.5` as reasoning, so we extend its
     detector (`_register_gpt55_as_reasoning`) to send only `model`+`messages`.

  2. TIME-MASKING (firewall): every event is `.add()`-ed in ascending time with
     `metadata={"ts": event_ts}`, and after each add we reconcile the `ts` of
     EVERY memory the add touched (ADD or UPDATE) to that chunk's timestamp.
     Because adds are monotonic, a memory's `ts` is then the latest event that
     contributed to it, so a per-query `search(..., filters={"ts": {"lt": T}})`
     can never surface a fact informed by an event at/after the test moment.
     (Verified empirically: mem0 strongly prefers emitting a new dated ADD over
     mutating an old fact, and the `lt` filter is honored by the qdrant store.)

Retrieval is per-query top-k semantic search (mem0's actual value), rendered to
a compact fact list capped at the same token budget as `llm_memory`.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import shutil
from functools import wraps
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from data_preparation.utils import (
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    is_rate_limit_error,
    resolve_max_output_tokens,
    retry_on_rate_limit,
)

from evaluation.backend_query import BackendQuery
from evaluation.inference_utils import count_tokens
from evaluation.memory_builder import (
    DEFAULT_MEMORY_TOKEN_CAP,
    _render_event_line,
    _should_close_chunk,
    build_global_stream,
    default_memory_config,
)

# Deliberately GENERAL fact-extraction guidance — NOT tuned to any evaluation
# dimension (no dislikes/restraint/over-personalization special-casing). mem0
# owns its own ADD/UPDATE/DELETE/NOOP + retrieval prompts; this only nudges
# extraction toward durable, personalization-relevant, grounded facts.
MEM0_CUSTOM_INSTRUCTIONS = (
    "Extract concise, durable facts about the user that would help personalize "
    "future interactions — their interests and preferences, traits, habits, "
    "relationships, places, and current goals — including preferences implied by "
    "recurring behavior, not only those stated outright. Ground each fact in the "
    "observed activity; infer from patterns but do not fabricate or invent "
    "demographics."
)

EMBED_DIMS = 4096  # qwen3_embedding_8b
DEFAULT_MEM0_LLM_MAX_OUTPUT_TOKENS = DEFAULT_LLM_MAX_OUTPUT_TOKENS
# Payload key stamped on every memory with the index of the chunk that wrote it,
# so a failed or interrupted chunk can be removed exactly before it is retried.
CHUNK_KEY = "build_chunk"
# mem0 feeds the last 10 stored messages of the session into each extraction.
CONTEXT_MESSAGES = 10

_PATCHED = False


def _register_gpt55_as_reasoning() -> None:
    """Make mem0 treat `gpt-5.5*` like a reasoning model (send only
    model+messages, dropping temperature/max_tokens which the deployment 400s on).
    Idempotent; preserves mem0's behavior for every other model."""
    global _PATCHED
    if _PATCHED:
        return
    from mem0.llms.base import LLMBase

    _orig = LLMBase._is_reasoning_model

    def _patched(self, model):  # noqa: ANN001
        base = (model or "").lower().rsplit("/", 1)[-1]
        if base.startswith("gpt-5.5"):
            return True
        return _orig(self, model)

    LLMBase._is_reasoning_model = _patched
    _PATCHED = True


def _azure_env() -> dict:
    """Resolve the Azure creds + deployments from the environment (.env)."""
    embed = (
        os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_EMBED")
        or os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_EMBEDDING")
        or "text-embedding-3-large"
    )
    return {
        "key": os.getenv("AZURE_OPENAI_KEY"),
        "endpoint": os.getenv("AZURE_OPENAI_ENDPOINT"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION"),
        "llm_deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or "gpt-5.5",
        "embed_deployment": embed,
    }


def _use_azure_embedder() -> bool:
    """Azure embeddings are used ONLY if an Azure embedding deployment env var is
    explicitly set; otherwise the embedder defaults to the plain OpenAI API."""
    return bool(
        os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_EMBED")
        or os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_EMBEDDING")
    )


def _embedder_config(env: dict) -> tuple[dict, int]:
    """Return (mem0 embedder config, embedding dims).

    Default (OpenAI-compatible): `OPENAI_API_KEY`, `OPENAI_BASE_URL`,
    `MEM0_EMBEDDING_MODEL` (default `text-embedding-3-large`),
    `MEM0_EMBEDDING_DIMS` (qdrant collection dims only, default 3072; set it to
    the model's NATIVE output size, e.g. 4096 for qwen3_embedding_8b — it is NOT
    sent to the embeddings API as `dimensions`). Requires mem0ai 2.x, which
    omits API `dimensions` when `embedding_dims` is not explicitly configured.
    """
    dims = int(os.getenv("MEM0_EMBEDDING_DIMS") or EMBED_DIMS)
    if _use_azure_embedder():
        missing = [k for k in ("key", "endpoint", "api_version") if not env[k]]
        if missing:
            raise RuntimeError(f"mem0 Azure embedder config missing env: {missing}")
        dep = env["embed_deployment"]
        return {
            "provider": "azure_openai",
            "config": {
                "model": dep,
                "embedding_dims": dims,
                "azure_kwargs": {
                    "api_key": env["key"],
                    "azure_deployment": dep,
                    "azure_endpoint": env["endpoint"],
                    "api_version": env["api_version"],
                },
            },
        }, dims
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("mem0 OpenAI embedder config missing env: OPENAI_API_KEY")
    cfg = {
        "model": os.getenv("MEM0_EMBEDDING_MODEL") or "text-embedding-3-large",
        "api_key": api_key,
    }
    # Never pass `embedding_dims` to the embedder: mem0 would forward it as the
    # API `dimensions` param, which e.g. qwen3_embedding_8b rejects for its native
    # 4096-d. `dims` only sizes the qdrant collection (embedding_model_dims).
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        cfg["openai_base_url"] = base_url
    return {"provider": "openai", "config": cfg}, dims


def _use_azure_llm() -> bool:
    """Azure LLM is used ONLY if `AZURE_OPENAI_DEPLOYMENT_NAME` is explicitly set;
    otherwise the LLM defaults to the plain OpenAI API."""
    return bool(os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"))


def _llm_config(env: dict, model: str | None) -> dict:
    """Return the mem0 LLM config.

    Default (OpenAI-compatible): `OPENAI_API_KEY`, `OPENAI_BASE_URL`,
    `MEM0_LLM_MODEL` (default `gpt-5.5`). An explicit `model` arg wins.
    `MEM0_LLM_MAX_OUTPUT_TOKENS` overrides `EVAL_LLM_MAX_OUTPUT_TOKENS`
    (default 32768). Zero uses the provider default.
    """
    try:
        max_tokens = resolve_max_output_tokens(env_vars=(
            "MEM0_LLM_MAX_OUTPUT_TOKENS", "EVAL_LLM_MAX_OUTPUT_TOKENS",
        )) or None
    except ValueError as exc:
        raise ValueError("MEM0_LLM_MAX_OUTPUT_TOKENS (or its fallback) must be a non-negative integer") from exc
    if _use_azure_llm():
        missing = [k for k in ("key", "endpoint", "api_version") if not env[k]]
        if missing:
            raise RuntimeError(f"mem0 Azure LLM config missing env: {missing}")
        dep = model or env["llm_deployment"]
        return {
            "provider": "azure_openai",
            "config": {
                "model": dep,
                "max_tokens": max_tokens,
                "azure_kwargs": {
                    "api_key": env["key"],
                    "azure_deployment": dep,
                    "azure_endpoint": env["endpoint"],
                    "api_version": env["api_version"],
                },
            },
        }
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("mem0 OpenAI LLM config missing env: OPENAI_API_KEY")
    cfg = {
        "model": model or os.getenv("MEM0_LLM_MODEL") or "gpt-5.5",
        "api_key": api_key,
        "max_tokens": max_tokens,
    }
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        cfg["openai_base_url"] = base_url
    return {"provider": "openai", "config": cfg}


def _guard_empty_llm_response(llm) -> None:
    """Do not let mem0 interpret a truncated, empty completion as no facts."""
    generate = llm.generate_response

    @wraps(generate)
    def checked_generate(*args, **kwargs):
        response = generate(*args, **kwargs)
        if response is None or (isinstance(response, str) and not response.strip()):
            raise RuntimeError(
                "mem0 LLM returned an empty response; reasoning may have exhausted "
                "the completion budget. Increase MEM0_LLM_MAX_OUTPUT_TOKENS and rebuild "
                "the store instead of continuing with missing memories."
            )
        return response

    llm.generate_response = checked_generate


def _is_retryable_api_error(exc: BaseException) -> bool:
    """Rate limits plus transient transport / 5xx errors (the SDK's own
    retries are disabled so the backoff schedule below is the only one)."""
    if is_rate_limit_error(exc):
        return True
    status = getattr(exc, "status_code", None)
    if status == 408 or (isinstance(status, int) and 500 <= status < 600):
        return True
    name = type(exc).__name__
    return name in ("APIConnectionError", "APITimeoutError", "TimeoutError", "InternalServerError")


def _install_api_retries(memory, failures: list) -> None:
    """Back off and retry mem0's LLM and embedding calls (1s, 2s, ... 128s).

    mem0 swallows some embedding errors (the fact is silently dropped), so every
    call that still fails after the last retry is also recorded in `failures`;
    the build treats a non-empty list as a failed chunk and rolls it back."""

    def wrap(owner, name, label):
        fn = getattr(owner, name, None)
        if fn is None:
            return

        @wraps(fn)
        def wrapped(*args, **kwargs):
            from evaluation.request_limits import limited_request
            try:
                return retry_on_rate_limit(lambda: limited_request(fn, *args, **kwargs), label=label,
                                           is_rate_limit=_is_retryable_api_error)
            except Exception as exc:
                failures.append(f"{label}.{name}: {type(exc).__name__}: {exc}")
                raise

        setattr(owner, name, wrapped)

    for component, label in ((memory.llm, "mem0 LLM"), (memory.embedding_model, "mem0 embedder")):
        client = getattr(component, "client", None)
        if hasattr(client, "with_options"):
            component.client = client.with_options(max_retries=0)
    wrap(memory.llm, "generate_response", "mem0 LLM")
    wrap(memory.embedding_model, "embed", "mem0 embedder")
    wrap(memory.embedding_model, "embed_batch", "mem0 embedder")


def _mem0_config(store_dir: Path, collection: str, llm_model: str | None = None) -> dict:
    env = _azure_env()
    embedder, dims = _embedder_config(env)
    return {
        "version": "v1.1",
        "llm": _llm_config(env, llm_model),
        "embedder": embedder,
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection,
                "path": str(store_dir),
                "on_disk": True,
                "embedding_model_dims": dims,
            },
        },
        "custom_fact_extraction_prompt": None,  # use mem0 default + custom_instructions
        "custom_instructions": MEM0_CUSTOM_INSTRUCTIONS,
        # Per-store history/messages DB (mem0 defaults to one global ~/.mem0 file,
        # which leaks extraction context between users and between rebuilds).
        "history_db_path": str(store_dir / "history.db"),
    }


class Mem0ReuseError(RuntimeError):
    """An existing store cannot be safely reused; leave it intact."""


def _cache_config(cfg: dict) -> dict:
    """Persist only build-relevant settings, never API credentials."""
    return {
        "llm_provider": cfg["llm"]["provider"],
        "llm_model": cfg["llm"]["config"]["model"],
        "llm_max_tokens": cfg["llm"]["config"].get("max_tokens"),
        "embedding_provider": cfg["embedder"]["provider"],
        "embedding_model": cfg["embedder"]["config"]["model"],
        "embedding_dims": cfg["vector_store"]["config"]["embedding_model_dims"],
        "instructions": MEM0_CUSTOM_INSTRUCTIONS,
    }


def _chunk_config(cfg: dict) -> dict:
    return {key: cfg[key] for key in ("chunk_k", "chunk_gap", "chunk_tok_budget")}


def _event_digest(rows: list[dict]) -> str:
    data = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _plan_chunks(rows: list[dict], cfg: dict, model: str | None) -> list[list[dict]]:
    """Split the event stream into the deterministic ingest chunks."""
    chunks: list[list[dict]] = []
    buffer: list[dict] = []
    for row in rows:
        buffer.append(row)
        if _should_close_chunk(buffer, cfg, model):
            chunks.append(buffer)
            buffer = []
    if buffer:
        chunks.append(buffer)
    return chunks


def read_build_state(run_dir) -> dict | None:
    """The store's build_state.json, or None when absent/unreadable."""
    try:
        return json.loads((Path(run_dir) / "mem0_store" / "build_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@dataclass
class ResumePlan:
    """Where an interrupted build continues: chunks `0..completed_chunks-1` are
    already in the store and are reused; only the rest is (re)built."""

    t_max: int                    # recorded timeline: keeps the chunks identical
    completed_chunks: int
    context_messages: list[dict]  # mem0's extraction context after the last chunk
    legacy: bool                  # written before per-chunk checkpoints existed
    chunk_timestamps: list[int]   # max event time of each reused chunk


def _legacy_chunk_timestamps(chunks: list[list[dict]]) -> list[int]:
    return [max(int(c.get("t") or 0) for c in chunk) for chunk in chunks]


def _distinguishable_prefix(timestamps: list[int], done: int) -> int:
    """How many completed chunks can be matched to stored memories by their `ts`.

    Legacy memories carry only the timestamp of the chunk that wrote them, so a
    chunk is reusable only while its timestamp is unique among its neighbours;
    the first ambiguous chunk is rebuilt (its memories are purged first)."""
    keep = 0
    for i in range(min(done, len(timestamps))):
        if i and timestamps[i] <= timestamps[i - 1]:
            break
        if i + 1 < len(timestamps) and timestamps[i] == timestamps[i + 1]:
            break
        keep = i + 1
    return keep


def plan_resume(run_dir, bq: BackendQuery, user_id: str, t_max: int, *,
                llm_deployment: str | None = None, cfg: dict | None = None
                ) -> tuple[ResumePlan | None, str]:
    """Decide whether an INCOMPLETE store can continue from its finished chunks.

    Completed chunks are always reused, including stores written before
    per-chunk checkpoints existed (their progress is `stats.n_chunks` and each
    memory's `ts` identifies the chunk, which is verified against the
    deterministic chunk plan). Returns `(plan, "")` when the build can continue,
    else `(None, reason)` — the caller then rebuilds the store from scratch."""
    store_dir = Path(run_dir) / "mem0_store"
    state = read_build_state(run_dir)
    if state is None:
        return None, "build metadata is missing or unreadable"
    try:
        if state.get("version") != 1 or state.get("user_id") != str(user_id):
            return None, "invalid build metadata or different user"
        built_t_max = int(state["t_max"])
        if built_t_max < int(t_max):
            return None, "its planned timeline does not cover the requested test moments"
        if state["config"] != _cache_config(_mem0_config(store_dir, f"u{user_id}", llm_deployment)):
            return None, "the memory model or embedding settings changed"
        build_cfg = {**default_memory_config(), **(cfg or {})}
        if state["chunk_config"] != _chunk_config(build_cfg):
            return None, "the memory chunking settings changed"
        rows = build_global_stream(bq, user_id, built_t_max)
        if state["event_digest"] != _event_digest(rows):
            return None, "the source event history changed"
        chunks = _plan_chunks(rows, build_cfg, build_cfg.get("builder_model"))
        timestamps = _legacy_chunk_timestamps(chunks)
        legacy = not state.get("resumable")
        if legacy:
            done = state["stats"]["n_chunks"]
            context: list[dict] = []
        else:
            done = state["completed_chunks"]
            context = state["context_messages"]
            if not isinstance(context, list) or state["n_chunks_total"] != len(chunks):
                return None, "invalid chunk progress"
        if not isinstance(done, int) or not 0 <= done <= len(chunks):
            return None, "invalid chunk progress"
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"unreadable build metadata ({exc})"

    if legacy:
        done = _distinguishable_prefix(timestamps, done)
        if done:
            # mem0 stores one message per event of the chunk it last ingested.
            last = chunks[done - 1][-CONTEXT_MESSAGES:]
            context = [{"role": "user", "content": _render_event_line(c), "name": None,
                        "created_at": f"1970-01-01T00:00:{i:02d}+00:00"}
                       for i, c in enumerate(last)]
    return ResumePlan(t_max=built_t_max, completed_chunks=done, context_messages=context,
                      legacy=legacy, chunk_timestamps=timestamps[:done]), ""


def _write_build_state(store_dir: Path, state: dict) -> None:
    target = store_dir / "build_state.json"
    tmp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=store_dir,
                                prefix=".build_state.", suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(state, tmp, ensure_ascii=False, indent=2)
        tmp_path.replace(target)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def validate_reusable_store(run_dir, bq: BackendQuery, user_id: str, t_max: int,
                            *, llm_deployment: str | None = None,
                            cfg: dict | None = None) -> dict:
    """Validate completion and compatibility without opening or deleting qdrant."""
    run_dir = Path(run_dir)
    store_dir = run_dir / "mem0_store"

    def reject(reason: str) -> None:
        raise Mem0ReuseError(
            f"Cannot reuse {store_dir}: {reason}. The existing store was not deleted. "
            "For a fresh build, use a new --run_dir; do not reuse an interrupted store."
        )

    if not (store_dir / "collection" / f"u{user_id}" / "storage.sqlite").is_file():
        reject("the persisted memory database is missing")
    state_path = store_dir / "build_state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("version") != 1 or state.get("user_id") != str(user_id):
                reject("invalid build metadata or different user")
            if state.get("status") != "complete":
                reject("memory construction is incomplete")
            built_t_max = int(state["t_max"])
            if built_t_max < int(t_max):
                reject("the cached timeline does not cover the requested test moments")
            settings = _mem0_config(store_dir, f"u{user_id}", llm_deployment)
            if state["config"] != _cache_config(settings):
                reject("the memory model or embedding settings changed")
            build_cfg = {**default_memory_config(), **(cfg or {})}
            if state["chunk_config"] != _chunk_config(build_cfg):
                reject("the memory chunking settings changed")
            rows = build_global_stream(bq, user_id, built_t_max)
            if state["event_digest"] != _event_digest(rows):
                reject("the source event history changed")
            stats = state["stats"]
            if (not isinstance(stats, dict)
                    or any(not isinstance(stats.get(key), int) or stats[key] < 0
                           for key in ("n_events", "n_chunks", "n_memories"))
                    or stats["n_events"] != len(rows)):
                reject("invalid build statistics")
            completed_at = state.get("completed_at")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reject(f"unreadable build metadata ({exc})")
    else:
        # Older runs have no completion marker. Only accept a finished summary
        # newer than the store, with answered timestamps proving its coverage.
        try:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            if (summary.get("mode") != "mem0" or summary.get("user_id") != str(user_id)
                    or summary.get("model") != (llm_deployment or "gpt-5.5")):
                reject("legacy store has no matching completed-run summary")
            generated = dt.datetime.fromisoformat(
                summary.get("memory_store_completed_at") or summary["generated_at"])
            if generated.tzinfo is None:
                reject("legacy summary has no timezone")
            databases = list(store_dir.glob("collection/*/storage.sqlite"))
            if not databases or max(p.stat().st_mtime for p in databases) > generated.timestamp():
                reject("legacy store was modified after its last completed run")
            with (run_dir / "results.csv").open(encoding="utf-8") as fh:
                answered = list(csv.DictReader(fh))
            covered = max((int(r["ts"]) + 1 for r in answered), default=0)
            if covered < int(t_max):
                reject("legacy results cannot prove coverage of the requested timeline")
            totals = summary["persona_totals"]
            stats = {key: totals[f"memory_build_{name}"] for key, name in (
                ("n_events", "events"), ("n_chunks", "chunks"), ("n_memories", "memories"))}
            if stats["n_events"] != len(build_global_stream(bq, user_id, covered)):
                reject("legacy source event count changed")
            completed_at = generated.isoformat()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reject(f"legacy store completion cannot be verified ({exc})")
        print("[run_eval] mem0: reusing a verified legacy completed store; "
              "its original embedding settings and event contents were not recorded.", flush=True)
    return {**stats, "reused_store": True, "completed_at": completed_at}


class Mem0Backend:
    """Per-user real-mem0 store with monotonic, time-masked ingest + per-query
    top-k retrieval. Build once up to the max test moment, then retrieve at any
    earlier moment via the `ts < T_test` filter (firewall-safe)."""

    def __init__(self, user_id: str, store_dir, *, llm_deployment: str | None = None,
                 token_cap: int = DEFAULT_MEMORY_TOKEN_CAP, fresh: bool = True):
        _register_gpt55_as_reasoning()
        from mem0 import Memory  # imported lazily so non-mem0 modes don't need it

        self.user_id = str(user_id)
        self.token_cap = token_cap
        self.store_dir = Path(store_dir) / "mem0_store"
        if fresh and self.store_dir.exists():
            shutil.rmtree(self.store_dir, ignore_errors=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        cfg = _mem0_config(self.store_dir, f"u{self.user_id}", llm_deployment)
        self._cache_config = _cache_config(cfg)
        self.memory = Memory.from_config(cfg)
        self._api_failures: list[str] = []
        _install_api_retries(self.memory, self._api_failures)
        _guard_empty_llm_response(self.memory.llm)
        self.build_stats = {"n_events": 0, "n_chunks": 0, "n_memories": 0}

    # -- build -------------------------------------------------------------
    def _reconcile_ts(self, add_result: dict, chunk_ts: int) -> None:
        """Force every memory the add touched to carry `chunk_ts` so a memory's
        timestamp is always the latest event that informed it (no leak). A
        failure here fails the chunk (it is rolled back and retried)."""
        results = (add_result or {}).get("results", []) if isinstance(add_result, dict) else []
        for r in results:
            mid = r.get("id")
            if mid:
                self.memory.vector_store.update(vector_id=mid, payload={"ts": int(chunk_ts)})

    @property
    def _session_scope(self) -> str:
        try:
            from mem0.memory.main import _build_session_scope
            return _build_session_scope({"user_id": self.user_id})
        except ImportError:
            return f"user_id={self.user_id}"

    def _context_snapshot(self) -> list[dict]:
        """mem0's rolling extraction context (last stored messages) after a chunk."""
        return self.memory.db.get_last_messages(self._session_scope, limit=CONTEXT_MESSAGES)

    @staticmethod
    def _rows(listed) -> list:
        if isinstance(listed, tuple):
            listed = listed[0]
        return list(listed or [])

    def _matching_ids(self, *filters) -> set[str]:
        """Ids of every memory matching ANY of `filters` (filters are ANDed)."""
        ids: set[str] = set()
        for flt in filters:
            ids.update(str(p.id) for p in self._rows(
                self.memory.vector_store.list(filters=flt, top_k=1_000_000)))
        return ids

    def _purge(self, removed: set[str], context_messages: list[dict]) -> int:
        """Delete `removed` memories with their history rows; drop entities only
        they created (and unlink them from older entities); restore the extraction
        context saved after the last completed chunk. Returns the number removed."""
        import uuid

        vs = self.memory.vector_store
        for point_id in removed:
            vs.delete(vector_id=point_id)
        if removed:
            entities = self.memory.entity_store
            for ent in self._rows(entities.list(filters={"user_id": self.user_id}, top_k=1_000_000)):
                payload = dict(ent.payload or {})
                linked = {str(m) for m in payload.get("linked_memory_ids", [])}
                if not linked & removed:
                    continue
                keep = sorted(linked - removed)
                if keep:
                    payload["linked_memory_ids"] = keep
                    entities.update(vector_id=ent.id, payload=payload)
                else:
                    entities.delete(vector_id=ent.id)
        db = self.memory.db
        with db._lock:
            conn = db.connection
            if conn.in_transaction:
                conn.commit()
            conn.execute("BEGIN")
            try:
                if removed:
                    conn.executemany("DELETE FROM history WHERE memory_id = ?", [(m,) for m in removed])
                conn.execute("DELETE FROM messages WHERE session_scope = ?", (self._session_scope,))
                conn.executemany(
                    "INSERT INTO messages (id, session_scope, role, content, name, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    [(str(uuid.uuid4()), self._session_scope, m.get("role"), m.get("content"),
                      m.get("name"), m.get("created_at")) for m in context_messages],
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return len(removed)

    def _rollback_to(self, chunk_index: int, context_messages: list[dict]) -> int:
        """Remove everything written by chunks >= `chunk_index`."""
        return self._purge(
            self._matching_ids({"user_id": self.user_id, CHUNK_KEY: {"gte": int(chunk_index)}}),
            context_messages)

    def _adopt_legacy(self, plan: ResumePlan, chunks: list[list[dict]]) -> int:
        """Continue a store written before per-chunk checkpoints existed.

        Its finished chunks are reused: memories of an unfinished chunk are
        removed (identified by their timestamp, which is later than the last
        completed chunk's), and the kept memories are tagged with the chunk that
        wrote them so this and every later resume can roll back precisely."""
        done = plan.completed_chunks
        filters = [{"user_id": self.user_id, CHUNK_KEY: {"gte": done}}]
        if done:
            filters.append({"user_id": self.user_id, "ts": {"gt": plan.chunk_timestamps[-1]}})
        else:
            filters.append({"user_id": self.user_id})
        removed = self._purge(self._matching_ids(*filters), plan.context_messages)
        if done:
            by_ts: dict[int, list[str]] = {}
            for point in self._rows(self.memory.vector_store.list(
                    filters={"user_id": self.user_id}, top_k=1_000_000)):
                by_ts.setdefault(int((point.payload or {}).get("ts") or -1), []).append(str(point.id))
            for index, chunk_ts in enumerate(plan.chunk_timestamps):
                for point_id in by_ts.get(chunk_ts, []):
                    self.memory.vector_store.update(vector_id=point_id, payload={CHUNK_KEY: index})
        return removed

    def _resume_plan_from_state(self, chunks: list[list[dict]]) -> ResumePlan:
        """Resume plan for a store already written with per-chunk checkpoints."""
        previous = read_build_state(self.store_dir.parent) or {}
        if (previous.get("status") != "building" or not previous.get("resumable")
                or previous.get("n_chunks_total") != len(chunks)):
            raise Mem0ReuseError(
                f"Cannot resume {self.store_dir}: the chunk checkpoints are missing or changed.")
        done = int(previous["completed_chunks"])
        return ResumePlan(t_max=int(previous["t_max"]), completed_chunks=done,
                          context_messages=list(previous["context_messages"]),
                          legacy=False,
                          chunk_timestamps=_legacy_chunk_timestamps(chunks)[:done])

    def _ingest_chunk(self, index: int, buffer: list[dict]) -> None:
        chunk_ts = max(int(c.get("t") or 0) for c in buffer)
        messages = [{"role": "user", "content": _render_event_line(c)} for c in buffer]
        self._api_failures.clear()
        res = self.memory.add(messages, metadata={"ts": chunk_ts, CHUNK_KEY: int(index)},
                              infer=True, **{"user_id": self.user_id})
        if self._api_failures:
            raise RuntimeError(f"mem0 API call failed inside add() after all retries "
                               f"(the fact would be silently dropped): {self._api_failures[0]}")
        self._reconcile_ts(res, chunk_ts)

    def build(self, bq: BackendQuery, t_max: int, cfg: dict | None = None, *,
              resume: bool | ResumePlan = False) -> dict:
        """Ingest every cross-app event with `source_timestamp < t_max`, in
        ascending time, chunked like the `llm_memory` builder (fairness).

        Each chunk is a checkpoint: progress and mem0's extraction context are
        persisted after it completes. A failing chunk is rolled back before the
        error propagates, so the store always equals "chunks 0..k-1 done"; with
        `resume` (store opened with fresh=False, see `plan_resume`) cleans up the
        interrupted chunk and continues at chunk k, reusing chunks 0..k-1."""
        cfg = {**default_memory_config(), **(cfg or {})}
        model = cfg.get("builder_model")
        rows = build_global_stream(bq, self.user_id, int(t_max))
        chunks = _plan_chunks(rows, cfg, model)
        self.build_stats = {"n_events": len(rows), "n_chunks": 0, "n_memories": 0}
        state = {
            "version": 1, "user_id": self.user_id, "status": "building", "resumable": True,
            "t_max": int(t_max), "config": self._cache_config,
            "chunk_config": _chunk_config(cfg), "event_digest": _event_digest(rows),
            "n_chunks_total": len(chunks), "completed_chunks": 0, "context_messages": [],
            "stats": self.build_stats,
        }
        if resume:
            plan = resume if isinstance(resume, ResumePlan) else self._resume_plan_from_state(chunks)
            if plan.t_max != int(t_max):
                raise Mem0ReuseError(f"Cannot resume {self.store_dir}: the planned timeline changed.")
            state["completed_chunks"] = plan.completed_chunks
            state["context_messages"] = list(plan.context_messages)
            self.build_stats["n_chunks"] = plan.completed_chunks
            dropped = (self._adopt_legacy(plan, chunks) if plan.legacy
                       else self._rollback_to(plan.completed_chunks, plan.context_messages))
            print(f"[mem0] user={self.user_id} resuming at chunk "
                  f"{plan.completed_chunks + 1}/{len(chunks)} "
                  f"(reusing {plan.completed_chunks} finished chunks"
                  + (f", legacy store" if plan.legacy else "")
                  + (f"; removed {dropped} memories of an unfinished chunk" if dropped else "")
                  + ")", flush=True)
        _write_build_state(self.store_dir, state)

        for index in range(state["completed_chunks"], len(chunks)):
            try:
                self._ingest_chunk(index, chunks[index])
            except BaseException as exc:
                try:
                    self._rollback_to(index, state["context_messages"])
                except Exception as cleanup_exc:  # resume repeats the rollback
                    print(f"[mem0] user={self.user_id} rollback of chunk {index + 1} failed "
                          f"({cleanup_exc}); it will be cleaned up on --resume", flush=True)
                if isinstance(exc, Exception):
                    raise RuntimeError(
                        f"mem0 build failed at chunk {index + 1}/{len(chunks)} "
                        f"({type(exc).__name__}: {exc}). Chunks 1..{index} are kept; "
                        "rerun with --resume to continue from there.") from exc
                raise
            state["completed_chunks"] = index + 1
            state["context_messages"] = self._context_snapshot()
            self.build_stats["n_chunks"] = index + 1
            _write_build_state(self.store_dir, state)

        try:
            allm = self.memory.get_all(filters={"user_id": self.user_id}, top_k=10000)
            items = allm.get("results", allm) if isinstance(allm, dict) else allm
            self.build_stats["n_memories"] = len(items or [])
        except Exception:
            pass
        state["status"] = "complete"
        state["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _write_build_state(self.store_dir, state)
        return self.build_stats

    # -- retrieve ----------------------------------------------------------
    def retrieve(self, query: str | None, t_test: int, *, top_k: int = 30) -> tuple[str, dict]:
        """Per-query top-k facts with `ts < t_test`, rendered to a compact list
        capped at `token_cap`. With no query, fall back to the most recent facts."""
        t = int(t_test)
        flt = {"user_id": self.user_id, "ts": {"lt": t}}
        # Embedding calls already back off on rate limits. A failure that remains
        # must fail the row (status=error -> retried by --retry_failed) instead of
        # silently answering with an empty memory that is then scored as valid.
        if query:
            res = self.memory.search(query, filters=flt, top_k=top_k)
        else:
            res = self.memory.get_all(filters=flt, top_k=top_k)
        items = res.get("results", res) if isinstance(res, dict) else res
        items = items or []
        # Most relevant first when searching; else most recent first.
        if not query:
            items.sort(key=lambda it: int((it.get("metadata") or {}).get("ts") or 0), reverse=True)

        lines: list[str] = ["# Retrieved memory about this user (most relevant facts)"]
        used = count_tokens(lines[0])
        n = 0
        for it in items:
            mem = (it.get("memory") or "").strip()
            if not mem:
                continue
            line = f"- {mem}"
            lt = count_tokens(line)
            if used + lt > self.token_cap:
                break
            lines.append(line)
            used += lt
            n += 1
        text = "\n".join(lines) if n else ""
        return text, {
            "memory_mode": True,
            "mem0": True,
            "total_tokens": used if n else 0,
            "n_retrieved": n,
            "per_app": {},
        }
