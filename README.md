# PersonaMem-v3: Toward Omni-Platform Personal Intelligence for Holistic User Understanding, Recommendation, and Agentic Tasks

<!-- TODO: point the Paper badge at the arXiv abs page once the v3 paper is up -->
[![arXiv](https://img.shields.io/badge/arXiv-PersonaMem--v3-b31b1b.svg)](https://arxiv.org/abs/2608.21381)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-PersonaMem--v3-b31b1b.svg)](https://www.alphaxiv.org/pdf/2607.personamem-v3-omni-platform-personal-intelligencev1)
[![Dataset](https://img.shields.io/badge/HuggingFace-PersonaMem--v3-ffd21e.svg)](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v3)

Bowen Jiang, Yuan Yuan, Zhuoqun Hao, Yuchen Liu, Maohao Shen, Sihao Chen, Gregory Wornell, Chris Callison-Burch, Lyle Ungar, Dan Roth, Qi Guo, Xiangjun Fan, Camillo J. Taylor, Hanchao Yu

A collaboration between <img src="assets/meta.png" height="16" alt="Meta"> **Meta Recommendation Systems**, <img src="assets/upenn.png" height="16" alt="UPenn"> **University of Pennsylvania**, and <img src="assets/mit.png" height="16" alt="MIT"> **MIT**.

![PersonaMem-v3](assets/header.png)

Third release in the PersonaMem series:

- **PersonaMem (v1)** — *[COLM 2025] Know Me, Respond to Me: Benchmarking LLMs for Dynamic User Profiling and Personalized Responses at Scale* · [code](https://github.com/bowen-upenn/PersonaMem) · [paper](https://arxiv.org/abs/2504.14225) · [data](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1)
- **PersonaMem-v2** — *Towards Personalized Intelligence via Learning Implicit User Personas and Agentic Memory* · [code](https://github.com/bowen-upenn/PersonaMem-v2) · [paper](https://arxiv.org/abs/2512.06688) · [data](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2)

## What's new in v3

| Dimension | PersonaMem-v1 | PersonaMem-v2 | PersonaMem-v3 |
|---|---|---|---|
| **Data source** | 20 fully synthetic users | 1000 fully synthetic users with more comprehensive personas | 200 anonymized **real-world** users with 4,000,000 engagement histories |
| **Explicit vs. implicit** | Explicit user preferences | **Implicit** user preferences | Around 95% **implicit** user behavior signals |
| **Scenarios** | Chatbot conversations | Chatbot conversations | **Omni-platform**, including chatbot, social media recommendation, **agentic tasks**, and proactiveness |
| **Restraint** | Personalization | Personalization | Personalization and **over-personalization** |
| **User privacy** | No mentioning of user private information | Including personally identifiable information and user-initiated ask-to-forget scenarios | Including psychology-anchored hidden persona and **socially inappropriate** scenarios |
| **Dynamics** | Fully synthesized preference updates | Fully synthesized preference updates | Reinforced, emerging, diminishing, bursting, and varied attention shifts from the **real world** |

## Setup

```bash
conda create -n persona python=3.12 -y
conda activate persona
pip install -r requirements.txt
```

```bash
cp .env.example .env        # fill in Azure OpenAI / Gemini credentials
# download the full source engagement data (facebook/gistbench) and convert it to the input CSV:
python scripts/download_gistbench.py                # → data/gistbench_input.csv
```

Source data comes from [facebook/gistbench](https://huggingface.co/datasets/facebook/gistbench); pre-built personas are distributed via the [PersonaMem-v3 dataset](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v3). Neither is tracked in git — but a ready-made 10-user sample input ships with the repo at `data/gistbench_sample_10users.csv` for a quick start.

## 0. Download backend data


```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('bowen-upenn/PersonaMem-v3', repo_type='dataset', local_dir='pm3_data')"
```

## 1. Build personas, user histories, their queries

One persona, end to end (full generation pipeline → `backend/115/` with `profile.json`, five app histories, `calendar.json`, `persona.html`):

```bash
python scripts/run_persona_pipeline.py --user_id 115 --input_csv data/gistbench_input.csv --verbose
python scripts/prepare_eval_data.py --user_id 115        # → backend/115/test.json (the eval queries)
```

Multiple personas:

```bash
bash scripts/run_persona_batch.sh                         # every user in the input CSV; resumable
NUM_USERS=25 bash scripts/run_persona_batch.sh            # only the first 25 user ids in the CSV
USERS="17 18 115" bash scripts/run_persona_batch.sh       # explicit persona ids
# other knobs: INPUT_CSV=path/to/input.csv  CONCURRENCY=3 (personas generated simultaneously)
python scripts/prepare_eval_data.py --all --parallel 4    # queries for every generated persona
```

## 2. Run evaluations and show results

All artifacts are plain JSON/CSV/HTML on disk:

- **Personas and their data** — `backend/{uid}/`: `profile.json` (persona definition), `instagram.json` / `facebook.json` / `threads.json` / `chatbot.json` / `ai_studio.json` (time-sorted interaction-event histories per app), `calendar.json` (calendar modification stream), `test.json` (the eval queries), `persona.html` (self-contained human-readable review page).
- **Eval runs** — `results/{mode}/{uid}/`: `results.csv` (one row per query: `query_id, seq, user_id, task_type, ts, metrics_json, status, duration_ms, error, agent_response`), `writes.jsonl` (agentic write actions), `summary.json`.
- **Aggregates** — `results/aggregate/` (per-mode CSV/JSON summaries); final comparison tables at `results/aggregate/html/results_tables.html`.

Single persona, single mode:

```bash
python evaluation/run_eval.py --user_id 115 --mode llm_longctx \
    --model gpt-5.5 --judge_model gpt-5.5 --run_dir results/llm_longctx_gpt5.5/115
```

`--mode` ∈ `llm_longctx` (long-context baseline) · `llm_memory` (textual memory) · `mem0` (mem0 memory) · `claude_code` (Claude Code agent over time-masked filesystem snapshots) · `codex` (Codex CLI agent over the same snapshots). The judge is always `gpt-5.5`.

Evaluations default to **4 workers**. Direct model requests share a host-wide
limit of **7 in-flight calls** per checkout and OS user, including answers,
judges, and mem0 extraction/embeddings across separate runs and `screen` sessions.
Set `EVAL_MAX_INFLIGHT` to a value from 1 to 7 to lower the limit; use the same
setting in every concurrently running session. Slots are released automatically
when a process exits. Lockfiles are created under `tmp/request_slots/<uid>/` in
the project root, independently of each session's working directory or `TMPDIR`.
This directory is ignored by Git. `EVAL_REQUEST_LOCK_DIR` can override it;
relative overrides are also resolved from the project root. All concurrent
sessions must use the same lock directory. Stop existing experiments before
changing the directory, and never delete active lockfiles: doing so splits the
shared limit. If the directory is inaccessible, the run fails instead of silently
using a separate directory and bypassing the cap.

A timed-out OpenAI call retains its slot until its network
thread finishes, so retries cannot bypass the cap. This is a concurrency limit,
not a requests-per-second quota; other hosts, checkouts, external agent CLIs,
and already submitted remote batch jobs are outside this limit.

Press Ctrl+C once to stop `command_full.sh` or a direct `run_eval.py` invocation.
The runner cancels queued work and terminates its worker process groups, escalating
to SIGKILL after a short grace period. The full-cohort script stops rather than
launching the next persona. Completed CSV rows remain available for `--resume`.
Requests already accepted by the provider may finish after the client exits.

Direct LLM calls (answers, judges, data generation, and memory construction)
default to a **32768-token completion budget**, including reasoning tokens.
Set `EVAL_LLM_MAX_OUTPUT_TOKENS` in `.env` to change the default; `0` uses the
provider's default rather than imposing a client limit. Claude's direct API
requires an explicit budget, so `0` falls back to 32768 for that provider.
Evaluations also accept `--max_output_tokens`, `--judge_max_output_tokens`, and
`--memory_builder_max_output_tokens` for per-run overrides. Without those flags,
`EVAL_LLM_MAX_OUTPUT_TOKENS` controls direct LLM calls;
`EVAL_JUDGE_LLM_MAX_OUTPUT_TOKENS` overrides the judge budget (otherwise it inherits
the answer budget). `TEXTUAL_MEMORY_BUILDER_MAX_OUTPUT_TOKENS` overrides textual
memory construction. Data-generation scripts use `EVAL_LLM_MAX_OUTPUT_TOKENS` too.
mem0 extraction uses `MEM0_LLM_MAX_OUTPUT_TOKENS`, then the evaluation default. Explicit CLI settings
take precedence over their environment defaults, and exported variables take
precedence over `.env`. Agent CLI turn/cost budgets and the 4096-token
injected-memory cap are separate and unchanged.

For resumable runs with the standard Qwen/DeepSeek defaults, use the wrapper:

```bash
bash scripts/run_eval_wrapper.sh --user_id 115 --mode mem0 \
    --run_dir results/llm_mem0_qwen38_27b/115
```

The wrapper defaults to `--resume --retry_failed --retry_empty --prune_invalid
--reuse_mem0_store`: successful nonempty results are kept, and failed or empty
rows are retried. Textual-memory checkpoints and existing filesystem snapshots
are reused. If no queries remain, model initialization and memory preparation
are skipped; only the summary is refreshed, retaining recorded build costs.
Mem0 also reuses its store with plain `--resume`. New stores record completion,
build settings, and an event-history digest in `mem0_store/build_state.json`.
Completed but incompatible stores are preserved and rejected, not silently
deleted or rebuilt. Legacy stores need a matching completed-run summary and
timeline coverage; their original embedding settings cannot be fully verified.
For an intentionally fresh experiment, use a new run directory and set
`WRAPPER_FLAGS=""`.

Mem0 ingestion is checkpointed per chunk. Each memory is tagged with the chunk
that wrote it. If a chunk fails, its memories, entity links, history rows and
extraction context are rolled back before the run exits. `--resume` then
continues from the last completed chunk, first cleaning up any chunk a hard kill
left behind. Finished chunks are always reused, including in stores written
before per-chunk checkpoints existed: their progress comes from
`stats.n_chunks`, and each memory's timestamp identifies the chunk that wrote it
(verified against the deterministic chunk plan, then tagged for future resumes).
A chunk whose timestamp cannot be distinguished from its neighbour's is redone.
Only an unfinished store with different settings, chunking, or source events is
rebuilt from scratch.

Rate limits (HTTP 429, `concurrent or qps limit exceeded`) are waited out with
exponential backoff — 1, 2, 4, 8, 16, 32, 64, 128 seconds (a longer server
`retry-after` hint is honoured) — for answer, judge, textual-memory and mem0
LLM/embedding calls. The error is final only after all 8 retries fail.

Full matrix over a cohort of personas and modes:

```bash
scripts/run_eval_matrix.sh --personas "101 102 103" --modes "llm_longctx llm_memory mem0"
```

Aggregate and render the summary tables:

```bash
python scripts/aggregate_eval.py --results_root results   # → results/aggregate/ (CSV/JSON summaries)
```

> **Note for agents (Claude Code / Codex):** all commands above are directly runnable from the repo root; evaluation runs make real LLM API calls, so confirm with the user before launching them.

## License

Code is released under the [MIT License](LICENSE). The sample input data and all personas derived from [facebook/gistbench](https://huggingface.co/datasets/facebook/gistbench) inherit its **CC-BY-NC-4.0** license (attribution, non-commercial).

## Citations

If you find our work helpful, please consider cite them. Thank you!

```
@article{jiang2026personamem,
  title={PersonaMem-v3: Toward Omni-Platform Personal Intelligence for Holistic User Understanding, Recommendation, and Agentic Tasks},
  author={Jiang, Bowen and Yuan, Yuan and Hao, Zhuoqun and Liu, Yuchen and Shen, Maohao and Chen, Sihao and Wornell, Gregory and Callison-Burch, Chris and Ungar, Lyle and Roth, Dan and others},
  journal={arXiv preprint arXiv:2608.21381},
  year={2026}
}

@article{jiang2025personamem2,
  title={PersonaMem-v2: Towards Personalized Intelligence via Learning Implicit User Personas and Agentic Memory},
  author={Jiang, Bowen and Yuan, Yuan and Shen, Maohao and Hao, Zhuoqun and Xu, Zhangchen and Chen, Zichen and Liu, Ziyi and Vijjini, Anvesh Rao and He, Jiashu and Yu, Hanchao and Poovendran, Radha and Wornell, Gregory and Ungar, Lyle and Roth, Dan and Chen, Sihao and Taylor, Camillo Jose},
  journal={arXiv preprint arXiv:2512.06688},
  year={2025}
}

@article{jiang2025know,
  title={Know Me, Respond to Me: Benchmarking LLMs for Dynamic User Profiling and Personalized Responses at Scale},
  author={Jiang, Bowen and Hao, Zhuoqun and Cho, Young-Min and Li, Bryan and Yuan, Yuan and Chen, Sihao and Ungar, Lyle and Taylor, Camillo J and Roth, Dan},
  journal={arXiv preprint arXiv:2504.14225},
  year={2025}
}
```

