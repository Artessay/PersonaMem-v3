#!/usr/bin/env bash
# Full-cohort counterpart of command_single_user.sh.
#
# Runs the three baselines over every persona with backend/{uid}/test.json
# (100 users), reusing everything already under results/{label}/{uid}/:
#   * run_eval_wrapper.sh defaults to --resume --retry_failed --retry_empty
#     --prune_invalid --reuse_mem0_store: successful rows, textual-memory
#     checkpoints and mem0 stores are kept; only failed/missing queries rerun.
#   * A (mode,uid) whose results.csv already has a valid row for every
#     non-retired query in test.json is skipped entirely (idempotent reruns).
# In particular the 115 results produced by command_single_user.sh are kept;
# 115 is only topped up (longctx 16, memory 19, mem0 6 outstanding queries).
#
# Usage:
#   bash command_full.sh
#   USERS="115 116" MODES="llm_longctx" bash command_full.sh   # smoke test
#   SKIP_USERS=115 bash command_full.sh                        # leave 115 untouched
#   FORCE=1 bash command_full.sh                               # rerun even complete pairs
#   DRY_RUN=1 bash command_full.sh                             # print the plan only
#   TAG=fresh WRAPPER_FLAGS="" bash command_full.sh             # fresh experiment, new dirs
#
# Logs: results/_logs/{label}.{uid}.{stdout,stderr}
# Aggregates: results/aggregate/ (per-mode summaries + final comparison.csv)
set -uo pipefail
set +m
cd "$(dirname "${BASH_SOURCE[0]}")"

active_pid=""
stop_run() {
  local rc="$1"
  trap '' INT TERM
  echo "[stop] stopping experiment processes; saved results are kept for resume" >&2
  active_pid="${active_pid:-$(jobs -pr)}"
  if [[ -n "$active_pid" ]]; then
    kill -TERM -- "-$active_pid" 2>/dev/null || true
    for ((attempt=0; attempt<100; attempt++)); do
      kill -0 -- "-$active_pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL -- "-$active_pid" 2>/dev/null || true
    wait "$active_pid" 2>/dev/null || true
  fi
  exit "$rc"
}
trap 'stop_run 130' INT
trap 'stop_run 143' TERM

TAG="${TAG:-qwen38_27b}"
MODES="${MODES:-llm_longctx llm_memory mem0}"
SKIP_USERS="${SKIP_USERS:-}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
if [[ "$DRY_RUN" != "1" ]] && ! command -v setsid >/dev/null; then
  echo "ERROR: setsid (util-linux) is required to supervise experiment processes" >&2
  exit 2
fi

# Full cohort = numeric backend dirs that actually have test.json. Do NOT take
# the 998 ids from data/gistbench_input.csv: run_eval.py exits 2 without test.json.
users=()
if [[ -n "${USERS:-}" ]]; then
  read -r -a users <<< "$USERS"
else
  for f in backend/*/test.json; do
    [[ -f "$f" ]] || continue
    uid="${f#backend/}"; uid="${uid%/test.json}"
    [[ "$uid" =~ ^[0-9]+$ ]] && users+=("$uid")
  done
  mapfile -t users < <(printf '%s\n' "${users[@]}" | sort -n)
fi
((${#users[@]})) || { echo "ERROR: no users found (need backend/{uid}/test.json)" >&2; exit 2; }
read -r -a modes <<< "$MODES"
((${#modes[@]})) || { echo "ERROR: MODES is empty" >&2; exit 2; }

declare -A skip=()
for u in $SKIP_USERS; do skip["$u"]=1; done

label_for() {
  case "$1" in
    llm_longctx) printf 'llm_longctx_%s' "$TAG" ;;
    llm_memory)  printf 'llm_memory_%s' "$TAG" ;;
    mem0)        printf 'llm_mem0_%s' "$TAG" ;;
    *) echo "ERROR: unknown mode $1" >&2; return 1 ;;
  esac
}

# "Complete" = every non-retired test query has an ok row with a non-empty
# response. Retired task types are excluded, matching aggregate_eval.py.
is_complete() {
  local uid="$1" csv="$2"
  [[ -f "$csv" && -f "backend/$uid/test.json" ]] || return 1
  python - "$uid" "$csv" <<'PY'
import csv, json, sys
from pathlib import Path
from evaluation.task_registry import DROPPED_TASK_TYPES, normalize_task_type
uid, csv_path = sys.argv[1], sys.argv[2]
try:
    csv.field_size_limit(10_000_000)
    tests = json.loads((Path("backend") / uid / "test.json").read_text(encoding="utf-8"))
    expected = {q["query_id"] for q in tests
                if normalize_task_type(q.get("task_type", "")) not in DROPPED_TASK_TYPES}
    with open(csv_path, newline="", encoding="utf-8") as f:
        ok = {r["query_id"] for r in csv.DictReader(f)
              if (r.get("status") or "") == "ok"
              and (r.get("agent_response") or "").strip()}
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
sys.exit(0 if expected and expected <= ok else 1)
PY
}

# comparison.csv is rewritten by every aggregate_eval.py call, so the final
# pass always covers all three labels (even when MODES is a subset).
all_labels=()
for m in llm_longctx llm_memory mem0; do all_labels+=("$(label_for "$m")"); done
labels_csv="$(IFS=,; echo "${all_labels[*]}")"

failed=()
ran=0
skipped=0

for mode in "${modes[@]}"; do
  label="$(label_for "$mode")" || exit 2
  extra=()
  [[ "$mode" == "llm_memory" ]] && extra=(--memory_builder_max_output_tokens 0 --memory_builder_timeout 600)

  echo "=== $mode -> results/$label/ (${#users[@]} users) ==="
  for uid in "${users[@]}"; do
    rundir="results/$label/$uid"
    if [[ -n "${skip[$uid]:-}" ]]; then
      echo "[skip] $label/$uid — SKIP_USERS"
      skipped=$((skipped + 1))
      continue
    fi
    if [[ "$FORCE" != "1" ]] && is_complete "$uid" "$rundir/results.csv"; then
      echo "[skip] $label/$uid — already complete"
      skipped=$((skipped + 1))
      continue
    fi

    cmd=(bash scripts/run_eval_wrapper.sh --user_id "$uid" --mode "$mode" --run_dir "$rundir")
    if ((${#extra[@]})); then cmd+=("${extra[@]}"); fi
    if [[ "$DRY_RUN" == "1" ]]; then
      printf '[dry-run]'; printf ' %q' "${cmd[@]}"; printf '\n'
      continue
    fi

    mkdir -p results/_logs
    out="results/_logs/$label.$uid.stdout"
    err="results/_logs/$label.$uid.stderr"
    echo "[run ] $label/$uid -> $rundir  (log: $err)"
    # The runner also exits if this supervisor is forcibly killed.
    PM3_SUPERVISOR_PID=$$ setsid "${cmd[@]}" >"$out" 2>"$err" &
    active_pid=$!
    if wait "$active_pid"; then
      active_pid=""
      echo "[done] $label/$uid"
      ran=$((ran + 1))
    else
      rc=$?
      # Do not treat a user interruption as an ordinary failed persona.
      if [[ "$rc" == 130 || "$rc" == 143 || "$rc" == 137 ]]; then
        stop_run "$rc"
      fi
      active_pid=""
      echo "[fail] $label/$uid exit=$rc — see $err" >&2
      failed+=("$label/$uid (exit=$rc) — $err")
    fi
  done

  if [[ "$DRY_RUN" != "1" ]]; then
    python scripts/aggregate_eval.py --results_root results --modes "$label" \
      || echo "[warn] aggregate failed for $label" >&2
  fi
done

if [[ "$DRY_RUN" != "1" ]]; then
  echo "=== final aggregate: $labels_csv ==="
  python scripts/aggregate_eval.py --results_root results --modes "$labels_csv" \
    || echo "[warn] final aggregate failed" >&2
fi

echo "=== summary: ran=$ran skipped=$skipped failed=${#failed[@]} ==="
if ((${#failed[@]})); then
  printf '  %s\n' "${failed[@]}" >&2
  exit 1
fi
