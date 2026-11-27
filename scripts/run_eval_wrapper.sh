#!/usr/bin/env bash
# Thin wrapper around evaluation/run_eval.py.
#
# Supplies the standard resume flags so callers only need the per-run args:
#
#   bash scripts/run_eval_wrapper.sh --user_id 115 --mode llm_longctx \
#       --run_dir results/llm_longctx_qwen38_27b/115
#
# Defaults:
#   --resume --retry_failed --retry_empty --prune_invalid --reuse_mem0_store
#
# Completed results, textual-memory checkpoints, and filesystem snapshots are
# reused on resume. Mem0 reuses a verified completed store; a missing store is
# built normally. Incomplete or incompatible Mem0 stores fail without deletion.
# A run with no pending queries skips model and memory preparation entirely.
#
# All other args are passed through untouched. Model selection is handled by
# run_eval.py via EVAL_MODEL / EVAL_JUDGE_MODEL or explicit CLI args.
# Resume flags already present on the command line are not duplicated.
#
# Env knobs:
#   WRAPPER_FLAGS="..."                  replace the default flag list;
#                                       set to "" for a fresh full run
#   WRAPPER_DRY_RUN=1                   print the command without running it
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DEFAULT_FLAGS="${WRAPPER_FLAGS---resume --retry_failed --retry_empty --prune_invalid --reuse_mem0_store}"

# True when "$want" (either `--flag` or `--flag=value`) appears in "$@".
has_arg() {
  local want="$1" a
  shift
  for a in "$@"; do
    [[ "$a" == "$want" || "$a" == "$want="* ]] && return 0
  done
  return 1
}

args=()
flags=()
read -r -a flags <<< "$DEFAULT_FLAGS" || true
for f in "${flags[@]}"; do
  has_arg "$f" "$@" || args+=("$f")
done

args+=("$@")

{
  printf '[run_eval_wrapper] python -u evaluation/run_eval.py'
  printf ' %q' "${args[@]}"
  printf '\n'
} >&2

if [[ "${WRAPPER_DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

exec python -u evaluation/run_eval.py "${args[@]}"
