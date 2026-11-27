from __future__ import annotations

import os
import re
import csv
import json
import time
from datetime import datetime, timezone


DEFAULT_LLM_MAX_OUTPUT_TOKENS = 32768

# Exponential backoff for rate-limited LLM / embedding calls: the first failure
# waits 1s, then 2s, ... 128s, with one retry after each wait. After the last
# wait fails the error is final (1 initial attempt + 8 retries = 9 calls).
RATE_LIMIT_BACKOFF_S = (1, 2, 4, 8, 16, 32, 64, 128)

_RATE_LIMIT_MARKERS = (
    "429", "too many requests", "rate limit", "rate_limit", "ratelimit",
    "qps limit", "concurrent or qps", "concurrency limit", "throttl",
    "resource_exhausted",
)
_RETRY_HINT_PATTERNS = (
    re.compile(r"retry[- ]after[\"': ]+([\d.]+)"),
    re.compile(r"retry in ([\d.]+)s"),
)


def is_rate_limit_error(exc: BaseException) -> bool:
    """True for HTTP 429 and provider "concurrent or qps limit exceeded" errors.

    Follows explicit `raise ... from` chains so wrapped provider errors (such as
    mem0's `LLMError("LLM extraction failed: ... 429 ...")`) are recognised."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "status_code", None) == 429:
            return True
        low = str(exc).lower()
        if any(marker in low for marker in _RATE_LIMIT_MARKERS):
            return True
        exc = exc.__cause__
    return False


def rate_limit_delay(exc: BaseException, retry_index: int,
                     backoff=RATE_LIMIT_BACKOFF_S) -> float:
    """Seconds to wait before retry number `retry_index` (0-based).

    The backoff schedule is a floor: a longer server hint ("retry in 45s" /
    "retry-after: 45") is honoured, capped at the schedule's longest wait."""
    delay = backoff[min(retry_index, len(backoff) - 1)]
    low = str(exc).lower()
    for pattern in _RETRY_HINT_PATTERNS:
        match = pattern.search(low)
        if match:
            return max(delay, min(float(match.group(1)), backoff[-1]))
    return delay


def retry_on_rate_limit(call, *, label: str = "LLM", backoff=RATE_LIMIT_BACKOFF_S,
                        is_rate_limit=is_rate_limit_error):
    """Run `call()`, waiting out rate limits with exponential backoff.

    Anything that is not a rate limit propagates immediately. When every retry
    in `backoff` is rate limited, the last error is raised (final failure)."""
    for retry in range(len(backoff) + 1):
        try:
            return call()
        except Exception as exc:
            if retry == len(backoff) or not is_rate_limit(exc):
                raise
            delay = rate_limit_delay(exc, retry, backoff)
            print(f"[{label}] rate limited ({type(exc).__name__}: {str(exc)[:200]}); "
                  f"retry {retry + 1}/{len(backoff)} in {delay:g}s", flush=True)
            time.sleep(delay)


def resolve_max_output_tokens(value=None, *, env_vars=("EVAL_LLM_MAX_OUTPUT_TOKENS",),
                              default=DEFAULT_LLM_MAX_OUTPUT_TOKENS) -> int:
    """Explicit value > ordered environment overrides > default; 0 omits the cap."""
    if value is None:
        value = next((os.environ[name] for name in env_vars if os.getenv(name)), default)
    try:
        budget = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_output_tokens must be a non-negative integer") from exc
    if budget < 0:
        raise ValueError("max_output_tokens must be a non-negative integer")
    return budget


class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def extract_json_from_response(response_text: str):
    """Extract JSON from an LLM response that may contain markdown fences or extra text."""
    if not response_text:
        return None

    # Try to find JSON inside ```json ... ``` fences
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', response_text, re.DOTALL)
    if match:
        candidate = match.group(1).strip()
    else:
        candidate = response_text.strip()

    # Try direct parse first
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Fallback: try json_repair
    try:
        import json_repair
        return json_repair.loads(candidate)
    except Exception:
        pass

    # Last resort: find first [ ... ] or { ... } block
    for open_char, close_char in [('[', ']'), ('{', '}')]:
        start = candidate.find(open_char)
        end = candidate.rfind(close_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(candidate[start:end + 1])
            except json.JSONDecodeError:
                continue

    return None


def unix_to_formatted(unix_ts: int) -> str:
    """Convert a Unix timestamp to 'HH:MM, MM/DD/YYYY' format in UTC."""
    dt = datetime.fromtimestamp(unix_ts, tz=timezone.utc)
    return dt.strftime("%H:%M, %m/%d/%Y")


def save_rows_to_csv(rows: list[dict], filepath: str) -> None:
    """Save a list of dicts to a CSV file."""
    if not rows:
        return
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_rows_from_csv(filepath: str) -> list[dict]:
    """Load a CSV file into a list of dicts."""
    if not os.path.exists(filepath):
        return []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)
