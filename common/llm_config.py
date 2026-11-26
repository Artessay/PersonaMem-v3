"""Shared completion budgets for direct LLM calls and memory extraction."""

import os

DEFAULT_LLM_MAX_OUTPUT_TOKENS = 32768


def resolve_max_output_tokens(value=None) -> int:
    """Explicit value > environment > default. Zero uses the provider default."""
    if value is None:
        value = os.getenv("LLM_MAX_OUTPUT_TOKENS") or DEFAULT_LLM_MAX_OUTPUT_TOKENS
    try:
        budget = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_output_tokens must be a non-negative integer") from exc
    if budget < 0:
        raise ValueError("max_output_tokens must be a non-negative integer")
    return budget
