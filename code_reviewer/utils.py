#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
"""Utility functions — text chunking, string processing, and model response helpers."""

import re

from loguru import logger

CHAR_PER_TOKEN_ESTIMATE = 2.0


def calculate_char_budget(token_limit: int, overhead_pct: float = 0.2) -> int:
    """Compute safe character budget from a model token limit.

    Args:
        token_limit: Model's input_token_limit from client.models.get().
        overhead_pct: Fraction reserved for prompt/formatting overhead.

    Returns:
        Maximum character count that fits within the available token budget.
    """
    available_tokens = int(token_limit * (1 - overhead_pct))
    return int(available_tokens * CHAR_PER_TOKEN_ESTIMATE)


def chunk_string(input_string: str, chunk_size: int) -> list[str]:
    """Chunk a string into pieces of at most *chunk_size* characters."""
    chunked_inputs = []
    for i in range(0, len(input_string), chunk_size):
        chunked_inputs.append(input_string[i : i + chunk_size])
    return chunked_inputs


def _candidate_parts(response) -> list:
    """Return the content parts of the first candidate, or an empty list."""
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, list | tuple) or not candidates:
        return []
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None)
    if isinstance(parts, list | tuple):
        return list(parts)
    return []


def _answer_parts_text(parts) -> str | None:
    """Join the non-thought answer parts of a Gemini candidate."""
    text = "".join(
        part.text
        for part in parts
        if isinstance(getattr(part, "text", None), str) and not getattr(part, "thought", False)
    )
    if text.strip():
        return text
    return None


def _extract_model_text(response) -> str | None:
    """Best-effort extraction of the answer text from a Gemini SDK response.

    Thinking models return their reasoning as parts flagged ``thought=True``.
    Those parts are prose, never the JSON review, so they are skipped; mixing
    them into the payload turns a valid answer into an unreadable one. When the
    candidate carries only thought parts there is no answer to parse, so return
    ``None`` and let the caller retry or fall back to another model.
    """
    if response is None:
        return None
    parts = _candidate_parts(response)
    answer = _answer_parts_text(parts) if parts else None
    if answer is not None:
        return answer
    if any(getattr(part, "thought", False) for part in parts):
        logger.warning("Gemini response carried only thought parts; no answer text to parse")
        return None
    return getattr(response, "text", None)


def _safe_str(obj) -> str:
    """Best-effort stringify without raising."""
    try:
        return str(obj)
    except Exception:  # pylint: disable=broad-exception-caught
        return repr(obj)


def _get_usage_metadata(response) -> dict:
    """Extract usage metadata from a Gemini SDK response (best-effort)."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {}

    # SDK may return an object with attributes; keep this defensive.
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)

    # Some SDK versions may expose dict-like usage metadata.
    if prompt_tokens is None and isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_token_count")
        output_tokens = usage.get("candidates_token_count")
        total_tokens = usage.get("total_token_count")

    out: dict = {}
    if prompt_tokens is not None:
        out["prompt_tokens"] = int(prompt_tokens)
    if output_tokens is not None:
        out["output_tokens"] = int(output_tokens)
    if total_tokens is not None:
        out["total_tokens"] = int(total_tokens)
    return out


def create_suggestion_fence(suggestion: str) -> str:
    """Create a suggestion code block with dynamic fence sizing.

    Ensures the fence cannot be terminated early by backticks in the
    suggestion content. Uses a fence size that exceeds the longest
    backtick run found in the suggestion.

    Args:
        suggestion: The code suggestion to wrap

    Returns:
        A formatted suggestion block with safe fence delimiters
    """
    # Find the longest sequence of backticks in the suggestion
    backtick_runs = re.findall(r"`+", suggestion)
    max_backticks = max((len(run) for run in backtick_runs), default=0)

    # Use at least 3 backticks, but more if needed to exceed max found
    fence_size = max(3, max_backticks + 1)
    fence = "`" * fence_size

    return f"\n{fence}suggestion\n{suggestion}\n{fence}"
