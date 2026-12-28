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
"""Retry and model-fallback policy shared by every LLM provider.

``503 UNAVAILABLE`` means the serving pool of *that model* is saturated. Retrying
the same model forever only burns wall-clock time, so the policy is:

1. Retry the current model a bounded number of times with exponential backoff
   and jitter.
2. On persistent saturation, or on an exhausted daily quota, flag the model for
   an hour and move to the next model in the chain.
3. Once a model answers, keep using it for the rest of the run.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from loguru import logger

from code_reviewer.model_health import ModelHealthStore
from code_reviewer.utils import _safe_str

# Fallback chains are provider-specific: a Gemini model name means nothing to
# OpenAI, so only Gemini ships a default and every other provider needs the
# configured model to name its own fallbacks.
DEFAULT_MODEL_CHAINS: dict[str, list[str]] = {
    "gemini": ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
}

_SATURATION_STATUSES = {"UNAVAILABLE", "INTERNAL", "SERVICE_UNAVAILABLE", "UNKNOWN"}
_TRANSIENT_STATUSES = {"DEADLINE_EXCEEDED", "ABORTED"}


class ErrorKind(StrEnum):
    """How an LLM API failure should be handled."""

    SATURATION = "saturation"
    RATE_LIMIT = "rate_limit"
    QUOTA = "quota"
    MODEL_NOT_FOUND = "model_not_found"
    TRANSIENT = "transient"
    FATAL = "fatal"


@dataclass
class RetryPolicy:
    """Bounded retry budget for a single model."""

    max_attempts: int = 3
    initial_wait: float = 2.0
    max_wait: float = 20.0
    # When enabled, a model whose daily quota is exhausted is skipped after one
    # try instead of burning the retry budget on a quota that resets tomorrow.
    fail_fast_on_daily_quota: bool = True

    @classmethod
    def from_env(cls) -> RetryPolicy:
        """Build the policy from the ``LLM_*`` environment variables."""
        return cls(
            max_attempts=_env_int("LLM_MAX_ATTEMPTS", 3, minimum=1),
            initial_wait=_env_float("LLM_INITIAL_BACKOFF_SECONDS", 2.0),
            max_wait=_env_float("LLM_MAX_BACKOFF_SECONDS", 20.0),
            fail_fast_on_daily_quota=os.getenv("LLM_FAIL_FAST_ON_DAILY_QUOTA", "1") == "1",
        )


@dataclass
class CallResult:
    """Outcome of running a callable across the model chain."""

    text: str | None = None
    model: str = ""
    attempts: int = 0
    errors: list[str] = field(default_factory=list)
    rejected_text: str | None = None

    @property
    def ok(self) -> bool:
        """Whether a model produced text."""
        return bool(self.text)


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(minimum, int(str(raw).strip()))
    except ValueError:
        logger.warning(f"Invalid {name}={raw!r}; using {default}")
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(minimum, float(str(raw).strip()))
    except ValueError:
        logger.warning(f"Invalid {name}={raw!r}; using {default}")
        return default


def _status_code(error: BaseException) -> int | None:
    """Best-effort HTTP status code from a provider exception."""
    for attribute in ("code", "status_code"):
        value = getattr(error, attribute, None)
        if isinstance(value, int):
            return value
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _status_name(error: BaseException) -> str:
    status = getattr(error, "status", None)
    return status.upper() if isinstance(status, str) else ""


def _is_transport_error(error: BaseException) -> bool:
    if isinstance(error, TimeoutError | ConnectionError):
        return True
    name = type(error).__name__.lower()
    return "timeout" in name or "connect" in name


def classify(error: BaseException) -> ErrorKind:
    """Map a provider exception to the handling policy.

    Providers expose the HTTP status differently (``google.genai`` uses ``code``,
    OpenAI and Anthropic use ``status_code``), so the status is read defensively.
    Unknown failures stay retryable but never flag a model: only an explicit 5xx
    is evidence of provider-side saturation.
    """
    code = _status_code(error)
    if code is not None:
        if code >= 500:
            return ErrorKind.SATURATION
        if code == 429:
            return ErrorKind.RATE_LIMIT
        if code == 404:
            return ErrorKind.MODEL_NOT_FOUND
        if 400 <= code < 500:
            return ErrorKind.FATAL
    if _is_transport_error(error):
        return ErrorKind.TRANSIENT
    status = _status_name(error)
    if status in _SATURATION_STATUSES:
        return ErrorKind.SATURATION
    if status in _TRANSIENT_STATUSES:
        return ErrorKind.TRANSIENT
    return ErrorKind.TRANSIENT


def backoff_delay(
    attempt: int,
    initial_wait: float,
    max_wait: float,
    rng: random.Random | None = None,
) -> float:
    """Exponential backoff with equal jitter.

    Half of the exponential delay is fixed so retries never hammer the API
    immediately; the other half is random so parallel jobs desynchronize.
    """
    if initial_wait <= 0 or max_wait <= 0:
        return 0.0
    generator = rng or random
    base = min(max_wait, initial_wait * (2 ** max(0, attempt)))
    half = base / 2.0
    # Jitter does not need cryptographic randomness (bandit B311).
    return half + generator.uniform(0.0, half)  # nosec B311


def _split_models(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def resolve_chain(
    primary: str | None,
    fallbacks: str | None = None,
    override: str | None = None,
    provider: str = "gemini",
) -> list[str]:
    """Build the ordered, de-duplicated list of models to try."""
    override_models = _split_models(override)
    if override_models:
        return list(dict.fromkeys(override_models))

    chain = _split_models(primary)
    explicit_fallbacks = _split_models(fallbacks)
    if explicit_fallbacks:
        chain.extend(explicit_fallbacks)
    elif provider == "gemini":
        chain.extend(DEFAULT_MODEL_CHAINS["gemini"])
    return list(dict.fromkeys(chain))


def prioritize(chain: Sequence[str], model: str) -> list[str]:
    """Move a model that just worked to the front of the chain."""
    rest = [candidate for candidate in chain if candidate != model]
    return [model, *rest]


def health_key(provider: str, model: str) -> str:
    """Key under which a model's health is tracked."""
    return f"{provider}:{model}"


def call_with_fallback(
    chain: Sequence[str],
    call: Callable[[str], str | None],
    *,
    health: ModelHealthStore,
    provider: str = "gemini",
    policy: RetryPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    validate: Callable[[str], bool] | None = None,
) -> CallResult:
    """Run *call* against each usable model until one answers.

    Args:
        chain: Ordered model names, best first.
        call: ``call(model) -> text | None``; may raise provider exceptions.
        health: Store used to skip and flag saturated models.
        provider: Provider name, used to namespace the health keys.
        policy: Retry budget per model.
        sleep: Injectable sleep, used by tests.
        rng: Injectable randomness for jitter, used by tests.
        validate: Optional predicate on the answer text. An answer that fails it
            counts as a failed attempt, so the chain retries and falls back
            instead of pinning a model that answered unusably.

    Returns:
        The last successful result, or an empty result when every model failed.
        ``rejected_text`` keeps the last answer that failed *validate*.
    """
    policy = policy or RetryPolicy()
    candidates = _usable_candidates(chain, health, provider)

    result = CallResult()
    for model in candidates:
        text, kind, error, rejected, used = _attempt_model(
            model, call, policy=policy, sleep=sleep, rng=rng, errors=result.errors, validate=validate
        )
        result.attempts += used
        if rejected is not None:
            result.rejected_text = rejected
        if text:
            result.text = text
            result.model = model
            return result
        if kind in (ErrorKind.SATURATION, ErrorKind.QUOTA, ErrorKind.MODEL_NOT_FOUND):
            health.block(
                health_key(provider, model),
                code=_status_code(error) if error is not None else None,
                reason=_safe_str(error) if error is not None else "",
            )
        if kind is ErrorKind.FATAL:
            logger.error(f"Aborting model fallback: {model} failed with a non model-specific error")
            break

    return result


def _usable_candidates(chain: Sequence[str], health: ModelHealthStore, provider: str) -> list[str]:
    """Drop flagged models, falling back to the full chain when all are flagged."""
    blocked = health.blocked_models()
    candidates = [model for model in chain if health_key(provider, model) not in blocked]
    if blocked:
        blocked_label = ", ".join(sorted(blocked))
        logger.info(f"Skipping flagged models: {blocked_label}")
    if not candidates:
        logger.warning("Every candidate model is flagged as saturated; trying the full chain anyway")
        return list(chain)
    return candidates


def _attempt_model(
    model: str,
    call: Callable[[str], str | None],
    *,
    policy: RetryPolicy,
    sleep: Callable[[float], None],
    rng: random.Random | None,
    errors: list[str],
    validate: Callable[[str], bool] | None = None,
) -> tuple[str | None, ErrorKind | None, BaseException | None, str | None, int]:
    """Retry one model up to the policy budget.

    Returns ``(text, last_kind, last_error, last_rejected, attempts_used)``.
    """
    last_kind: ErrorKind | None = None
    last_error: BaseException | None = None
    last_rejected: str | None = None
    for attempt in range(policy.max_attempts):
        text, kind, error, rejected = _try_once(model, call, policy, errors, attempt, validate=validate)
        if text:
            logger.info(f"Model {model} answered after {attempt + 1} attempt(s)")
            return text, None, None, None, attempt + 1
        last_kind, last_error = kind, error
        if rejected is not None:
            last_rejected = rejected
        if kind in (ErrorKind.FATAL, ErrorKind.MODEL_NOT_FOUND):
            return None, kind, error, last_rejected, attempt + 1
        if kind is ErrorKind.QUOTA and policy.fail_fast_on_daily_quota:
            logger.warning(f"Model {model} has no quota left; switching to the next model")
            return None, kind, error, last_rejected, attempt + 1
        if attempt + 1 < policy.max_attempts:
            _sleep_before_retry(model, attempt, policy, sleep, rng)
    return None, last_kind, last_error, last_rejected, policy.max_attempts


def _try_once(
    model: str,
    call: Callable[[str], str | None],
    policy: RetryPolicy,
    errors: list[str],
    attempt: int,
    *,
    validate: Callable[[str], bool] | None = None,
) -> tuple[str | None, ErrorKind | None, BaseException | None, str | None]:
    """Run a single attempt and classify its failure, if any."""
    try:
        text = call(model)
    except Exception as error:  # pylint: disable=broad-exception-caught
        kind = classify(error)
        errors.append(f"{model}: {_safe_str(error)}")
        logger.warning(
            f"Model {model} attempt {attempt + 1}/{policy.max_attempts} failed " f"({kind.value}): {_safe_str(error)}"
        )
        if kind is ErrorKind.RATE_LIMIT and _looks_like_daily_quota_exhausted(error):
            logger.warning(f"Model {model} reported an exhausted daily quota")
            return None, ErrorKind.QUOTA, error, None
        return None, kind, error, None
    if text and (validate is None or validate(text)):
        return text, None, None, None
    if text:
        errors.append(f"{model}: answer failed validation")
        logger.warning(f"Model {model} attempt {attempt + 1}/{policy.max_attempts} returned an unreadable answer")
        return None, ErrorKind.TRANSIENT, None, text
    errors.append(f"{model}: empty response")
    logger.warning(f"Model {model} attempt {attempt + 1}/{policy.max_attempts} returned an empty response")
    return None, ErrorKind.TRANSIENT, None, None


def _sleep_before_retry(
    model: str,
    attempt: int,
    policy: RetryPolicy,
    sleep: Callable[[float], None],
    rng: random.Random | None,
) -> None:
    """Wait before the next attempt, unless the computed delay is zero."""
    delay = backoff_delay(attempt, policy.initial_wait, policy.max_wait, rng)
    if delay > 0:
        logger.warning(f"Retrying {model} in {delay:.1f}s")
        sleep(delay)


# Structured evidence of a quota that cannot recover inside the run. Free text is
# not trusted: response bodies carry unrelated words (a model named
# "daily-review", a "requests per day remaining" counter inside a per-minute
# rejection), so a daily quota is recognized from the provider's own fields —
# a per-day quota id, or `insufficient_quota` as the billing code of the error
# object — plus a few unambiguous phrasings.
_QUOTA_ID_PATTERN = re.compile(r"""['"]quotaid['"]\s*:\s*['"]([^'"]+)['"]""", re.IGNORECASE)
_DURABLE_QUOTA_ID = re.compile(r"per[_ ]?day", re.IGNORECASE)
_DAILY_QUOTA_PHRASES = (
    "daily quota exceeded",
    "daily quota exhausted",
    "daily limit exceeded",
    "exceeded your daily quota",
    "exceeded your daily limit",
    "requests per day exceeded",
    "per day exceeded",
)


def _looks_like_daily_quota_exhausted(error: BaseException | str) -> bool:
    """Detect daily quota exhaustion from structured fields and clear phrasing.

    A per-minute limit reports the same "exceeded your current quota" sentence
    and may even echo the remaining daily counter, so it must stay a retryable
    rate limit: only a per-day quota id or a billing insufficient-quota code
    counts, and a per-day id wins when the error lists several violations.
    """
    text = _error_text(error) if isinstance(error, BaseException) else (error or "")
    if any(_DURABLE_QUOTA_ID.search(quota_id) for quota_id in _QUOTA_ID_PATTERN.findall(text)):
        return True
    if isinstance(error, BaseException) and _has_billing_quota_code(error):
        return True
    lowered = text.lower()
    return any(phrase in lowered for phrase in _DAILY_QUOTA_PHRASES)


def _payload_roots(error: BaseException) -> list[object]:
    """Decoded response payloads a provider attached to *error*, if any."""
    roots: list[object] = []
    details = getattr(error, "details", None)
    if isinstance(details, dict | list):
        roots.append(details)
    response = getattr(error, "response", None)
    if response is not None:
        try:
            roots.append(response.json())
        except Exception:  # pylint: disable=broad-exception-caught
            body = getattr(response, "text", None)
            if isinstance(body, str) and body.strip():
                with contextlib.suppress(ValueError):
                    roots.append(json.loads(body))
    return roots


def _walk_dicts(node: object):
    """Yield every dict nested inside *node*."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_dicts(value)


def _has_billing_quota_code(error: BaseException) -> bool:
    """Whether ``error.code``/``error.type`` is the billing quota code.

    Only the provider's own error envelope counts: a ``code`` at the top level,
    a ``type`` somewhere in metadata, or the same text quoted inside a message
    is not evidence of an exhausted quota.
    """
    for root in _payload_roots(error):
        for node in _walk_dicts(root):
            envelope = node.get("error")
            if not isinstance(envelope, dict):
                continue
            for key in ("code", "type"):
                value = envelope.get(key)
                if isinstance(value, str) and value.strip().lower() == "insufficient_quota":
                    return True
    return False


def _error_text(error: BaseException) -> str:
    """Every text a provider put on *error*, including the HTTP body.

    ``requests.HTTPError`` only carries the status line in ``str(error)``; the
    quota details live in the response body, so they are read from there too.
    """
    parts = [str(error)]
    response = getattr(error, "response", None)
    if response is not None:
        body = getattr(response, "text", None)
        if isinstance(body, str):
            parts.append(body)
    for attribute in ("message", "details"):
        value = getattr(error, attribute, None)
        if value:
            parts.append(str(value))
    return " ".join(parts)
