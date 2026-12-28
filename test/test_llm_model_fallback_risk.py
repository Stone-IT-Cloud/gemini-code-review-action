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
"""Quota recognition across the provider error shapes (issue #71).

A daily quota that is already exhausted cannot recover inside the run, so the
model must be flagged and skipped after one try instead of burning the retry
budget. Providers report that quota in different places: a structured
``QuotaFailure`` for Gemini and the JSON body of a ``requests.HTTPError`` for
the OpenAI-compatible clients.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests
from google.genai import errors as genai_errors

from code_reviewer.llm.base import LLMClient, LLMConfig, LLMResponse
from code_reviewer.llm.resilience import ErrorKind, RetryPolicy, call_with_fallback, classify
from code_reviewer.llm.review import run_review
from code_reviewer.main import _should_fail_on_parse
from code_reviewer.model_health import ModelHealthStore
from code_reviewer.review_formatter import ParseOutcome, format_unavailable_review

QUOTA_ID = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


def gemini_quota_error(quota_id: str = QUOTA_ID) -> Exception:
    """Real ``google.genai`` 429 carrying a structured ``QuotaFailure``."""
    return genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "You exceeded your current quota, please check your plan and billing details.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id}],
                    }
                ],
            }
        },
    )


def openai_quota_error(status: int = 429) -> Exception:
    """``requests.HTTPError`` whose quota text lives only in the response body."""
    return _http_error(
        status,
        {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota"}},
    )


def _http_error(status: int, payload: dict) -> Exception:
    """Build a real ``requests.HTTPError`` carrying *payload* as its body."""
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()  # pylint: disable=protected-access
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        return error
    raise AssertionError("raise_for_status did not raise")


def no_sleep(_seconds: float) -> None:
    """Skip real backoff waits in tests."""


def _policy() -> RetryPolicy:
    return RetryPolicy(max_attempts=3, initial_wait=0.0, max_wait=0.0)


def _health() -> ModelHealthStore:
    return ModelHealthStore(path=None, ttl_seconds=3600, clock=lambda: 1000.0)


class TestQuotaRecognition:
    """Every wire shape of the same daily quota maps to one policy."""

    def test_structured_gemini_quota_is_recognized(self):
        assert "perday" in str(gemini_quota_error()).lower()

    def test_per_minute_quota_is_retried_and_never_flagged(self):
        """A per-minute limit recovers on its own: same wording, different policy."""
        health = _health()

        def call(_model: str) -> str | None:
            raise gemini_quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier")

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert result.attempts == 6
        assert health.blocked_models() == set()

    def test_daily_marker_wins_when_per_minute_is_also_reported(self):
        """A 429 naming both violations is still an exhausted daily quota."""
        error = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "You exceeded your current quota.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"},
                                {"quotaId": QUOTA_ID},
                            ],
                        }
                    ],
                }
            },
        )
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise error
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "fallback"]
        assert result.model == "fallback"
        assert health.is_blocked("gemini:primary")

    def test_unrelated_daily_word_in_the_body_does_not_flag(self):
        """Response metadata can contain the word daily without a quota claim."""
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise _http_error(429, {"error": {"message": "Too Many Requests"}, "model": "daily-review"})
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "primary", "primary", "fallback"]
        assert result.model == "fallback"
        assert not health.is_blocked("gemini:primary")

    def test_model_name_with_rpd_substring_does_not_flag(self):
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise _http_error(429, {"error": {"message": "Too Many Requests"}, "model": "sharpdev/code-review"})
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "primary", "primary", "fallback"]
        assert result.model == "fallback"
        assert not health.is_blocked("gemini:primary")

    def test_per_minute_message_echoing_the_daily_counter_does_not_flag(self):
        health = _health()

        def call(_model: str) -> str | None:
            raise _http_error(
                429,
                {"error": {"message": "Per-minute limit exceeded. Requests per day remaining: 500."}},
            )

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert result.attempts == 6
        assert health.blocked_models() == set()

    def test_billing_code_inside_a_model_name_does_not_flag(self):
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise _http_error(
                    429,
                    {
                        "error": {"code": "rate_limit_exceeded", "message": "Too Many Requests"},
                        "model": "acme/insufficient_quota-benchmark",
                    },
                )
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "primary", "primary", "fallback"]
        assert result.model == "fallback"
        assert not health.is_blocked("gemini:primary")

    def test_billing_code_as_model_name_does_not_flag(self, tmp_path):
        """A billing code in model metadata is not evidence of quota."""
        path = tmp_path / "health.json"
        original = b'{ "models" : {}, "version" : 1 }\n'
        path.write_bytes(original)
        health = ModelHealthStore(str(path), clock=lambda: 1000.0)
        calls: list[str] = []

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise _http_error(
                    429,
                    {"error": {"code": "rate_limit_exceeded"}, "model": "insufficient_quota"},
                )
            return "[]"

        result = call_with_fallback(["primary", "backup"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert result.model == "backup"
        assert calls == ["primary", "primary", "primary", "backup"]
        assert not health.dirty
        assert health.blocked_models() == set()
        assert path.read_bytes() == original

    def test_billing_code_outside_the_error_envelope_does_not_flag(self):
        """Only error.code / error.type count, not any serialized field."""
        shapes = (
            {"code": "insufficient_quota", "message": "Too Many Requests"},
            {"error": {"message": "Too Many Requests"}, "metadata": {"type": "insufficient_quota"}},
            {"error": {"message": 'upstream said "type": "insufficient_quota"', "code": "rate_limit_exceeded"}},
        )
        for payload in shapes:
            health = _health()
            calls: list[str] = []
            calls_for_payload = calls
            current_payload = payload

            def call(model: str, _calls=calls_for_payload, _payload=current_payload) -> str | None:
                _calls.append(model)
                if model == "primary":
                    raise _http_error(429, _payload)
                return "review"

            result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

            assert calls == ["primary", "primary", "primary", "fallback"], payload
            assert result.model == "fallback"
            assert not health.is_blocked("gemini:primary"), payload

    def test_action_health_ttl_description_covers_missing_models(self):
        """The TTL input also governs the flags set by a 404."""
        action = (Path(__file__).resolve().parents[1] / "action.yml").read_text(encoding="utf-8")
        description = action.split("  model_health_ttl_seconds:\n", 1)[1].split("    required:", 1)[0]
        assert any(term in description.lower() for term in ("404", "missing", "not found"))

    def test_short_diff_with_every_model_out_of_quota_reports_unavailable(self, monkeypatch):
        """A review that never ran must not look like a clean one."""
        monkeypatch.setenv("LLM_FAIL_FAST_ON_DAILY_QUOTA", "1")
        monkeypatch.setenv("LLM_INITIAL_BACKOFF_SECONDS", "0")
        monkeypatch.setenv("LLM_MAX_BACKOFF_SECONDS", "0")
        health = _health()
        calls: list[str] = []

        class QuotaClient(LLMClient):
            def generate_content(self, prompt: str, config: LLMConfig) -> LLMResponse:
                calls.append(config.model)
                raise gemini_quota_error()

            def get_context_limit(self, model: str) -> int:
                return 1_000_000

        config = {
            "provider": "gemini",
            "diff": "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
            "extra_prompt": "",
            "model": "primary",
            "fallback_models": "backup",
            "prompt_chunk_size": 10000,
            "comments_text": "",
        }

        chunks, summary = run_review(QuotaClient(), config, health=health)

        assert calls == ["primary", "backup"]
        assert chunks == []
        assert summary.startswith("Unable to generate review")
        assert "primary, backup" in summary
        assert health.blocked_models() == {"gemini:primary", "gemini:backup"}

    def test_unavailable_review_never_reads_as_clean(self):
        message = "Unable to generate review (LLM unavailable, rate limited or quota exceeded after trying: a)."
        comment = format_unavailable_review(message, "abcdef1234")

        assert message in comment
        assert "No issues found" not in comment

    def test_no_answer_must_fail_when_fail_on_unparseable(self):
        empty = ParseOutcome(total=0, readable=0, unreadable=0)

        assert _should_fail_on_parse(empty, True, no_answer=True)
        assert not _should_fail_on_parse(empty, False, no_answer=True)

    def test_openai_body_quota_is_recognized(self):
        assert classify(openai_quota_error()) is ErrorKind.RATE_LIMIT

    def test_structured_gemini_quota_skips_the_model_and_flags_it(self):
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise gemini_quota_error()
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "fallback"]
        assert result.model == "fallback"
        assert health.is_blocked("gemini:primary")

    def test_openai_body_quota_skips_the_model_and_flags_it(self):
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise openai_quota_error()
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "fallback"]
        assert result.model == "fallback"
        assert health.is_blocked("gemini:primary")

    def test_every_model_out_of_quota_avoids_retries_and_flags_both(self):
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            raise gemini_quota_error()

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "fallback"]
        assert not result.ok
        assert result.attempts == 2
        assert health.blocked_models() == {"gemini:primary", "gemini:fallback"}

    def test_missing_model_is_flagged_and_skipped(self):
        calls: list[str] = []
        health = _health()

        def call(model: str) -> str | None:
            calls.append(model)
            if model == "primary":
                raise genai_errors.ClientError(404, {"error": {"code": 404, "status": "NOT_FOUND"}})
            return "review"

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert calls == ["primary", "fallback"]
        assert result.model == "fallback"
        assert health.is_blocked("gemini:primary")

    def test_plain_rate_limit_is_still_retried_without_flagging(self):
        health = _health()

        def call(_model: str) -> str | None:
            raise requests.HTTPError("429 Client Error: Too Many Requests")

        result = call_with_fallback(["primary", "fallback"], call, health=health, policy=_policy(), sleep=no_sleep)

        assert result.attempts == 6
        assert health.blocked_models() == set()
