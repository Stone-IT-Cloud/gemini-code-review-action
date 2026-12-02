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
"""Tests for the reviewed-commit banner and the unparseable-output gate."""

import os
from unittest.mock import patch

from click.testing import CliRunner

from code_reviewer.llm.base import LLMClient, LLMResponse
from code_reviewer.llm.review import _build_prompt_parts, run_review
from code_reviewer.main import (
    _append_parse_notice,
    _resolve_commit_hash,
    _should_fail_on_parse,
    main,
)
from code_reviewer.review_formatter import (
    build_review_summary,
    format_review_comment,
    summarize_parse_outcome,
)

DIFF = """\
diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1,2 +1,3 @@
 def load(rows):
     total = 0
+    total += rows.count
"""

VALID_ITEM = '{"file": "pkg/a.py", "line": 3, "severity": "important", "comment": "Total is not reset"}'
PROSE = "I reviewed the diff and everything looks reasonable to me overall."


class TestReviewedShaInSummary:
    """S1: the output states the commit the run covers."""

    def test_summary_states_the_commit(self):
        summary = build_review_summary(
            all_items=[{"severity": "important", "comment": "x"}],
            diff_stats={"additions": 1, "deletions": 0, "files": 1},
            commit_hash="abc1234def",
        )

        assert "@ abc1234" in summary

    def test_clean_review_also_states_the_commit(self):
        summary = build_review_summary(all_items=[], commit_hash="abc1234def")

        assert "@ abc1234" in summary
        assert "No issues found" in summary

    def test_comment_body_carries_the_commit(self):
        body = format_review_comment(
            summarized_review="",
            chunked_reviews=[f"[{VALID_ITEM}]"],
            min_severity="trivial",
            diff=DIFF,
            commit_hash="abc1234def",
        )

        assert "@ abc1234" in body


class TestDroppedAndRepeatedNotice:
    """Verification and de-duplication results are visible to the reviewer."""

    def test_dropped_findings_are_reported(self):
        summary = build_review_summary(
            all_items=[],
            diff_stats={"additions": 1, "deletions": 0, "files": 1},
            commit_hash="abc1234",
            dropped={"unlocatable_anchor": 2, "already_satisfied": 1},
        )

        assert "3 finding(s) dropped by verification" in summary
        assert "anchor not found in the changed lines" in summary
        assert "claim already satisfied by the code" in summary

    def test_repeated_findings_are_reported(self):
        summary = build_review_summary(
            all_items=[{"severity": "important", "comment": "x"}],
            commit_hash="abc1234",
            repeated=2,
        )

        assert "2 finding(s) already posted on this pull request" in summary

    def test_no_dropped_notice_without_drops(self):
        summary = build_review_summary(all_items=[], commit_hash="abc1234")

        assert "dropped by verification" not in summary


class TestParseOutcome:
    """S7: a run that produced no verdict is distinguishable from a clean one."""

    def test_all_chunks_readable(self):
        outcome = summarize_parse_outcome([f"[{VALID_ITEM}]"])

        assert (outcome.total, outcome.readable, outcome.unreadable) == (1, 1, 0)
        assert not outcome.failed

    def test_all_chunks_unreadable_fails(self):
        outcome = summarize_parse_outcome([PROSE])

        assert outcome.unreadable == 1
        assert outcome.failed

    def test_partially_unreadable_does_not_fail(self):
        outcome = summarize_parse_outcome([f"[{VALID_ITEM}]", PROSE])

        assert (outcome.readable, outcome.unreadable) == (1, 1)
        assert not outcome.failed

    def test_no_chunks_is_not_a_failure(self):
        assert not summarize_parse_outcome([]).failed

    def test_notice_counts_the_unreadable_chunks(self):
        outcome = summarize_parse_outcome([PROSE, PROSE, f"[{VALID_ITEM}]"])

        assert "2 of 3" in outcome.notice()


class TestShouldFailOnParse:
    """The gate honours its configured switch."""

    def test_fails_when_enabled_and_unparseable(self):
        outcome = summarize_parse_outcome([PROSE])

        assert _should_fail_on_parse(outcome, fail_on_unparseable=True) is True

    def test_does_not_fail_when_disabled(self):
        outcome = summarize_parse_outcome([PROSE])

        assert _should_fail_on_parse(outcome, fail_on_unparseable=False) is False

    def test_does_not_fail_when_a_verdict_was_read(self):
        outcome = summarize_parse_outcome([f"[{VALID_ITEM}]"])

        assert _should_fail_on_parse(outcome, fail_on_unparseable=True) is False


def _invoke(args: list[str]):
    """Run the CLI in local mode with the model call stubbed out."""
    env = {"GEMINI_API_KEY": "test-key", "LOCAL": "1"}
    with (
        patch.dict(os.environ, env, clear=False),
        patch("code_reviewer.main.check_required_env_vars"),
        patch("code_reviewer.main.get_llm_client"),
        patch("code_reviewer.main._resolve_diff_source", return_value=DIFF),
        patch("code_reviewer.main.run_review", return_value=([PROSE], PROSE)),
    ):
        return CliRunner().invoke(main, args)


class TestUnparseableExitCode:
    """S7: an unreadable model answer must not conclude success."""

    def test_unparseable_response_exits_non_zero(self):
        result = _invoke(["--diff-file", "diff.txt"])

        assert result.exit_code == 1
        assert "could not be parsed" in result.output.lower()

    def test_fail_on_unparseable_can_be_disabled(self):
        result = _invoke(["--diff-file", "diff.txt", "--no-fail-on-unparseable"])

        assert result.exit_code == 0


class TestCommitHashResolution:
    """The SHA comes from the CI environment, or from git in local mode."""

    def test_reads_the_ci_commit_hash(self):
        with patch.dict(os.environ, {"GIT_COMMIT_HASH": "deadbeefcafe"}, clear=False):
            assert _resolve_commit_hash() == "deadbeefcafe"


class TestPartialParseNotice:
    """A partially unreadable run says so in the posted review."""

    def test_notice_is_appended_to_the_comment(self):
        outcome = summarize_parse_outcome([f"[{VALID_ITEM}]", PROSE])

        comment = _append_parse_notice("existing body", outcome)

        assert comment.startswith("existing body")
        assert "1 of 2" in comment

    def test_clean_run_leaves_the_comment_untouched(self):
        outcome = summarize_parse_outcome([f"[{VALID_ITEM}]"])

        assert _append_parse_notice("existing body", outcome) == "existing body"


class _RecordingClient(LLMClient):
    """LLM client that records the prompt it was asked to review."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate_content(self, prompt: str, config) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=f"[{VALID_ITEM}]")

    def get_context_limit(self, model: str) -> int:
        return 1_000_000


class TestCommitInPrompt:
    """S1: the model is told which commit it is reviewing."""

    def test_chunk_prompt_states_the_commit(self):
        prompt = _build_prompt_parts("diff text", 1, 2, "", commit_hash="abc1234def")

        assert "@ abc1234" in prompt

    def test_chunk_prompt_without_commit_is_unchanged(self):
        prompt = _build_prompt_parts("diff text", 1, 2, "")

        assert prompt.startswith("[Pull request diff chunk 1/2]")

    def test_single_request_prompt_states_the_commit(self):
        client = _RecordingClient()

        run_review(
            client,
            {
                "model": "m",
                "diff": DIFF,
                "extra_prompt": "",
                "prompt_chunk_size": 500000,
                "commit_hash": "abc1234def",
            },
        )

        assert "[Reviewed commit: abc1234]" in client.prompts[0]
