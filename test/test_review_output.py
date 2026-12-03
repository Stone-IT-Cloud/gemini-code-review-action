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
import subprocess
from unittest.mock import patch

from click.testing import CliRunner

from code_reviewer.llm.base import LLMClient, LLMResponse
from code_reviewer.llm.review import _build_prompt_parts, run_review
from code_reviewer.main import (
    _append_parse_notice,
    _CiContext,
    _resolve_commit_hash,
    _select_items,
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

    def test_empty_object_is_not_a_review_verdict(self):
        outcome = summarize_parse_outcome(["{}"])

        assert outcome.failed

    def test_verdict_array_with_one_item_is_readable(self):
        outcome = summarize_parse_outcome([f"[{VALID_ITEM}]"])

        assert (outcome.readable, outcome.failed) == (1, False)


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


class TestProseOnlyReview:
    """S7: a prose answer is not a review, and must not be echoed as one."""

    def test_prose_only_review_reports_unavailable_with_sha(self):
        body = format_review_comment(PROSE, [PROSE], diff=DIFF, commit_hash="abc1234def")

        assert "@ abc1234" in body
        assert "Review unavailable — the model response could not be parsed" in body
        assert "No issues found" not in body
        assert PROSE not in body


class TestSelectedItems:
    """S8: the posted body is built from the selected findings, nothing else."""

    FIRST = '{"file": "pkg/a.py", "line": 1, "severity": "important", "comment": "First finding"}'
    SECOND = '{"file": "pkg/a.py", "line": 2, "severity": "important", "comment": "Second finding"}'

    def test_formatter_uses_the_selected_items_instead_of_reparsing(self):
        selected = {"file": "pkg/a.py", "line": 2, "severity": "important", "comment": "Second finding"}

        body = format_review_comment(
            summarized_review="",
            chunked_reviews=[f"[{self.FIRST}]", f"[{self.SECOND}]"],
            min_severity="trivial",
            items=[selected],
        )

        assert "Second finding" in body
        assert "First finding" not in body

    def test_no_selected_items_keeps_only_the_summary_header(self):
        body = format_review_comment(
            summarized_review="",
            chunked_reviews=[f"[{self.FIRST}]"],
            min_severity="trivial",
            diff=DIFF,
            commit_hash="abc1234def",
            items=[],
        )

        assert "📋 Review:" in body
        assert "First finding" not in body
        assert "No issues found" in body

    def test_no_selected_items_and_no_verdict_is_unavailable(self):
        body = format_review_comment(PROSE, [PROSE], min_severity="trivial", items=[])

        assert "Review unavailable — the model response could not be parsed" in body


class TestConfidenceGateOrder:
    """S8: an ineligible copy must not suppress an eligible copy of the claim."""

    def test_low_confidence_copy_does_not_hide_an_eligible_copy(self):
        low = VALID_ITEM.replace('"comment"', '"confidence": "low", "comment"')
        high = VALID_ITEM.replace('"comment"', '"confidence": "high", "comment"')

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LOCAL", None)
            items, _, _ = _select_items([f"[{low}, {high}]"], DIFF, _CiContext(), "trivial", 0.5)

        assert [item["confidence"] for item in items] == [0.9]


class TestRepoRootResolution:
    """Source lookups must work when the process runs from a subdirectory."""

    def test_repo_root_prefers_the_git_toplevel(self):
        from code_reviewer.main import _resolve_repo_root

        completed = subprocess.CompletedProcess(args=["git"], returncode=0, stdout="/repo/root\n", stderr="")

        with patch("code_reviewer.main.subprocess.run", return_value=completed):
            assert _resolve_repo_root() == "/repo/root"


class TestSelectedItemsMultiChunk:
    """The details wrapper survives when the caller selects the findings."""

    SECOND = '{"file": "pkg/a.py", "line": 3, "severity": "critical", "comment": "Second finding"}'

    def test_multi_chunk_selected_body_keeps_the_details_wrapper(self):
        item = {"file": "pkg/a.py", "line": 3, "severity": "critical", "comment": "Second finding"}

        body = format_review_comment(
            summarized_review="summary text",
            chunked_reviews=[f"[{VALID_ITEM}]", f"[{self.SECOND}]"],
            diff=DIFF,
            commit_hash="abc1234",
            items=[item],
        )

        assert "<details>" in body
        assert "Second finding" in body
        assert "Total is not reset" not in body

    def test_empty_selection_in_multi_chunk_run_echoes_no_prose(self):
        body = format_review_comment(
            summarized_review=PROSE,
            chunked_reviews=[f"[{VALID_ITEM}]", f"[{self.SECOND}]"],
            diff=DIFF,
            commit_hash="abc1234",
            items=[],
        )

        assert PROSE not in body
        assert "<details>" not in body


class TestJsonShapedNonVerdicts:
    """JSON syntax alone is not a readable verdict."""

    def test_error_object_is_not_a_verdict(self):
        assert summarize_parse_outcome(['{"error": "quota exceeded, try later"}']).failed

    def test_array_of_invalid_items_is_not_a_verdict(self):
        assert summarize_parse_outcome(["[{}]"]).failed

    def test_empty_array_is_an_explicit_clean_verdict(self):
        assert not summarize_parse_outcome(["[]"]).failed


class TestObjectArrayWithoutItems:
    """An array of objects that carry no finding is not a verdict."""

    def test_object_array_without_findings_is_not_a_verdict(self):
        assert summarize_parse_outcome(['[{"error": "quota exceeded"}]']).failed


CLEAN_SENTINEL = (
    '[{ "file": "", "line": 1, "severity": "TRIVIAL", "evidence": "", "confidence": "high",'
    ' "comment": "No defects were found in the provided pull request changes." }]'
)


class TestCleanSentinelIsAVerdict:
    """The prompt mandates this sentinel for a clean review; it is a verdict."""

    def test_clean_sentinel_counts_as_readable(self):
        assert not summarize_parse_outcome([CLEAN_SENTINEL]).failed
