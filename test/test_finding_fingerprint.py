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
"""Tests for finding fingerprints and cross-push de-duplication."""

from unittest.mock import MagicMock, patch

from code_reviewer.finding_fingerprint import (
    append_fingerprint,
    extract_fingerprints,
    finding_fingerprint,
    select_new_findings,
)
from code_reviewer.github_client import get_posted_finding_fingerprints

ITEM = {"file": "pkg/a.py", "line": 3, "severity": "important", "comment": "The total is not reset."}


class TestFindingFingerprint:
    """The fingerprint identifies one claim, independent of formatting noise."""

    def test_same_claim_has_the_same_fingerprint(self):
        first = finding_fingerprint("pkg/a.py", "The  total is not reset.")
        second = finding_fingerprint("./pkg/a.py", "the total is not reset")

        assert first == second

    def test_markdown_noise_is_ignored(self):
        plain = finding_fingerprint("pkg/a.py", "The total is not reset")
        noisy = finding_fingerprint("pkg/a.py", "**The** `total` is not reset")

        assert plain == noisy

    def test_different_file_changes_the_fingerprint(self):
        assert finding_fingerprint("pkg/a.py", "x") != finding_fingerprint("pkg/b.py", "x")

    def test_fingerprint_is_a_hex_digest(self):
        fingerprint = finding_fingerprint("pkg/a.py", "The total is not reset")

        assert len(fingerprint) == 40
        assert set(fingerprint) <= set("0123456789abcdef")


class TestFingerprintMarker:
    """Posted comments carry a hidden marker that a later push can read back."""

    def test_append_embeds_a_marker(self):
        body = append_fingerprint("**[IMPORTANT]** The total is not reset.", "a" * 40)

        assert body.startswith("**[IMPORTANT]** The total is not reset.")
        assert "<!-- gemini-review-fp:" + "a" * 40 + " -->" in body

    def test_markers_are_extracted_from_bodies(self):
        body = append_fingerprint("text", "b" * 40)

        assert extract_fingerprints(body) == {"b" * 40}

    def test_extraction_ignores_text_without_a_marker(self):
        assert extract_fingerprints("just a normal comment") == set()
        assert extract_fingerprints("<!-- gemini-review-fp:nothex -->") == set()


class TestSelectNewFindings:
    """S6: a finding already posted on this PR is not posted again."""

    def test_already_posted_finding_is_skipped(self):
        seen = {finding_fingerprint(ITEM["file"], ITEM["comment"])}

        fresh, repeated = select_new_findings([ITEM], seen)

        assert fresh == []
        assert repeated == [ITEM]

    def test_repeated_finding_inside_one_run_is_skipped(self):
        duplicate = {**ITEM, "line": 9, "severity": "critical"}

        fresh, repeated = select_new_findings([ITEM, duplicate], set())

        assert fresh == [ITEM]
        assert repeated == [duplicate]

    def test_new_finding_is_kept(self):
        fresh, repeated = select_new_findings([ITEM], {"c" * 40})

        assert fresh == [ITEM]
        assert repeated == []


class TestPostedFingerprints:
    """The reading side: markers already on the pull request."""

    def _github(self, comments):
        repo = MagicMock()
        repo.get_pull.return_value.get_review_comments.return_value = comments
        client = MagicMock()
        client.get_repo.return_value = repo
        return client

    def test_reads_markers_from_existing_review_comments(self):
        posted = MagicMock(
            path="pkg/a.py", body=append_fingerprint("**[IMPORTANT]** The total is not reset.", "d" * 40)
        )
        with patch("code_reviewer.github_client.Github", return_value=self._github([posted])):
            found = get_posted_finding_fingerprints("token", "owner/repo", 7)

        assert "d" * 40 in found

    def test_legacy_comment_without_marker_is_matched_by_content(self):
        posted = MagicMock(path="pkg/a.py", body="**[IMPORTANT]** The total is not reset.\n\n```suggestion\nx = 1\n```")
        with patch("code_reviewer.github_client.Github", return_value=self._github([posted])):
            found = get_posted_finding_fingerprints("token", "owner/repo", 7)

        assert finding_fingerprint("pkg/a.py", "The total is not reset.") in found

    def test_api_failure_degrades_to_no_dedupe(self):
        with patch("code_reviewer.github_client.Github", side_effect=RuntimeError("boom")):
            found = get_posted_finding_fingerprints("token", "owner/repo", 7)

        assert found == set()


class TestCodeSpanWhitespaceIsSignificant:
    """Underscores inside a code span are part of the claim."""

    def test_underscore_in_a_code_span_changes_the_fingerprint(self):
        assert finding_fingerprint("pkg/a.py", "Reset `retry_count` now") != finding_fingerprint(
            "pkg/a.py", "Reset `retrycount` now"
        )


class TestCodeSpansAreLiteral:
    """Markdown inside a code span is part of the claim, outside it is noise."""

    def test_bold_marker_inside_a_code_span_is_significant(self):
        assert finding_fingerprint("pkg/a.py", "Dereference `*ptr` here") != finding_fingerprint(
            "pkg/a.py", "Dereference `ptr` here"
        )

    def test_prose_emphasis_does_not_change_the_fingerprint(self):
        assert finding_fingerprint("pkg/a.py", "Reset the _counter_ now") == finding_fingerprint(
            "pkg/a.py", "Reset the counter now"
        )
