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
"""Tests for finding verification: anchors, evidence, claims, suggestions."""

from pathlib import Path

from code_reviewer.diff_index import build_diff_index
from code_reviewer.finding_verifier import verify_findings

DIFF = """\
diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1,3 +1,4 @@
 def load(rows):
     total = 0
+    total += rows.count
     return total
"""


def _item(**overrides) -> dict:
    """Build a parsed review item with sane defaults."""
    base = {"file": "pkg/a.py", "line": 3, "severity": "important", "comment": "Something is off"}
    base.update(overrides)
    return base


def _verify(items: list[dict], diff: str = DIFF, root: Path | None = None):
    """Run verification against a diff index and an optional source tree."""
    return verify_findings(items, build_diff_index(diff), repo_root=str(root) if root else None)


class TestAnchorValidation:
    """S2: a finding must anchor on a RIGHT-side line of the reviewed diff."""

    def test_finding_on_a_changed_line_is_kept(self):
        result = _verify([_item(line=3)])

        assert [item["line"] for item in result.kept] == [3]
        assert result.dropped == []

    def test_finding_on_a_context_line_is_kept(self):
        result = _verify([_item(line=1)])

        assert len(result.kept) == 1

    def test_file_absent_from_the_diff_is_dropped(self):
        result = _verify([_item(file="pkg/other.py")])

        assert result.kept == []
        assert result.reasons() == ["file_not_in_diff"]

    def test_line_outside_the_diff_is_relocated_to_the_evidence(self):
        result = _verify([_item(line=999, evidence="    total += rows.count")])

        assert [item["line"] for item in result.kept] == [3]

    def test_line_outside_the_diff_without_evidence_is_dropped(self):
        result = _verify([_item(line=999)])

        assert result.kept == []
        assert result.reasons() == ["unlocatable_anchor"]

    def test_line_zero_with_evidence_is_relocated(self):
        result = _verify([_item(line=0, evidence="total += rows.count")])

        assert [item["line"] for item in result.kept] == [3]


class TestEvidenceVerification:
    """S3: the quoted source line must exist in the reviewed code."""

    def test_finding_without_evidence_is_kept(self):
        result = _verify([_item(line=3)])

        assert len(result.kept) == 1

    def test_evidence_matching_the_diff_is_kept(self):
        result = _verify([_item(line=3, evidence="total += rows.count")])

        assert len(result.kept) == 1

    def test_evidence_matching_the_file_is_kept(self, tmp_path):
        source = tmp_path / "pkg" / "a.py"
        source.parent.mkdir(parents=True)
        source.write_text("def load(rows):\n    total = 0\n    total += rows.count\n    return total\n")

        result = _verify([_item(line=3, evidence="total += rows.count")], root=tmp_path)

        assert len(result.kept) == 1

    def test_evidence_absent_from_the_code_is_dropped(self):
        result = _verify([_item(line=3, evidence="const value: any = rows.map(x => x.id)")])

        assert result.kept == []
        assert result.reasons() == ["evidence_mismatch"]

    def test_multiline_evidence_is_matched_as_a_block(self):
        evidence = "    total = 0\n    total += rows.count"

        result = _verify([_item(line=3, evidence=evidence)])

        assert len(result.kept) == 1


ANNOTATED_SOURCE = """\
def generateHtml(familyIdsByUserId: ReadonlyMap<number, number | null>) -> str:
    total = 0
    return str(total)
"""

UNANNOTATED_SOURCE = """\
def generateHtml(familyIdsByUserId):
    total = 0
    return str(total)
"""


def _source_root(tmp_path: Path, content: str) -> Path:
    source = tmp_path / "pkg" / "a.py"
    source.parent.mkdir(parents=True)
    source.write_text(content)
    return tmp_path


class TestSatisfiedClaims:
    """S4a: a claim asking for what the code already has is dropped."""

    COMMENT = "Use an explicit `ReadonlyMap<number, number | null>` in the generateHtml signature."

    def test_required_type_already_present_is_dropped(self, tmp_path):
        root = _source_root(tmp_path, ANNOTATED_SOURCE)

        result = _verify([_item(line=2, comment=self.COMMENT)], root=root)

        assert result.kept == []
        assert result.reasons() == ["already_satisfied"]

    def test_required_type_really_missing_is_kept(self, tmp_path):
        root = _source_root(tmp_path, UNANNOTATED_SOURCE)

        result = _verify([_item(line=2, comment=self.COMMENT)], root=root)

        assert len(result.kept) == 1


ANY_SOURCE = """\
def map_rows(rows: readonly Row[]) -> Map<number, int>:
    result: Map<number, int] = build(rows)
    return result
"""

LOOSE_SOURCE = """\
def map_rows(rows):
    result = rows.map((row: any) => row.id)
    return result
"""


class TestContradictedClaims:
    """S4b: an asserted absence the code contradicts is dropped."""

    COMMENT = "The mapping loop uses implicit `any` types for the row ids."

    def test_implicit_any_claim_without_any_is_dropped(self, tmp_path):
        root = _source_root(tmp_path, ANY_SOURCE)

        result = _verify([_item(line=2, comment=self.COMMENT)], root=root)

        assert result.kept == []
        assert result.reasons() == ["contradicted_claim"]

    def test_implicit_any_claim_with_any_is_kept(self, tmp_path):
        root = _source_root(tmp_path, LOOSE_SOURCE)

        result = _verify([_item(line=2, comment=self.COMMENT)], root=root)

        assert len(result.kept) == 1

    def test_missing_return_type_claim_against_annotated_function_is_dropped(self, tmp_path):
        root = _source_root(tmp_path, ANNOTATED_SOURCE)
        comment = "The query lacks an explicit return type."

        result = _verify([_item(line=2, comment=comment)], root=root)

        assert result.kept == []
        assert result.reasons() == ["contradicted_claim"]

    def test_missing_return_type_claim_against_unannotated_function_is_kept(self, tmp_path):
        root = _source_root(tmp_path, UNANNOTATED_SOURCE)
        comment = "The query lacks an explicit return type."

        result = _verify([_item(line=2, comment=comment)], root=root)

        assert len(result.kept) == 1


class TestConventionClaims:
    """S5: a convention claim must cite a path or a measured count."""

    def test_uncited_convention_claim_is_dropped(self):
        comment = "Exporting functions as arrow expressions violates project standards for utility modules."

        result = _verify([_item(line=3, comment=comment)])

        assert result.kept == []
        assert result.reasons() == ["uncited_convention"]

    def test_convention_claim_citing_a_path_is_kept(self):
        comment = (
            "Exporting functions as arrow expressions violates the project standard measured in "
            "`src/utils/index.ts`."
        )

        result = _verify([_item(line=3, comment=comment)])

        assert len(result.kept) == 1

    def test_convention_claim_citing_a_count_is_kept(self):
        comment = "Arrow exports are the project convention: 83 of 101 modules use them, so this violates it."

        result = _verify([_item(line=3, comment=comment)])

        assert len(result.kept) == 1


class TestSuggestionChecks:
    """S3/S6: a patch that changes nothing is not a fix."""

    def test_no_op_suggestion_is_dropped(self):
        result = _verify([_item(line=3, suggestion="total += rows.count")])

        assert result.kept == []
        assert result.reasons() == ["no_op_suggestion"]

    def test_real_suggestion_is_kept(self):
        result = _verify([_item(line=3, suggestion="total += len(rows)")])

        assert len(result.kept) == 1


class TestUnverifiableInput:
    """A diff that carries no file must not silently drop every finding."""

    def test_empty_index_keeps_everything(self):
        result = _verify([_item(file="whatever.py", line=7)], diff="")

        assert len(result.kept) == 1
        assert result.dropped == []


class TestDropReporting:
    """Dropped findings are counted by reason for the reviewer-facing summary."""

    def test_reasons_are_grouped(self):
        items = [
            _item(file="pkg/other.py"),
            _item(file="pkg/other.py"),
            _item(line=999),
            _item(line=3),
        ]

        result = _verify(items)

        assert result.drop_counts() == {"file_not_in_diff": 2, "unlocatable_anchor": 1}
        assert len(result.kept) == 1


class TestEvidenceDecidesTheAnchor:
    """S2: the quoted evidence outranks a reported line that happens to be in the diff."""

    def test_right_side_anchor_must_match_quoted_line(self):
        result = _verify([_item(line=2, evidence="total += rows.count")])

        assert [item["line"] for item in result.kept] == [3]


REPLACEMENT_COMMENT = "Use `ReadonlyMap<string, number>` instead of `Map<string, number>` as in `src/types.ts`."

REPLACEMENT_SOURCE = """\
function render(rows: Map<string, number>) {
    return rows;
}
"""


class TestReplacementClaims:
    """S4a: only a claim whose every quoted type already exists is satisfied."""

    def test_replacement_claim_can_quote_the_existing_type_and_a_path(self, tmp_path):
        root = _source_root(tmp_path, REPLACEMENT_SOURCE)

        result = _verify([_item(line=2, comment=REPLACEMENT_COMMENT)], root=root)

        assert len(result.kept) == 1


class TestCitationDetection:
    """S5: a citation is a path, a filename, or a measured count, not any number."""

    def test_http_status_is_not_a_convention_citation(self):
        comment = "This violates project standards; it returns HTTP 500."

        result = _verify([_item(line=3, comment=comment)])

        assert result.reasons() == ["uncited_convention"]

    def test_root_markdown_file_is_a_convention_citation(self):
        comment = "This violates the project convention in `README.md`."

        result = _verify([_item(line=3, comment=comment)])

        assert len(result.kept) == 1


UNTYPED_SOURCE = """\
def format(value) {
    return value;
}
"""


class TestAbsenceClaimsOnUntypedCode:
    """S4b: the implicit-`any` probe needs a typed region to contradict."""

    def test_implicit_any_claim_on_untyped_code_is_kept(self, tmp_path):
        root = _source_root(tmp_path, UNTYPED_SOURCE)
        comment = "The mapping loop uses implicit `any` types for the row ids."

        result = _verify([_item(line=2, comment=comment)], root=root)

        assert len(result.kept) == 1


class TestFileWithoutHunks:
    """A file the diff gives no line information about must not lose findings."""

    def test_file_without_hunks_keeps_its_findings(self):
        diff = "diff --git a/pkg/plain.py b/pkg/plain.py\n"

        result = _verify([_item(file="pkg/plain.py", line=1)], diff=diff)

        assert len(result.kept) == 1
        assert result.dropped == []

    def test_file_without_hunks_still_checks_membership(self):
        diff = "diff --git a/pkg/plain.py b/pkg/plain.py\n"

        result = _verify([_item(file="pkg/other.py", line=1)], diff=diff)

        assert result.reasons() == ["file_not_in_diff"]


NEGATED_SOURCE = "import hashlib\n\ndef hash_password(value):\n    return hashlib.MD5(value)\n"

DUPLICATE_LINES_DIFF = (
    "diff --git a/pkg/dup.py b/pkg/dup.py\n--- a/pkg/dup.py\n+++ b/pkg/dup.py\n@@ -1,4 +1,6 @@\n"
    " def first():\n     return False\n+    return False\n def second():\n+    return False\n     return False\n"
)

KEY_WHITESPACE_DIFF = (
    "diff --git a/pkg/h.py b/pkg/h.py\n--- a/pkg/h.py\n+++ b/pkg/h.py\n"
    '@@ -1,1 +1,1 @@\n+    key = headers["First  Name"]\n'
)


class TestNativeReviewCorrections:
    """The CRITICAL findings raised by the native review of this branch."""

    def test_negated_advice_is_not_already_satisfied(self, tmp_path):
        root = _source_root(tmp_path, NEGATED_SOURCE)
        comment = "Do not use `MD5` for password hashing; hash with bcrypt or argon2."

        assert len(_verify([_item(line=2, comment=comment)], root=root).kept) == 1

    def test_duplicate_evidence_keeps_the_reported_line(self):
        result = _verify([_item(file="pkg/dup.py", line=6, evidence="return False")], diff=DUPLICATE_LINES_DIFF)

        assert [item["line"] for item in result.kept] == [6]

    def test_implicit_any_with_an_unannotated_parameter_is_kept(self, tmp_path):
        root = _source_root(tmp_path, "function parse(v, limit: number) {\n    return v + limit;\n}\n")
        comment = "The mapping loop uses implicit `any` types for the row ids."

        assert len(_verify([_item(line=2, comment=comment)], root=root).kept) == 1

    def test_collapsed_string_whitespace_is_not_a_no_op(self):
        suggestion = '    key = headers["First Name"]'

        result = _verify([_item(file="pkg/h.py", line=1, suggestion=suggestion)], diff=KEY_WHITESPACE_DIFF)

        assert len(result.kept) == 1


CONTEXT_BEFORE_ADDED_DIFF = (
    "diff --git a/pkg/o.py b/pkg/o.py\n--- a/pkg/o.py\n+++ b/pkg/o.py\n@@ -1,3 +1,4 @@\n"
    " def a():\n     return False\n+    return False\n     tail = 1\n"
)


class TestFollowUpsFromTargetedValidation:
    """The criteria the targeted validator left open after the correction."""

    def test_should_not_use_is_covered_by_the_negation_guard(self, tmp_path):
        root = _source_root(tmp_path, NEGATED_SOURCE)
        comment = "You should not use `MD5` for password hashing; hash with argon2."

        assert len(_verify([_item(line=2, comment=comment)], root=root).kept) == 1

    def test_avoid_after_the_verb_does_not_bypass_the_check(self, tmp_path):
        root = _source_root(tmp_path, ANNOTATED_SOURCE)
        comment = "Use `ReadonlyMap<number, number | null>` in generateHtml to avoid boilerplate."

        assert _verify([_item(line=2, comment=comment)], root=root).reasons() == ["already_satisfied"]

    def test_untyped_rest_parameter_is_not_annotated(self, tmp_path):
        root = _source_root(tmp_path, "function collect(...args) {\n    return args.length;\n}\n")
        comment = "The loop uses implicit `any` types for the row ids."

        assert len(_verify([_item(line=2, comment=comment)], root=root).kept) == 1

    def test_optional_parameter_without_a_type_is_not_annotated(self, tmp_path):
        root = _source_root(tmp_path, "function parse(value?, limit: number) {\n    return limit;\n}\n")
        comment = "The mapping loop uses implicit `any` types for the row ids."

        assert len(_verify([_item(line=2, comment=comment)], root=root).kept) == 1

    def test_added_line_outranks_identical_context_without_a_reported_anchor(self):
        result = _verify([_item(file="pkg/o.py", line=0, evidence="return False")], diff=CONTEXT_BEFORE_ADDED_DIFF)

        assert [item["line"] for item in result.kept] == [3]
