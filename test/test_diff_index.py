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
"""Tests for the unified diff index used to validate finding anchors."""

from code_reviewer.diff_index import build_diff_index, normalize_path

SIMPLE_DIFF = """\
diff --git a/pkg/module.py b/pkg/module.py
index 1111111..2222222 100644
--- a/pkg/module.py
+++ b/pkg/module.py
@@ -10,4 +10,5 @@ def existing():
     keep = 1
-    removed = 2
     changed = 3
+    added = 4
+    added_too = 5
     tail = 6
"""


class TestBuildDiffIndex:
    """Index a unified diff into per-file RIGHT-side line maps."""

    def test_added_lines_are_indexed_by_new_line_number(self):
        """Added lines land on their new-side number, without the '+' prefix."""
        index = build_diff_index(SIMPLE_DIFF)

        file_diff = index.get("pkg/module.py")

        assert file_diff is not None
        assert file_diff.added == {12: "    added = 4", 13: "    added_too = 5"}

    def test_context_lines_are_indexed_on_the_right_side(self):
        """Context lines are valid RIGHT-side anchors and are indexed too."""
        index = build_diff_index(SIMPLE_DIFF)

        file_diff = index.get("pkg/module.py")

        assert file_diff is not None
        assert file_diff.context[10] == "    keep = 1"
        assert file_diff.context[11] == "    changed = 3"

    def test_deleted_lines_do_not_advance_the_new_line_number(self):
        """A removed line must not shift later new-side numbers."""
        index = build_diff_index(SIMPLE_DIFF)

        file_diff = index.get("pkg/module.py")

        assert file_diff is not None
        assert file_diff.context[14] == "    tail = 6"
        assert 12 in file_diff.added
        assert "removed = 2" not in file_diff.context.values()

    def test_right_lines_cover_added_and_context(self):
        """The anchor set is every new-side line present in a hunk."""
        index = build_diff_index(SIMPLE_DIFF)

        file_diff = index.get("pkg/module.py")

        assert file_diff is not None
        assert file_diff.right_lines() == frozenset({10, 11, 12, 13, 14})

    def test_deleted_file_is_not_indexed(self):
        """A file deleted by the diff has no RIGHT side to anchor on."""
        diff = """\
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-removed = 1
-removed_too = 2
"""

        index = build_diff_index(diff)

        assert index.get("gone.py") is None
        assert not index

    def test_new_file_is_indexed_from_dev_null(self):
        """A created file is indexed from its new-side path."""
        diff = """\
diff --git a/fresh.py b/fresh.py
new file mode 100644
--- /dev/null
+++ b/fresh.py
@@ -0,0 +1,2 @@
+first = 1
+second = 2
"""

        index = build_diff_index(diff)

        file_diff = index.get("fresh.py")

        assert file_diff is not None
        assert file_diff.added == {1: "first = 1", 2: "second = 2"}

    def test_rename_uses_the_new_path(self):
        """A rename is anchored on the new path."""
        diff = """\
diff --git a/old_name.py b/new_name.py
similarity index 90%
rename from old_name.py
rename to new_name.py
--- a/old_name.py
+++ b/new_name.py
@@ -1,2 +1,3 @@
 keep = 1
+added = 2
 tail = 3
"""

        index = build_diff_index(diff)

        assert index.get("old_name.py") is None
        assert index.get("new_name.py") is not None

    def test_multiple_files_are_indexed_separately(self):
        """Each file keeps its own line map."""
        diff = """\
diff --git a/one.py b/one.py
--- a/one.py
+++ b/one.py
@@ -1,1 +1,2 @@
 keep = 1
+one = 2
diff --git a/two.py b/two.py
--- a/two.py
+++ b/two.py
@@ -5,1 +5,2 @@
 keep = 5
+two = 6
"""

        index = build_diff_index(diff)

        one = index.get("one.py")
        two = index.get("two.py")

        assert one is not None and two is not None
        assert one.added == {2: "one = 2"}
        assert two.added == {6: "two = 6"}

    def test_hunks_use_their_own_new_start(self):
        """Every hunk restarts numbering from its own new-side start."""
        diff = """\
diff --git a/two_hunks.py b/two_hunks.py
--- a/two_hunks.py
+++ b/two_hunks.py
@@ -1,2 +1,3 @@
 first = 1
+first_added = 2
 second = 3
@@ -40,2 +41,3 @@ def later():
 context = 41
+later_added = 42
 tail = 43
"""

        index = build_diff_index(diff)

        file_diff = index.get("two_hunks.py")

        assert file_diff is not None
        assert file_diff.added == {2: "first_added = 2", 42: "later_added = 42"}

    def test_no_newline_marker_is_ignored(self):
        """'\\ No newline at end of file' is metadata, not a line."""
        diff = """\
diff --git a/eof.py b/eof.py
--- a/eof.py
+++ b/eof.py
@@ -1,1 +1,2 @@
 keep = 1
+added = 2
\\ No newline at end of file
"""

        index = build_diff_index(diff)

        file_diff = index.get("eof.py")

        assert file_diff is not None
        assert file_diff.added == {2: "added = 2"}

    def test_binary_diff_registers_the_path_without_lines(self):
        """A binary file is in the diff but has no anchorable line."""
        diff = """\
diff --git a/logo.png b/logo.png
index 1111111..2222222 100644
Binary files a/logo.png and b/logo.png differ
"""

        index = build_diff_index(diff)

        file_diff = index.get("logo.png")

        assert file_diff is not None
        assert file_diff.right_lines() == frozenset()

    def test_empty_diff_yields_an_empty_index(self):
        """An empty or non-diff payload anchors nothing."""
        assert not build_diff_index("")
        assert not build_diff_index("not a diff at all\n")

    def test_double_plus_plus_plus_headers_are_not_content(self):
        """'+++' file headers must not be indexed as added lines."""
        index = build_diff_index(SIMPLE_DIFF)

        file_diff = index.get("pkg/module.py")

        assert file_diff is not None
        assert all("+++" not in text for text in file_diff.added.values())


class TestFileDiffLookup:
    """Lookups the verifier needs on a single indexed file."""

    def test_right_line_returns_added_text(self):
        """A RIGHT-side line returns its source text."""
        file_diff = build_diff_index(SIMPLE_DIFF).get("pkg/module.py")

        assert file_diff is not None
        assert file_diff.right_line(12) == "    added = 4"
        assert file_diff.right_line(999) is None

    def test_find_line_matches_stripped_text(self):
        """Evidence lookup tolerates surrounding whitespace drift."""
        file_diff = build_diff_index(SIMPLE_DIFF).get("pkg/module.py")

        assert file_diff is not None
        assert file_diff.find_line("added = 4") == 12
        assert file_diff.find_line("nothing like this") is None


class TestNormalizePath:
    """Repository-relative path normalization."""

    def test_strips_git_prefixes_and_current_dir(self):
        """Diff prefixes and './' never leak into the index key."""
        assert normalize_path("a/pkg/module.py") == "pkg/module.py"
        assert normalize_path("b/pkg/module.py") == "pkg/module.py"
        assert normalize_path("./pkg/module.py") == "pkg/module.py"
        assert normalize_path("pkg/module.py") == "pkg/module.py"


class TestRealDirectoryNamedLikeAGitPrefix:
    """A path under a real top-level `a/` or `b/` directory is not a prefix."""

    DIFF = (
        "diff --git a/a/mod.py b/a/mod.py\n--- a/a/mod.py\n+++ b/a/mod.py\n" "@@ -1,1 +1,2 @@\n keep = 1\n+added = 2\n"
    )

    def test_exact_path_under_a_top_level_a_directory_is_found(self):
        assert build_diff_index(self.DIFF).get("a/mod.py") is not None
