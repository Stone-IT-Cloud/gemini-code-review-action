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
"""Unified diff index — per-file RIGHT-side line maps for finding anchors.

GitHub only accepts an inline review comment on a line that appears in the
reviewed diff. This module turns a unified diff into the exact set of
new-side (RIGHT) lines a comment may be attached to, together with their
text, so findings can be validated and re-anchored before they are posted.
"""

import re
from dataclasses import dataclass, field

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class FileDiff:
    """New-side view of a single file in the reviewed diff."""

    path: str
    added: dict[int, str] = field(default_factory=dict)
    context: dict[int, str] = field(default_factory=dict)

    def right_lines(self) -> frozenset[int]:
        """Every new-side line number an inline comment may target."""
        return frozenset(self.added) | frozenset(self.context)

    def right_line(self, line: int) -> str | None:
        """Return the new-side text of *line*, or None when it is not in the diff."""
        if line in self.added:
            return self.added[line]
        return self.context.get(line)

    def find_lines(self, needle: str) -> list[int]:
        """Every new-side line whose stripped text equals *needle*, in order."""
        target = needle.strip()
        if not target:
            return []
        matches = {
            number
            for line_map in (self.added, self.context)
            for number, text in line_map.items()
            if text.strip() == target
        }
        return sorted(matches)

    def find_line(self, needle: str) -> int | None:
        """Return the first new-side line whose stripped text equals *needle*."""
        matches = self.find_lines(needle)
        return matches[0] if matches else None


@dataclass(frozen=True)
class DiffIndex:
    """All files of a reviewed diff, keyed by repository-relative path."""

    files: dict[str, FileDiff] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Whether the diff carried any anchorable file."""
        return bool(self.files)

    def get(self, path: str) -> FileDiff | None:
        """Look up a file by exact path first, then tolerating git prefixes."""
        if path in self.files:
            return self.files[path]
        return self.files.get(normalize_path(path))

    def paths(self) -> tuple[str, ...]:
        """Every path present in the diff."""
        return tuple(self.files)


def normalize_path(path: str) -> str:
    """Strip diff prefixes, quotes and './' so paths compare reliably."""
    cleaned = (path or "").strip().strip('"')
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    for prefix in ("a/", "b/"):
        if cleaned.startswith(prefix):
            return cleaned[len(prefix) :]
    return cleaned


class _DiffFileState:
    """Mutable accumulator for one file while its hunks are parsed."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.added: dict[int, str] = {}
        self.context: dict[int, str] = {}
        self.deleted = False
        self.new_line = 0
        self.old_left = 0
        self.new_left = 0

    def in_hunk(self) -> bool:
        """Whether the parser is still consuming hunk body lines."""
        return self.old_left > 0 or self.new_left > 0

    def start_hunk(self, old_len: int, new_start: int, new_len: int) -> None:
        """Begin a hunk: reset the new-side counter from the header."""
        self.new_line = new_start
        self.old_left = old_len
        self.new_left = new_len

    def consume(self, raw: str) -> None:
        """Consume one hunk body line, classifying it by its prefix."""
        if raw.startswith("\\"):
            return
        if raw.startswith("+"):
            self.added[self.new_line] = raw[1:]
            self.new_line += 1
            self.new_left = max(self.new_left - 1, 0)
            return
        if raw.startswith("-"):
            self.old_left = max(self.old_left - 1, 0)
            return
        self.context[self.new_line] = raw[1:] if raw.startswith(" ") else raw
        self.new_line += 1
        self.new_left = max(self.new_left - 1, 0)
        self.old_left = max(self.old_left - 1, 0)

    def freeze(self) -> tuple[str, FileDiff] | None:
        """Return the indexed file, or None when it cannot be anchored on."""
        if self.deleted:
            return None
        return self.path, FileDiff(path=self.path, added=dict(self.added), context=dict(self.context))


def _path_from_git_header(raw: str) -> str:
    """Extract the new-side path from 'diff --git a/x b/y'."""
    parts = raw[len("diff --git ") :].split(" b/")
    return normalize_path("b/" + parts[1]) if len(parts) == 2 else normalize_path(parts[0])


def _hunk_lengths(match: re.Match) -> tuple[int, int, int]:
    """Read (old_len, new_start, new_len) from a hunk header match."""
    old_len = int(match.group(1)) if match.group(1) else 1
    new_start = int(match.group(2))
    new_len = int(match.group(3)) if match.group(3) else 1
    return old_len, new_start, new_len


def build_diff_index(diff: str) -> DiffIndex:
    """Parse a unified diff into per-file RIGHT-side line maps."""
    files: dict[str, FileDiff] = {}
    state: _DiffFileState | None = None

    def flush() -> None:
        if state is None:
            return
        frozen = state.freeze()
        if frozen is not None:
            files[frozen[0]] = frozen[1]

    for raw in (diff or "").splitlines():
        if state is not None and state.in_hunk():
            state.consume(raw)
            continue

        if raw.startswith("diff --git "):
            flush()
            state = _DiffFileState(_path_from_git_header(raw))
            continue
        if state is None:
            continue
        state = _consume_header(raw, state)

    flush()
    return DiffIndex(files=files)


def _consume_header(raw: str, state: _DiffFileState) -> _DiffFileState:
    """Apply one non-hunk header line and return the current file state."""
    if raw.startswith("+++ "):
        target = raw[4:].strip()
        if target == "/dev/null":
            state.deleted = True
        else:
            state.path = normalize_path(target)
        return state
    match = _HUNK_RE.match(raw)
    if match:
        state.start_hunk(*_hunk_lengths(match))
    return state
