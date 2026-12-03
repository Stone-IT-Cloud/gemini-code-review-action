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
"""Finding verification — drop claims the reviewed code does not support.

The model is asked for a verbatim `evidence` line, but a claim is only worth
posting when the code agrees with it. Every finding therefore passes through
this module before it reaches the pull request: the anchor must exist on the
RIGHT side of the diff, the quoted evidence must occur in the reviewed code,
an asserted absence must not be contradicted by the enclosing symbol, a
convention claim must cite a path or count, and a suggestion must change
something.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from code_reviewer.diff_index import DiffIndex, FileDiff

REASON_FILE_NOT_IN_DIFF = "file_not_in_diff"
REASON_UNLOCATABLE_ANCHOR = "unlocatable_anchor"
REASON_EVIDENCE_MISMATCH = "evidence_mismatch"
REASON_ALREADY_SATISFIED = "already_satisfied"
REASON_CONTRADICTED_CLAIM = "contradicted_claim"
REASON_UNCITED_CONVENTION = "uncited_convention"
REASON_NO_OP_SUGGESTION = "no_op_suggestion"

_ADD_INTENT_RE = re.compile(
    r"\b(?:add|adds|adding|declare|declares|annotate|specify|use|uses|" r"missing|lacks?|needs?|should\s+be|prefer)\b",
    re.IGNORECASE,
)
# A negation only matters next to the demand it negates ("Do not use X" asks for
# removal; "Use X to avoid boilerplate" is still an affirmative recommendation).
_NEGATION_RE = re.compile(r"\b(?:not|never|avoid|stop|without)\b|n't", re.IGNORECASE)
_NEGATION_WINDOW = 24
_QUOTED_TOKEN_RE = re.compile(r"`([^`]{2,80})`")
_TYPE_KEYWORDS = frozenset(
    {"Promise", "Readonly", "ReadonlyMap", "ReadonlyArray", "Record", "Partial", "Optional", "Map", "Set", "Array"}
)
_CITATION_RE = re.compile(
    r"\b[\w.-]+/[\w./-]+"
    r"|\b[\w-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|go|java|rb|php|rs|kt|cs|swift|md|yml|yaml|toml|json|txt|ini|cfg|xml|html|css|scss)\b"
    r"|\b\d+\s+of\b"
    r"|\b\d+\s*/\s*\d+\b"
    r"|\b\d+\s+(?:files|modules|handlers|exports|calls|occurrences|places|times|lines|usages)\b",
    re.IGNORECASE,
)
_CONVENTION_RE = re.compile(
    r"project\s+(?:standard|convention|style)"
    r"|codebase\s+(?:standard|convention|style)"
    r"|repository\s+(?:standard|convention)"
    r"|house\s+style"
    r"|existing\s+(?:pattern|convention)"
    r"|naming\s+convention"
    r"|violates?\b[^.]{0,60}\bconvention",
    re.IGNORECASE,
)
_ANY_CLAIM_RE = re.compile(
    r"implicit\s+`?any`?" r"|uses?\s+`?any`?" r"|`any`\s+types?" r"|\bany\s+types?\b",
    re.IGNORECASE,
)
_RETURN_TYPE_CLAIM_RE = re.compile(
    r"(?:missing|no|lacks?|without)\s+(?:an?\s+)?(?:explicit\s+)?return\s+type",
    re.IGNORECASE,
)
_ANY_TOKEN_RE = re.compile(r"\bany\b", re.IGNORECASE)
_ARROW_RETURN_RE = re.compile(r"\)[ \t]*->")
_TYPED_SIGNATURE_RE = re.compile(r"\)[ \t]*:[ \t]*[A-Za-z_][\w<>\[\]|,. ]*[ \t]*\{")
_DECLARATION_RE = re.compile(
    r"^\s*(?:export\s+)?(?:public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+)*"
    r"(?:def|function|class|const|let|var|interface|type|func)\s+",
)


@dataclass(frozen=True)
class DroppedFinding:
    """A finding that verification refused, with the machine-readable reason."""

    item: dict
    reason: str


@dataclass
class VerificationResult:
    """Findings that survived verification plus the ones that did not."""

    kept: list[dict] = field(default_factory=list)
    dropped: list[DroppedFinding] = field(default_factory=list)

    def reasons(self) -> list[str]:
        """Reason code per dropped finding, in order."""
        return [dropped.reason for dropped in self.dropped]

    def drop_counts(self) -> dict[str, int]:
        """Number of dropped findings per reason code."""
        return dict(Counter(self.reasons()))


def _normalize_ws(text: str) -> str:
    """Collapse whitespace so quotes and source compare on content alone."""
    return re.sub(r"\s+", " ", text or "").strip()


def verify_findings(
    items: list[dict],
    diff_index: DiffIndex,
    repo_root: str | None = None,
) -> VerificationResult:
    """Verify every finding against the reviewed diff and the checked-out code.

    Args:
        items: Parsed review items (file, line, comment, optional evidence/suggestion).
        diff_index: New-side line index of the reviewed diff.
        repo_root: Repository root holding the reviewed files; when absent the
            diff alone is used for verification.

    Returns:
        The kept items (with corrected anchors) and the dropped ones with reasons.
    """
    if not diff_index:
        # Nothing to verify against; refuse to silently delete every finding.
        return VerificationResult(kept=list(items))

    result = VerificationResult()
    for item in items:
        kept_item, reason = _assess(item, diff_index, repo_root)
        if kept_item is not None:
            result.kept.append(kept_item)
            continue
        logger.info(f"Dropped finding {item.get('file')}:{item.get('line')} — {reason}")
        result.dropped.append(DroppedFinding(item=item, reason=reason or ""))
    return result


def _assess(item: dict, diff_index: DiffIndex, repo_root: str | None) -> tuple[dict | None, str | None]:
    """Decide whether one finding may be posted."""
    file_diff = diff_index.get(str(item.get("file") or ""))
    if file_diff is None:
        return None, REASON_FILE_NOT_IN_DIFF

    if not file_diff.right_lines():
        # The diff carries no line information for this file (binary, mode-only or
        # truncated payload). Nothing here can prove the finding wrong, so keep it
        # as reported instead of silently deleting a real review.
        return dict(item), None

    anchor = _resolve_anchor(item, file_diff)
    if anchor is None:
        return None, REASON_UNLOCATABLE_ANCHOR

    source = _read_source(repo_root, file_diff.path)
    if not _evidence_matches(item.get("evidence"), file_diff, source):
        return None, REASON_EVIDENCE_MISMATCH

    comment = str(item.get("comment") or "")
    region = _region_text(file_diff, anchor, source)
    claim_reason = _claim_rejection(comment, region)
    if claim_reason is not None:
        return None, claim_reason

    if _is_no_op_suggestion(item.get("suggestion"), file_diff, anchor):
        return None, REASON_NO_OP_SUGGESTION

    return {**item, "line": anchor}, None


def _resolve_anchor(item: dict, file_diff: FileDiff) -> int | None:
    """Anchor on the quoted evidence line nearest the reported line (S2).

    The evidence is the subject of the finding, so it decides the anchor, but a
    line quoted twice must not move a finding that already sits on the right
    occurrence: the nearest match to the reported line wins.
    """
    reported = item.get("line")
    valid_reported = reported if isinstance(reported, int) and reported in file_diff.right_lines() else None
    probe = _evidence_probe(item.get("evidence"))
    if not probe:
        return valid_reported
    occurrences = file_diff.find_lines(probe)
    if not occurrences:
        return valid_reported
    if valid_reported is None:
        added_occurrences = [number for number in occurrences if number in file_diff.added]
        return (added_occurrences or occurrences)[0]
    return min(occurrences, key=lambda number: (abs(number - valid_reported), number))


def _evidence_probe(evidence: object) -> str:
    """First non-empty line of the quoted evidence."""
    if not isinstance(evidence, str):
        return ""
    for line in evidence.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _hunk_text(file_diff: FileDiff) -> str:
    """Every RIGHT-side line of the file, in new-side order."""
    return "\n".join(file_diff.right_line(number) or "" for number in sorted(file_diff.right_lines()))


def _evidence_matches(evidence: object, file_diff: FileDiff, source: str | None) -> bool:
    """Whether the quoted code actually occurs in the reviewed file or its hunk."""
    if not isinstance(evidence, str) or not evidence.strip():
        return True
    needle = _normalize_ws(evidence)
    haystacks = [_hunk_text(file_diff)]
    if source:
        haystacks.append(source)
    return any(needle in _normalize_ws(haystack) for haystack in haystacks)


def _read_source(repo_root: str | None, path: str) -> str | None:
    """Read a reviewed file from the checkout, refusing paths outside the root."""
    if not repo_root:
        return None
    root = Path(repo_root).resolve()
    candidate = (root / path).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    try:
        return candidate.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _region_text(file_diff: FileDiff, anchor: int, source: str | None) -> str:
    """Code the claim is judged against: the enclosing symbol, else the hunk."""
    if source:
        lines = source.splitlines()
        if 0 < anchor <= len(lines):
            return _enclosing_region(lines, anchor)
    return _hunk_text(file_diff)


def _enclosing_region(lines: list[str], anchor: int) -> str:
    """The declaration containing *anchor* (1-based) up to the next sibling."""
    index = min(max(anchor - 1, 0), len(lines) - 1)
    start = _declaration_start(lines, index)
    if start is None:
        return "\n".join(lines)
    return "\n".join(lines[start : _block_end(lines, start)])


def _declaration_start(lines: list[str], index: int) -> int | None:
    """Nearest declaration line at or above *index*."""
    for position in range(index, max(index - 80, -1), -1):
        if _DECLARATION_RE.match(lines[position]):
            return position
    return None


def _block_end(lines: list[str], start: int) -> int:
    """Index just past the last line belonging to the declaration at *start*."""
    indent = _indent_of(lines[start])
    for position in range(start + 1, len(lines)):
        if _indent_of(lines[position]) <= indent and _DECLARATION_RE.match(lines[position]):
            return position
    return len(lines)


def _indent_of(line: str) -> int:
    """Column of the first non-space character."""
    return len(line) - len(line.lstrip())


def _claim_rejection(comment: str, region: str) -> str | None:
    """Reason the comment's claim fails against *region*, or None when it holds."""
    if _asks_for_code_already_present(comment, region):
        return REASON_ALREADY_SATISFIED
    if _asserts_contradicted_absence(comment, region):
        return REASON_CONTRADICTED_CLAIM
    if _is_uncited_convention(comment):
        return REASON_UNCITED_CONVENTION
    return None


def _quoted_tokens(comment: str) -> list[str]:
    """Backticked code tokens the comment quotes."""
    return [token.strip() for token in _QUOTED_TOKEN_RE.findall(comment) if token.strip()]


def _is_type_token(token: str) -> bool:
    """Whether a quoted token looks like a type or annotation, not an identifier."""
    if len(token) < 2 or "/" in token or _CITATION_RE.fullmatch(token):
        return False
    if "<" in token or ">" in token or token.endswith("[]"):
        return True
    if token in _TYPE_KEYWORDS:
        return True
    return bool(re.fullmatch(r"[A-Z][\w.]*", token))


def _asks_for_code_already_present(comment: str, region: str) -> bool:
    """True when every type the comment quotes already exists in the region.

    A replacement claim quotes the type to replace as well as the new one, so a
    single already-present token must not satisfy the demand (S4a).
    """
    if not _ADD_INTENT_RE.search(comment) or _negates_the_demand(comment):
        # "Do not use `MD5`" asks for a removal: the token being present is the
        # reason to report it, not a reason to drop the finding.
        return False
    normalized_region = _normalize_ws(region)
    tokens = [token for token in _quoted_tokens(comment) if _is_type_token(token)]
    return bool(tokens) and all(_normalize_ws(token) in normalized_region for token in tokens)


def _has_return_annotation(region: str) -> bool:
    """Whether any signature in the region declares a return type."""
    return bool(_ARROW_RETURN_RE.search(region) or _TYPED_SIGNATURE_RE.search(region))


def _asserts_contradicted_absence(comment: str, region: str) -> bool:
    """True when the comment claims an absence the region's code contradicts."""
    if _ANY_CLAIM_RE.search(comment) and _parameters_are_annotated(region) and not _ANY_TOKEN_RE.search(region):
        # Only typed code can contradict an implicit-`any` claim: untyped code
        # really is untyped, and the absence of the literal token proves nothing.
        return True
    return bool(_RETURN_TYPE_CLAIM_RE.search(comment) and _has_return_annotation(region))


def _negates_the_demand(comment: str) -> bool:
    """Whether a negation sits immediately before a demand in *comment*."""
    for match in _ADD_INTENT_RE.finditer(comment):
        window = comment[max(0, match.start() - _NEGATION_WINDOW) : match.start()]
        if _NEGATION_RE.search(window):
            return True
    return False


def _parameters_are_annotated(region: str) -> bool:
    """Whether every parameter of the first signature carries a type.

    In ``parse(value, limit: number)`` the ``value`` parameter is still
    implicitly ``any``, so an implicit-any claim cannot be refuted there.
    """
    signature = re.search(r"\(([^()]*)\)", region)
    if signature is None:
        return False
    for raw in signature.group(1).split(","):
        parameter = raw.strip()
        if not parameter or parameter in ("self", "cls"):
            continue
        if ":" not in parameter:
            # Optional (`value?`) or rest (`...args`) parameters are still untyped.
            return False
    return True


def _is_uncited_convention(comment: str) -> bool:
    """True when the comment asserts a project convention without evidence."""
    return bool(_CONVENTION_RE.search(comment)) and not _CITATION_RE.search(comment)


def _is_no_op_suggestion(suggestion: object, file_diff: FileDiff, anchor: int) -> bool:
    """True when the suggested patch is identical to the anchored line.

    Only surrounding whitespace is ignored: collapsing whitespace inside a
    string literal changes behaviour, so such a patch is a real fix.
    """
    if not isinstance(suggestion, str) or not suggestion.strip():
        return False
    current = file_diff.right_line(anchor) or ""
    return suggestion.strip() == current.strip()
