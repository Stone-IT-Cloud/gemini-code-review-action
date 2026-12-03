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
"""Finding fingerprints — suppress a claim that was already posted.

A review that runs on every push of a pull request must not re-post the same
finding on the new commit. Each posted inline comment therefore carries a
hidden marker with the fingerprint of its claim; a later run reads the markers
back from the pull request (including outdated comments) and skips them.
"""

import hashlib
import re
from collections.abc import Iterable

from code_reviewer.diff_index import normalize_path

MARKER_OPEN = "<!-- gemini-review-fp:"
MARKER_CLOSE = " -->"

MARKER_RE = re.compile(re.escape(MARKER_OPEN) + r"([0-9a-f]{40})" + re.escape(MARKER_CLOSE))

_SUGGESTION_FENCE_PREFIX = "```suggestion"
_SEVERITY_PREFIX_RE = re.compile(r"^\s*\*\*\[[A-Z]+\]\*\*\s*")
# Markdown emphasis is noise only in prose: inside a code span every character
# belongs to the claim (`retry_count`, `*ptr`).
_MARKDOWN_NOISE_RE = re.compile(r"[*_]")


def _normalize_comment(comment: str) -> str:
    """Reduce a comment to the claim it makes, ignoring formatting noise.

    Markdown emphasis is stripped from prose only; a code span is kept verbatim
    because ``retry_count``, ``retrycount`` and ``*ptr`` are different claims.
    """
    text = (comment or "").lower()
    parts = text.split("`")
    for index in range(0, len(parts), 2):
        parts[index] = _MARKDOWN_NOISE_RE.sub("", parts[index])
    text = re.sub(r"\s+", " ", "".join(parts)).strip()
    return text.rstrip(".!?:;,")


def finding_fingerprint(file_path: str, comment: str) -> str:
    """Stable digest of one claim on one file."""
    payload = f"{normalize_path(file_path)}\x00{_normalize_comment(comment)}"
    return hashlib.sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()


def append_fingerprint(body: str, fingerprint: str) -> str:
    """Append the hidden marker a later push can read back."""
    return f"{body}\n\n{MARKER_OPEN}{fingerprint}{MARKER_CLOSE}"


def extract_fingerprints(text: str) -> set[str]:
    """Every marker fingerprint contained in *text*."""
    return set(MARKER_RE.findall(text or ""))


def comment_text_from_body(body: str) -> str:
    """Recover the finding text from a posted comment body.

    Handles the severity prefix, an optional suggestion fence and the marker, so
    comments posted before markers existed can still be matched by content.
    """
    text = MARKER_RE.sub("", body or "")
    text = text.split(_SUGGESTION_FENCE_PREFIX)[0]
    text = _SEVERITY_PREFIX_RE.sub("", text.strip())
    return text.strip()


def select_new_findings(items: list[dict], seen: Iterable[str]) -> tuple[list[dict], list[dict]]:
    """Split findings into ones to post and ones already posted.

    Args:
        items: Verified findings, in posting order.
        seen: Fingerprints already on the pull request or in an earlier run.

    Returns:
        ``(fresh, repeated)`` where ``repeated`` holds the suppressed findings.
    """
    emitted = set(seen)
    fresh: list[dict] = []
    repeated: list[dict] = []
    for item in items:
        fingerprint = finding_fingerprint(str(item.get("file") or ""), str(item.get("comment") or ""))
        if fingerprint in emitted:
            repeated.append(item)
            continue
        emitted.add(fingerprint)
        fresh.append(item)
    return fresh, repeated
