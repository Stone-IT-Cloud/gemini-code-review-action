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
"""Review formatting helpers — severity filtering and comment rendering."""

import json
import re
from dataclasses import dataclass

from loguru import logger

from code_reviewer.review_parser import (
    _unwrap_review_dict,
    _validate_review_item,
    parse_review_response,
    recover_json_objects,
    strip_markdown_fences,
)
from code_reviewer.utils import create_suggestion_fence

# Severity mapping for filtering
SEVERITY_MAP = {"trivial": 1, "important": 2, "critical": 3}

UNPARSED_SUMMARY = "⚠️ Review unavailable — the model response could not be parsed."
UNPARSED_NOTICE = (
    "No review items could be extracted from the model output. " "The raw payload is available in the action logs."
)

# Reviewer-facing labels for the verifier's drop reasons.
DROP_REASON_LABELS = {
    "file_not_in_diff": "file not in the diff",
    "unlocatable_anchor": "anchor not found in the changed lines",
    "evidence_mismatch": "quoted code not found in the file",
    "already_satisfied": "claim already satisfied by the code",
    "contradicted_claim": "claim contradicted by the code",
    "uncited_convention": "convention claim without a citation",
    "no_op_suggestion": "suggestion does not change the code",
}


def filter_by_severity(items: list[dict], min_severity: str) -> list[dict]:
    """Filter review items based on minimum severity threshold.

    Args:
        items: List of review items with 'severity' field
        min_severity: Minimum severity level (trivial, important, critical)

    Returns:
        Filtered list of items that meet the threshold
    """
    min_severity_normalized = min_severity.strip().lower()
    if min_severity_normalized not in SEVERITY_MAP:
        logger.warning(f"Unknown severity threshold '{min_severity}', defaulting to 'important'")
        min_severity_normalized = "important"

    min_level = SEVERITY_MAP[min_severity_normalized]
    filtered: list[dict] = []

    for item in items:
        item_severity = item.get("severity", "important").lower()
        item_level = SEVERITY_MAP.get(item_severity, SEVERITY_MAP["important"])

        if item_level >= min_level:
            filtered.append(item)
        else:
            file_name = item.get("file", "unknown")
            logger.info(f"Skipping {item_severity.upper()} comment on file {file_name}")

    return filtered


def _format_item_line(item: dict) -> str:
    """Format a single review item into a Markdown string with optional suggestion."""
    severity = item["severity"].upper()
    file_name = item["file"]
    line_num = item["line"]
    comment = item["comment"]
    suggestion = item.get("suggestion")

    loc = f"{file_name}:{line_num}" if line_num != 0 else file_name
    formatted = f"**[{severity}]** `{loc}`: {comment}"
    if suggestion:
        formatted += create_suggestion_fence(suggestion)
    return formatted


def _collect_review_items(chunked_reviews: list[str]) -> tuple[list[dict], bool]:
    """Parse chunked review texts into validated items.

    Returns:
        (all_items, any_parsed) where any_parsed is True if at least one chunk
        contained valid JSON (even if the JSON array was empty).
    """
    all_items: list[dict] = []
    any_parsed = False
    for chunk_text in chunked_reviews:
        parsed = parse_review_response(chunk_text)
        if parsed:
            all_items.extend(parsed)
            any_parsed = True
        elif _is_json_payload(chunk_text):
            # Valid JSON whose items all failed validation is still a JSON answer,
            # not an unreadable payload: the caller must not treat it as a crash.
            any_parsed = True
    return all_items, any_parsed


def _is_json_payload(text: str | None) -> bool:
    """Whether *text* carries JSON we could at least read (valid or recoverable)."""
    cleaned = strip_markdown_fences(text or "").strip()
    if not cleaned.startswith(("[", "{")):
        return False
    try:
        json.loads(cleaned)
        return True
    except json.JSONDecodeError:
        return bool(recover_json_objects(cleaned))


def _is_unparseable_json(text: str | None) -> bool:
    """Whether *text* looks like JSON but nothing usable could be extracted."""
    cleaned = strip_markdown_fences(text or "").strip()
    return cleaned.startswith(("[", "{")) and not _is_json_payload(text)


def _is_verdict_item(item: object) -> bool:
    """A usable finding, or the clean-sentinel item the prompt mandates."""
    if not isinstance(item, dict):
        return False
    if _validate_review_item(item) is not None:
        return True
    return bool(str(item.get("comment") or "").strip())


def _has_any_item(items: list) -> bool:
    """True for an explicit "no findings" answer or at least one verdict item."""
    return not items or any(_is_verdict_item(item) for item in items)


def _carries_verdict(text: str | None) -> bool:
    """Whether the payload answers with review items, possibly none (S7).

    JSON syntax alone is not a verdict: an error object or an array holding only
    invalid items supplies neither a finding nor a clean bill of health, while
    an empty array is an explicit "nothing found".
    """
    cleaned = strip_markdown_fences(text or "").strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return bool(recover_json_objects(cleaned))
    if isinstance(parsed, list):
        return _has_any_item(parsed)
    if isinstance(parsed, dict):
        unwrapped = _unwrap_review_dict(parsed)
        if unwrapped != [parsed]:
            return _has_any_item(unwrapped)
        return bool(parse_review_response(cleaned))
    return False


@dataclass(frozen=True)
class ParseOutcome:
    """How many model chunks produced a readable verdict."""

    total: int
    readable: int
    unreadable: int

    @property
    def failed(self) -> bool:
        """True when not a single chunk produced a readable verdict."""
        return self.total > 0 and self.readable == 0

    def notice(self) -> str:
        """Reviewer-facing statement of how much of the run was unreadable."""
        return f"⚠️ {self.unreadable} of {self.total} review chunk(s) could not be parsed; the review is incomplete."


def summarize_parse_outcome(chunked_reviews: list[str]) -> ParseOutcome:
    """Count how many chunks carried a readable JSON verdict."""
    total = len(chunked_reviews)
    unreadable = sum(1 for text in chunked_reviews if not _carries_verdict(text))
    return ParseOutcome(total=total, readable=total - unreadable, unreadable=unreadable)


# ---------------------------------------------------------------------------
# Structured review summary
# ---------------------------------------------------------------------------

SEVERITY_ICONS = {"critical": "🔴", "important": "🟡", "trivial": "🔵"}


def _parse_diff_stats(diff: str) -> dict[str, int]:
    """Parse diff stats from a unified diff string.

    Returns:
        Dict with ``additions``, ``deletions``, and ``files`` counts.
    """
    # Count lines starting with + (but not +++ which is file headers)
    additions = len(re.findall(r"^\+[^+]", diff, re.MULTILINE))
    # Count lines starting with - (but not --- which is file headers)
    deletions = len(re.findall(r"^\-[^-]", diff, re.MULTILINE))
    files = len(re.findall(r"^\+\+\+ b/", diff, re.MULTILINE))
    return {"additions": additions, "deletions": deletions, "files": files}


def _count_by_severity(all_items: list[dict]) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Count items per severity and keep up to two short descriptions each."""
    counts: dict[str, int] = {}
    short_descriptions: dict[str, list[str]] = {}
    for item in all_items:
        sev = item.get("severity", "important").lower()
        counts.setdefault(sev, 0)
        short_descriptions.setdefault(sev, [])
        counts[sev] += 1
        if len(short_descriptions[sev]) < 2:
            short_descriptions[sev].append((item.get("comment") or "")[:60])
    return counts, short_descriptions


def _diff_stats_line(diff_stats: dict[str, int], commit_hash: str | None = None) -> str:
    """Render the diff-stats header line, stating the reviewed commit."""
    additions = diff_stats.get("additions", 0)
    deletions = diff_stats.get("deletions", 0)
    files = diff_stats.get("files", 0)
    line = f"📋 Review: +{additions} / -{deletions} lines, {files} files"
    if commit_hash:
        line += f" @ {short_commit(commit_hash)}"
    return line


def short_commit(commit_hash: str) -> str:
    """Seven-character commit shown to reviewers."""
    return (commit_hash or "").strip()[:7]


def _evidence_notice_lines(dropped: dict[str, int] | None, repeated: int) -> list[str]:
    """State what verification and de-duplication removed, and why."""
    lines: list[str] = []
    if dropped:
        total = sum(dropped.values())
        details = ", ".join(
            f"{count} {DROP_REASON_LABELS.get(reason, reason)}" for reason, count in sorted(dropped.items())
        )
        lines.append(f"🔍 {total} finding(s) dropped by verification — {details}")
    if repeated:
        lines.append(f"🔁 {repeated} finding(s) already posted on this pull request")
    return lines


def build_review_summary(
    all_items: list[dict],
    diff_stats: dict[str, int] | None = None,
    commit_hash: str | None = None,
    dropped: dict[str, int] | None = None,
    repeated: int = 0,
) -> str:
    """Build a structured summary header for the review.

    Args:
        all_items: List of review items with ``severity`` and ``comment`` keys.
        diff_stats: Optional dict with ``additions``, ``deletions``, ``files``.
        commit_hash: Commit the run covers; stated in the header when present.
        dropped: Counts of findings verification refused, keyed by reason.
        repeated: Findings already posted on this pull request.

    Returns:
        A markdown summary string, empty if there's no data.
    """
    lines = [_diff_stats_line(diff_stats, commit_hash) if diff_stats else _review_header(commit_hash)]
    if all_items:
        lines.extend(_severity_lines(all_items))
    else:
        lines.append("✅ No issues found.")
    lines.extend(_evidence_notice_lines(dropped, repeated))
    return "\n".join(lines)


def _review_header(commit_hash: str | None) -> str:
    """Header used when the diff stats are unavailable."""
    return f"📋 Review @ {short_commit(commit_hash)}" if commit_hash else "📋 Review"


def _severity_lines(all_items: list[dict]) -> list[str]:
    """One line per severity present, with up to two short descriptions."""
    counts, short_descriptions = _count_by_severity(all_items)
    lines: list[str] = []
    for sev in ("critical", "important", "trivial"):
        if sev in counts:
            icon = SEVERITY_ICONS.get(sev, "•")
            descs = short_descriptions.get(sev, [])
            desc_str = f" — {', '.join(descs)}" if descs else ""
            lines.append(f"{icon} {counts[sev]} {sev.upper()}{desc_str}")
    return lines


def _structured_body(
    chunked_reviews: list[str],
    summarized_review: str,
    min_severity: str,
) -> tuple[str, list[dict], bool]:
    """Resolve the per-item body and report whether the payload was unreadable.

    Returns:
        ``(body, items, unparsed)``. ``unparsed`` is True when the model
        answered with JSON that could not be read at all, so the caller can say
        so instead of claiming there were no issues.
    """
    all_items, any_parsed = _collect_review_items(chunked_reviews)
    if all_items and min_severity:
        all_items = filter_by_severity(all_items, min_severity)
    if all_items:
        return "\n\n".join(_format_item_line(item) for item in all_items), all_items, False
    if any_parsed:
        body, items = _fallback_from_summary(summarized_review, min_severity)
        return body, items, False
    if not chunked_reviews:
        return "", [], False

    raw_text = "\n".join(chunked_reviews)
    if _is_unparseable_json(raw_text):
        logger.warning("Model returned JSON that could not be parsed; suppressing the raw payload")
    else:
        logger.warning("Model produced prose instead of a JSON verdict; suppressing the raw payload")
    # Prose is not a verdict: say the review is unavailable instead of echoing it.
    return "", [], True


def _fallback_from_summary(summarized_review: str, min_severity: str) -> tuple[str, list[dict]]:
    """Parse the summary itself when the chunk payload was valid JSON but unusable."""
    stripped = summarized_review.strip()
    if not (stripped.startswith("[") or stripped.startswith("{")):
        return "", []
    from code_reviewer.review_parser import parse_review_response  # pylint: disable=import-outside-toplevel

    items = parse_review_response(summarized_review)
    if items and min_severity:
        items = filter_by_severity(items, min_severity)
    if not items:
        return "", []
    return "\n\n".join(_format_item_line(item) for item in items), items


def _unavailable_comment(commit_hash: str | None) -> str:
    """State that no verdict was read, naming the commit the run covers."""
    header = f"{_review_header(commit_hash)}\n\n" if commit_hash else ""
    return f"{header}{UNPARSED_SUMMARY}\n\n---\n\n{UNPARSED_NOTICE}"


def format_unavailable_review(message: str, commit_hash: str | None = None) -> str:
    """State that the review could not run, instead of a clean result."""
    header = f"{_review_header(commit_hash)}\n\n" if commit_hash else ""
    return f"{header}{message}\n\n---\n\n{UNPARSED_NOTICE}"


def _selected_body(items: list[dict]) -> str:
    """Render exactly the findings the caller selected."""
    return "\n\n".join(_format_item_line(item) for item in items)


def _wrap_selected(body: str, summarized_review: str, chunked_reviews: list[str]) -> str:
    """Wrap a multi-chunk review in <details>, never echoing a raw payload."""
    if len(chunked_reviews) > 1 and body.strip() and not _is_json_payload(summarized_review):
        return f"<details>\n    <summary>{summarized_review}</summary>\n    {body}\n    </details>"
    return body


def format_review_comment(
    summarized_review: str,
    chunked_reviews: list[str],
    min_severity: str = "trivial",
    diff: str | None = None,
    commit_hash: str | None = None,
    dropped: dict[str, int] | None = None,
    repeated: int = 0,
    items: list[dict] | None = None,
) -> str:
    """Format reviews, parsing structured JSON when possible.

    Args:
        summarized_review: Summarized review text.
        chunked_reviews: List of chunked review texts.
        min_severity: Minimum severity threshold.
        diff: Optional full diff string. When provided, a structured summary
              header is prepended.
        commit_hash: Commit the run covers, stated in the summary header.
        dropped: Counts of findings verification refused, keyed by reason.
        repeated: Findings already posted on this pull request.
        items: Findings the caller already selected. When given, the body is
              built from exactly these items and nothing is re-parsed.

    Returns:
        Formatted review comment string. Raw JSON is never echoed back.
    """
    if items is None:
        structured_body, all_items, unparsed = _structured_body(chunked_reviews, summarized_review, min_severity)
        body = _wrap_body(structured_body, summarized_review, chunked_reviews)
    else:
        all_items = list(items)
        unparsed = summarize_parse_outcome(chunked_reviews).failed
        body = _wrap_selected(_selected_body(all_items), summarized_review, chunked_reviews)
    if unparsed:
        # Say what happened instead of echoing a payload we could not read.
        return _unavailable_comment(commit_hash)

    if diff is not None:
        summary = build_review_summary(
            all_items=all_items,
            diff_stats=_parse_diff_stats(diff),
            commit_hash=commit_hash,
            dropped=dropped,
            repeated=repeated,
        )
        if summary:
            body = f"{summary}\n\n---\n\n{body}" if body.strip() else summary

    if not body.strip():
        # Nothing to correct: stay silent so no comment (and no tokens) is spent.
        logger.info("No review findings; returning an empty comment so nothing is posted")
        return ""
    return body


def _wrap_body(
    structured_body: str,
    summarized_review: str,
    chunked_reviews: list[str],
) -> str:
    """Pick between the structured body, the raw summary and a details wrapper."""
    if len(chunked_reviews) > 1:
        return f"<details>\n    <summary>{summarized_review}</summary>\n    {structured_body}\n    </details>"
    if structured_body:
        return structured_body
    if _is_json_payload(summarized_review):
        # Never echo the model's raw JSON back to the pull request.
        return ""
    return summarized_review


def filter_by_min_confidence(items: list[dict], min_confidence: float) -> list[dict]:
    """Drop findings whose explicit confidence is below the threshold.

    Findings without a confidence value are kept: the gate only suppresses
    claims the model itself marked as uncertain (S8).

    Args:
        items: Review items, optionally carrying a ``confidence`` float.
        min_confidence: Threshold in 0..1; 0 disables the gate.

    Returns:
        The items at or above the threshold.
    """
    threshold = max(0.0, min(1.0, min_confidence))
    if threshold <= 0.0:
        return list(items)

    kept: list[dict] = []
    for item in items:
        value = item.get("confidence")
        if isinstance(value, int | float) and not isinstance(value, bool) and value < threshold:
            logger.info(
                f"Suppressing {item.get('severity', 'important')} finding on {item.get('file')} "
                f"with confidence {value} < {threshold}"
            )
            continue
        kept.append(item)
    return kept
