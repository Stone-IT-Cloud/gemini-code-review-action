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
"""CLI entry point for Gemini Code Review — local and CI modes."""

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import click
from github.GithubException import GithubException
from loguru import logger

from code_reviewer.config import AiReviewConfig, check_required_env_vars
from code_reviewer.diff_index import build_diff_index
from code_reviewer.finding_fingerprint import select_new_findings
from code_reviewer.finding_verifier import verify_findings
from code_reviewer.github_client import (
    create_a_comment_to_pull_request,
    create_inline_review_comments,
    get_all_pr_comments_text,
    get_posted_finding_fingerprints,
    write_github_output,
)
from code_reviewer.llm import LLMClient, get_llm_client
from code_reviewer.llm.review import run_review
from code_reviewer.model_health import ModelHealthStore
from code_reviewer.prompts import get_review_prompt
from code_reviewer.review_formatter import (
    UNPARSED_SUMMARY,
    ParseOutcome,
    filter_by_min_confidence,
    filter_by_severity,
    format_review_comment,
    format_unavailable_review,
    summarize_parse_outcome,
)
from code_reviewer.review_parser import parse_review_response

# ANSI color codes for local review output (module-level to reduce locals in print_local_review)
_ANSI = {
    "RED": "\033[91m",
    "YELLOW": "\033[93m",
    "BLUE": "\033[94m",
    "CYAN": "\033[96m",
    "GREEN": "\033[92m",
    "MAGENTA": "\033[95m",
    "GRAY": "\033[90m",
    "BOLD": "\033[1m",
    "DIM": "\033[2m",
    "RESET": "\033[0m",
    "BG_RED": "\033[101m",
    "BG_YELLOW": "\033[103m",
    "BG_BLUE": "\033[104m",
}


def generate_diff_from_files(files: tuple) -> str:
    """Generate a unified diff from a list of files."""
    all_diffs = []
    for file_path in files:
        try:
            # Get the staged diff for this file
            result = subprocess.run(
                ["git", "diff", "--cached", file_path],
                capture_output=True,
                text=True,
                check=True,
            )
            if result.stdout.strip():
                all_diffs.append(result.stdout)
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to get diff for {file_path}: {e}")
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning(f"Unexpected error getting diff for {file_path}: {e}")

    return "\n".join(all_diffs)


def _print_review_title(c: SimpleNamespace) -> None:
    """Print the review title banner."""
    print("\n" + "=" * 80)
    print(f"{c.bold}{c.cyan}🤖 Gemini AI Code Review{c.reset}")
    print("=" * 80 + "\n")


def _print_severity_summary(filtered_items: list, min_severity: str, c: SimpleNamespace) -> None:
    """Group items by severity and print counts."""
    critical_items = [item for item in filtered_items if item.get("severity", "").lower() == "critical"]
    important_items = [item for item in filtered_items if item.get("severity", "").lower() == "important"]
    trivial_items = [item for item in filtered_items if item.get("severity", "").lower() == "trivial"]

    total = len(filtered_items)
    print(f"{c.bold}Found {total} issue(s):{c.reset}")
    if critical_items:
        print(f"  {c.red}{c.bold}● {len(critical_items)} CRITICAL{c.reset} {c.gray}(blocking){c.reset}")
    if important_items:
        print(f"  {c.yellow}{c.bold}● {len(important_items)} IMPORTANT{c.reset}")
    if trivial_items:
        print(f"  {c.blue}{c.bold}● {len(trivial_items)} TRIVIAL{c.reset}")
    print()


def _severity_display(severity: str, c: SimpleNamespace) -> tuple:
    """Get display colors and labels for a severity level.

    Returns:
        Tuple of (background_color, icon, label).
    """
    if severity == "CRITICAL":
        return c.bg_red, "🔴", "CRITICAL"
    if severity == "IMPORTANT":
        return c.bg_yellow, "🟡", "IMPORTANT"
    return c.bg_blue, "🔵", "TRIVIAL"


def _render_suggestion_block(suggestion: str, dash_line: str, c: SimpleNamespace) -> None:
    """Print a suggestion with basic syntax highlighting."""
    print(f"   {c.green}💡 Suggested Fix:{c.reset}")
    print(f"   {c.gray}{dash_line}{c.reset}")

    for line in suggestion.split("\n"):
        if line.strip().startswith("-"):
            print(f"   {c.red}{line}{c.reset}")
        elif line.strip().startswith("+"):
            print(f"   {c.green}{line}{c.reset}")
        elif line.strip().startswith("@@"):
            print(f"   {c.cyan}{line}{c.reset}")
        elif any(kw in line for kw in ["def ", "class ", "import ", "from "]):
            print(f"   {c.magenta}{line}{c.reset}")
        else:
            print(f"   {c.dim}{line}{c.reset}")

    print(f"   {c.gray}{dash_line}{c.reset}")


def _render_comment_block(comment: str) -> None:
    """Print a comment with word wrapping and indentation."""
    for comment_line in comment.split("\n"):
        if len(comment_line) > 70:
            words = comment_line.split()
            current_line = "      "
            for word in words:
                if len(current_line) + len(word) + 1 > 76:
                    print(current_line)
                    current_line = "      " + word
                else:
                    current_line += " " + word if current_line.strip() else word
            if current_line.strip():
                print(current_line)
        else:
            print(f"      {comment_line}")


def _render_item(item: dict, index: int, dash_line: str, c: SimpleNamespace) -> None:
    """Print a single review item with full formatting."""
    severity = item.get("severity", "unknown").upper()
    file_name = item.get("file", "unknown")
    line_num = item.get("line", "?")
    comment = item.get("comment", "")
    suggestion = item.get("suggestion", "")

    bg_color, icon, label = _severity_display(severity, c)

    # Header with severity badge
    print(f"{icon} {c.bold}Issue #{index}{c.reset} {bg_color}{c.bold} {label} {c.reset}")

    # File and line info
    print(f"   {c.cyan}📄 {file_name}{c.reset}{c.gray}:{line_num}{c.reset}")

    # Comment with word wrapping
    print(f"   {c.magenta}💬 Comment:{c.reset}")
    _render_comment_block(comment)

    # Code suggestion with syntax highlighting
    if suggestion:
        _render_suggestion_block(suggestion, dash_line, c)

    print()


def _print_overall_summary(summarized_review: str, c: SimpleNamespace) -> None:
    """Print the overall summary footer."""
    print("=" * 80)
    print(f"{c.bold}{c.cyan}📋 Overall Summary:{c.reset}")
    print(f"{c.dim}{summarized_review}{c.reset}")
    print("=" * 80)


def print_local_review(filtered_items: list, summarized_review: str, min_severity: str):
    """Print review results in human-readable format for local mode."""
    c = SimpleNamespace(**{k.lower(): v for k, v in _ANSI.items()})
    dash_line = "─" * 74

    _print_review_title(c)

    if not filtered_items:
        print(f"{c.green}{c.bold}✓ No issues found at {min_severity} level or above.{c.reset}\n")
        if summarized_review:
            print(f"{c.bold}{c.cyan}Summary:{c.reset}")
            print(f"{c.dim}{summarized_review}{c.reset}")
        return

    _print_severity_summary(filtered_items, min_severity, c)

    for i, item in enumerate(filtered_items, 1):
        _render_item(item, i, dash_line, c)

    if summarized_review:
        _print_overall_summary(summarized_review, c)

    print()


def _resolve_local_diff_source(files: tuple) -> str:
    """Resolve diff from local staged files or full git diff.

    Exits with code 0 if no changes detected, code 1 on git errors.
    """
    if files:
        logger.info(f"Running in local mode with {len(files)} files")
        diff = generate_diff_from_files(files)
        if not diff.strip():
            logger.info("No changes detected in staged files.")
            sys.exit(0)
        return diff

    logger.info("Running in local mode, getting staged files from git")
    try:
        result = subprocess.run(
            ["git", "diff", "--cached"],
            capture_output=True,
            text=True,
            check=True,
        )
        diff = result.stdout
        if not diff.strip():
            logger.info("No staged changes detected.")
            sys.exit(0)
        return diff
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to get git diff: {e}")
        sys.exit(1)


def _resolve_ci_diff_source(diff_file: str | None) -> str:
    """Read the diff from a CI diff file path.

    Exits with code 1 if no diff_file is provided.
    """
    if not diff_file:
        logger.error("--diff-file is required when not in local mode")
        sys.exit(1)

    curr_files = [str(p) for p in Path(".").iterdir() if p.is_file()]
    logger.info(f"Files in curr_dir: {curr_files}")
    with open(diff_file, encoding="utf-8") as f:
        return f.read()


def _resolve_diff_source(local: bool, files: tuple, diff_file: str | None) -> str:
    """Resolve the diff content from local staged files or CI diff file."""
    if local:
        return _resolve_local_diff_source(files)
    return _resolve_ci_diff_source(diff_file)


def _resolve_ci_env_vars() -> tuple:
    """Resolve CI-only environment variables and PR context.

    Collects PR comments, reviews, and optional supplemental reports
    (test results, coverage, bugbot) for richer review context.

    Returns:
        Tuple of (github_token, github_repo, pr_number, commit_hash,
                  comments_text, supplemental_context).
    """
    github_token = os.environ["GITHUB_TOKEN"]
    github_repo = os.environ["GITHUB_REPOSITORY"]
    pr_number = int(os.environ["GITHUB_PULL_REQUEST_NUMBER"])
    commit_hash = os.environ["GIT_COMMIT_HASH"]

    # ── PR discussion context ────────────────────────────────────────
    try:
        comments_text = get_all_pr_comments_text(
            github_token=github_token,
            github_repository=github_repo,
            pull_request_number=pr_number,
        )
    except (GithubException, Exception) as exc:
        logger.warning(f"Failed to fetch PR comments: {exc}")
        comments_text = ""

    # ── Supplemental context (test results, coverage, bugbot, etc.) ──
    supplemental_parts: list[str] = []
    _read_supplemental_file("TEST_RESULTS_PATH", "Test results", supplemental_parts)
    _read_supplemental_file("COVERAGE_REPORT_PATH", "Coverage report", supplemental_parts)
    _read_supplemental_file("BUGBOT_RESULTS_PATH", "Bugbot analysis", supplemental_parts)

    supplemental_context = "\n\n".join(supplemental_parts) if supplemental_parts else ""

    return github_token, github_repo, pr_number, commit_hash, comments_text, supplemental_context


def _read_supplemental_file(env_var: str, label: str, parts: list[str]) -> None:
    """Read a supplemental context file and append it to *parts*."""
    path = os.getenv(env_var, "")
    if not path:
        return
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            parts.append(f"[{label}]\n{content[:2000]}")
            logger.info(f"Loaded {label} ({len(content)} chars)")
    except OSError as exc:
        logger.warning(f"Failed to read {label} from {path}: {exc}")


def _dispatch_local_output(filtered_items: list, summarized_review: str, min_severity: str) -> None:
    """Print local review output and determine exit code.

    Exits with code 1 if critical issues are found, code 0 otherwise.
    """
    print_local_review(filtered_items, summarized_review, min_severity)

    critical_items = [item for item in filtered_items if item.get("severity", "").lower() == "critical"]

    if critical_items:
        logger.error(f"Found {len(critical_items)} CRITICAL issue(s). Blocking commit.")
        sys.exit(1)

    logger.info("Review complete. No critical issues found.")
    sys.exit(0)


def _post_single_review_comment(
    body: str,
    github_token: str,
    github_repository: str,
    pull_request_number: int,
    git_commit_hash: str,
) -> None:
    """Post a single review comment to the PR.

    Raises RuntimeError if the GitHub API returns an error status.
    """
    response = create_a_comment_to_pull_request(
        github_token=github_token,
        github_repository=github_repository,
        pull_request_number=pull_request_number,
        git_commit_hash=git_commit_hash,
        body=body,
    )
    if response.status_code >= 400:
        logger.error(f"Failed to post PR review comment: HTTP {response.status_code} - {response.text}")
        raise RuntimeError(f"GitHub API returned {response.status_code} when posting review comment")


def _dispatch_ci_output(
    filtered_items: list,
    review_comment: str,
    github_token: str,
    github_repository: str,
    pull_request_number: int,
    git_commit_hash: str,
) -> None:
    """Post inline comments or a single PR comment in CI mode.

    Attempts inline comments first; falls back to a single review comment
    if inline posting fails.  If there are no actionable items and the
    comment is purely informational, skips posting entirely.
    """
    if filtered_items:
        logger.info(f"Posting {len(filtered_items)} individual inline review comments")
        results = create_inline_review_comments(
            github_token=github_token,
            github_repository=github_repository,
            pull_request_number=pull_request_number,
            git_commit_hash=git_commit_hash,
            review_items=filtered_items,
        )

        failed = [r for r in results if r.get("status") in ("failed", "error")]
        if failed:
            logger.warning(f"{len(failed)} inline comments failed to post. Falling back to single review comment.")
            _post_single_review_comment(
                body=review_comment,
                github_token=github_token,
                github_repository=github_repository,
                pull_request_number=pull_request_number,
                git_commit_hash=git_commit_hash,
            )
    else:
        if not review_comment.strip():
            logger.info("No review findings and no summary; nothing to post.")
            return
        logger.info("No review items found, posting summary only")
        _post_single_review_comment(
            body=review_comment,
            github_token=github_token,
            github_repository=github_repository,
            pull_request_number=pull_request_number,
            git_commit_hash=git_commit_hash,
        )


# pylint: disable=too-many-positional-arguments,broad-exception-caught
@click.command()
@click.option(
    "--diff-file",
    type=click.STRING,
    default=None,
    required=False,
    help="Pull request diff path (required in CI mode)",
)
@click.option(
    "--diff-chunk-size",
    type=click.INT,
    required=False,
    default=500000,
    help="Pull request diff",
)
@click.option(
    "--model",
    type=click.STRING,
    required=False,
    default="gemini-2.5-flash",
    help="AI model name (e.g. gemini-2.5-flash, gemini-2.5-pro)",
)
@click.option(
    "--fallback-models",
    type=click.STRING,
    required=False,
    default="",
    help="Comma-separated models tried when the configured model is saturated (HTTP 5xx).",
)
@click.option(
    "--provider",
    type=click.Choice(
        ["gemini", "openai", "openrouter", "deepseek", "qwen", "kimi", "baichuan", "zhipu", "anthropic"],
        case_sensitive=False,
    ),
    required=False,
    default=None,
    help="LLM provider (gemini, openai, anthropic). Defaults to LLM_PROVIDER env var or 'gemini'.",
)
@click.option("--extra-prompt", type=click.STRING, required=False, default="", help="Extra prompt")
@click.option("--temperature", type=click.FLOAT, required=False, default=0.1, help="Temperature")
@click.option("--top-p", type=click.FLOAT, required=False, default=1.0, help="Top N")
@click.option(
    "--log-level",
    type=click.STRING,
    required=False,
    default="INFO",
    help="Log level",
)
@click.option(
    "--review-level",
    type=click.Choice(["TRIVIAL", "IMPORTANT", "CRITICAL"], case_sensitive=False),
    required=False,
    default=None,
    help="Minimum severity level to comment on",
)
@click.option(
    "--review-memory-path",
    type=click.STRING,
    required=False,
    default=None,
    help="Path to cross-PR review memory JSON file (Engram export format)",
)
@click.option(
    "--review-memory-enabled",
    type=click.BOOL,
    required=False,
    default=True,
    help="Enable cross-PR review memory via Engram",
)
@click.option(
    "--mode",
    type=click.Choice(["review", "learn"], case_sensitive=False),
    required=False,
    default="review",
    help="Operation mode: review (default) or learn (post-PR analysis)",
)
@click.option(
    "--min-confidence",
    type=click.FLOAT,
    required=False,
    default=0.5,
    help="Suppress findings reported below this confidence (0 disables the gate)",
)
@click.option(
    "--fail-on-unparseable/--no-fail-on-unparseable",
    default=True,
    help="Fail the run when the model produced no readable verdict",
)
@click.option(
    "--local",
    is_flag=True,
    default=False,
    help="Run in local mode (for pre-commit hooks)",
)
@click.argument("files", nargs=-1, type=click.Path(exists=True))
def main(
    diff_file: str | None,
    diff_chunk_size: int,
    model: str,
    provider: str | None,
    fallback_models: str,
    extra_prompt: str,
    temperature: float,
    top_p: float,
    log_level: str,
    review_level: str,
    review_memory_path: str | None,
    review_memory_enabled: bool,
    mode: str,
    min_confidence: float,
    fail_on_unparseable: bool,
    local: bool,
    files: tuple,
):
    """Run the code review CLI — local or CI mode."""
    logger.level(log_level)

    if local:
        os.environ["LOCAL"] = "1"

    check_required_env_vars()

    # Set up LLM client via provider abstraction
    client = get_llm_client(provider=provider)

    # Learn mode analyses closed PRs; it never reads the diff of the current one.
    if _run_learn_mode(mode, client, review_memory_path):
        return

    # Resolve diff from the appropriate source
    diff = _resolve_diff_source(local, files, diff_file)

    context = _collect_ci_context(diff, review_memory_enabled, review_memory_path)
    commit_hash = _resolve_commit_hash()

    # Request a code review
    review_conf: AiReviewConfig = {
        "diff": diff,
        "extra_prompt": extra_prompt,
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "fallback_models": fallback_models,
        "provider": provider,
        "prompt_chunk_size": diff_chunk_size,
        "comments_text": context.comments_text,
        "supplemental_context": context.supplemental_context,
        "review_memory_context": context.review_memory_context,
        "commit_hash": commit_hash,
    }
    health = ModelHealthStore.from_env()
    chunked_reviews, summarized_review = run_review(client, review_conf, health=health)
    logger.debug(f"Summarized review: {summarized_review}")
    logger.debug(f"Chunked reviews: {chunked_reviews}")

    outcome = summarize_parse_outcome(chunked_reviews)
    no_answer = not chunked_reviews
    min_severity = _resolve_min_severity(review_level, diff)
    filtered_items, dropped, repeated = _select_items(
        chunked_reviews=chunked_reviews,
        diff=diff,
        context=context,
        min_severity=min_severity,
        min_confidence=min_confidence,
    )

    if no_answer:
        # No model answered (quota, saturation, missing model): report it instead
        # of rendering a clean "no issues" review for a review that never ran.
        review_comment = format_unavailable_review(summarized_review, commit_hash)
    else:
        review_comment = format_review_comment(
            summarized_review=summarized_review,
            chunked_reviews=chunked_reviews,
            min_severity=min_severity,
            diff=diff,
            commit_hash=commit_hash,
            dropped=dropped,
            repeated=repeated,
            items=filtered_items,
        )
        review_comment = _append_parse_notice(review_comment, outcome)

    # Expose outputs to workflows
    write_github_output("review_result", review_comment)
    write_github_output("entire_prompt_body", get_review_prompt(extra_prompt=extra_prompt))
    # Signal to the composite action whether the model-health state changed and
    # is therefore worth saving into the cross-run cache.
    write_github_output("model_health_dirty", "true" if health.dirty else "false")

    if _should_fail_on_parse(outcome, fail_on_unparseable, no_answer=no_answer):
        detail = summarized_review if no_answer else ""
        _fail_on_unparseable(outcome, review_comment, context, commit_hash, detail=detail)

    if no_answer:
        # The review never ran: say so everywhere, never as a clean result.
        logger.error(summarized_review)
        if os.getenv("LOCAL") is not None:
            print(summarized_review)
            sys.exit(0)
        _dispatch_ci_output(
            filtered_items=[],
            review_comment=review_comment,
            github_token=context.github_token,
            github_repository=context.github_repo,
            pull_request_number=context.pr_number,
            git_commit_hash=context.commit_hash,
        )
        return

    if os.getenv("LOCAL") is not None:
        # Never returns: it prints the review and exits 0, or 1 on critical findings.
        _dispatch_local_output(filtered_items, summarized_review, min_severity)

    _dispatch_ci_output(
        filtered_items=filtered_items,
        review_comment=review_comment,
        github_token=context.github_token,
        github_repository=context.github_repo,
        pull_request_number=context.pr_number,
        git_commit_hash=context.commit_hash,
    )
    _store_pending_decisions(context, filtered_items)


@dataclass
class _CiContext:
    """Everything the CI path needs from the environment and past decisions."""

    github_token: str = ""
    github_repo: str = ""
    pr_number: int = 0
    commit_hash: str = ""
    comments_text: str = ""
    supplemental_context: str = ""
    review_memory_context: str = ""
    engram_enabled: bool = False
    engram_dir: str = ""


def _run_learn_mode(mode: str, client: LLMClient, review_memory_path: str | None) -> bool:
    """Run learn mode when requested; return True when the run is finished."""
    if mode != "learn":
        return False
    from code_reviewer.learner import _parse_pr_number  # pylint: disable=import-outside-toplevel
    from code_reviewer.learner import run as learner_run  # pylint: disable=import-outside-toplevel

    result = learner_run(
        github_token=os.getenv("GITHUB_TOKEN", ""),
        repo=os.getenv("GITHUB_REPOSITORY", ""),
        pr_number=_parse_pr_number(None),
        engram_dir=review_memory_path or os.getenv("ENGRAM_DIR") or ".engram",
        llm_client=client,
    )
    logger.info(f"Learn complete: {result}")
    return True


def _collect_ci_context(
    diff: str,
    review_memory_enabled: bool,
    review_memory_path: str | None,
) -> _CiContext:
    """Resolve CI env vars and any cross-PR review memory for this run."""
    engram_enabled = review_memory_enabled and (os.getenv("ENGRAM_ENABLED", "true").lower() not in ("false", "0", "no"))
    context = _CiContext(
        engram_enabled=engram_enabled,
        engram_dir=review_memory_path or os.getenv("ENGRAM_DIR") or "",
    )
    if os.getenv("LOCAL") is not None:
        return context

    (
        context.github_token,
        context.github_repo,
        context.pr_number,
        context.commit_hash,
        context.comments_text,
        context.supplemental_context,
    ) = _resolve_ci_env_vars()

    if context.engram_enabled and context.engram_dir:
        context.review_memory_context = _load_review_memory(context, diff)
    return context


def _load_review_memory(context: _CiContext, diff: str) -> str:
    """Load past review decisions from Engram, tolerating any failure."""
    try:
        from code_reviewer.review_memory import (  # pylint: disable=import-outside-toplevel
            build_context,
            ensure_engram,
            load_decisions,
            observation_count,
            query_similar,
        )

        ensure_engram(context.engram_dir)
        count_before = observation_count(context.engram_dir, context.github_repo)
        if count_before == 0:
            return ""
        decisions = load_decisions(context.engram_dir, context.github_repo, limit=30)
        similar = query_similar(context.engram_dir, context.github_repo, diff[:500], max_results=3) if diff else []
        memory_context = build_context(decisions, similar)
        if memory_context:
            logger.info(
                f"Loaded {count_before} past decisions "
                f"({len(similar)} similar via FTS) from Engram at {context.engram_dir}"
            )
        return memory_context
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(f"Engram review memory unavailable: {exc}")
        return ""


def _resolve_min_severity(review_level: str | None, diff: str) -> str:
    """Pick the severity threshold: CLI flag, env var, or auto by diff size."""
    if review_level:
        return review_level
    if os.getenv("REVIEW_LEVEL"):
        return os.getenv("REVIEW_LEVEL") or "IMPORTANT"

    diff_lines = diff.count("\n")
    if diff_lines < 50:
        logger.info(f"Diff is small ({diff_lines} lines), auto-set review_level=TRIVIAL")
        return "TRIVIAL"
    if diff_lines > 500:
        logger.info(f"Diff is large ({diff_lines} lines), auto-set review_level=CRITICAL")
        return "CRITICAL"
    return "IMPORTANT"


def _parse_all_items(chunked_reviews: list[str]) -> list[dict]:
    """Parse review items out of every chunk."""
    all_review_items: list[dict] = []
    for chunk_text in chunked_reviews:
        all_review_items.extend(parse_review_response(chunk_text))
    return all_review_items


def _resolve_commit_hash() -> str:
    """Commit the run covers: the CI hash, or HEAD when running locally."""
    env_hash = os.getenv("GIT_COMMIT_HASH", "").strip()
    if env_hash:
        return env_hash
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.debug(f"Could not resolve the local HEAD commit: {exc}")
        return ""
    return result.stdout.strip()


def _resolve_repo_root() -> str:
    """Repository root of the checkout, so source lookups survive a subdirectory cwd."""
    try:
        result = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.debug(f"Could not resolve the repository root: {exc}")
        return os.getcwd()
    return result.stdout.strip() or os.getcwd()


def _posted_fingerprints(context: _CiContext) -> set[str]:
    """Fingerprints already on the pull request; empty when unavailable."""
    if os.getenv("LOCAL") is not None or not (context.github_token and context.github_repo):
        return set()
    return get_posted_finding_fingerprints(context.github_token, context.github_repo, context.pr_number)


def _select_items(
    chunked_reviews: list[str],
    diff: str,
    context: _CiContext,
    min_severity: str,
    min_confidence: float,
) -> tuple[list[dict], dict[str, int], int]:
    """Parse, verify, gate, filter, then de-duplicate the model's findings.

    De-duplication runs last so an ineligible copy of a claim (below the
    confidence gate or below the severity threshold) cannot suppress an
    eligible copy of the same claim (S8).

    Returns:
        ``(items, dropped_counts, repeated_count)`` for the reviewer-facing summary.
    """
    items = _parse_all_items(chunked_reviews)
    verification = verify_findings(items, build_diff_index(diff), repo_root=_resolve_repo_root())
    confident = filter_by_min_confidence(verification.kept, min_confidence)
    eligible = filter_by_severity(confident, min_severity)
    fresh, repeated = select_new_findings(eligible, _posted_fingerprints(context))
    if repeated:
        logger.info(f"Suppressed {len(repeated)} finding(s) already posted on this pull request")
    return fresh, verification.drop_counts(), len(repeated)


def _should_fail_on_parse(outcome: ParseOutcome, fail_on_unparseable: bool, *, no_answer: bool = False) -> bool:
    """Whether an unreadable or empty model answer must fail the run (S7)."""
    return bool(fail_on_unparseable and (outcome.failed or no_answer))


def _append_parse_notice(comment: str, outcome: ParseOutcome) -> str:
    """State a partially unreadable run in the posted review."""
    if not outcome.unreadable or outcome.failed:
        return comment
    notice = outcome.notice()
    return f"{comment}\n\n---\n\n{notice}" if comment.strip() else notice


def _fail_on_unparseable(
    outcome: ParseOutcome,
    review_comment: str,
    context: _CiContext,
    commit_hash: str,
    *,
    detail: str = "",
) -> None:
    """Report the missing verdict, post the notice when possible, and fail."""
    reason = detail or outcome.notice()
    logger.error(f"The model produced no readable verdict for {commit_hash or 'this run'}: {reason}")
    if os.getenv("LOCAL") is not None:
        print(detail or UNPARSED_SUMMARY)
    elif context.github_token:
        try:
            _dispatch_ci_output(
                filtered_items=[],
                review_comment=review_comment,
                github_token=context.github_token,
                github_repository=context.github_repo,
                pull_request_number=context.pr_number,
                git_commit_hash=context.commit_hash,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning(f"Could not post the unparseable-review notice: {exc}")
    sys.exit(1)


def _store_pending_decisions(context: _CiContext, filtered_items: list[dict]) -> None:
    """Persist emitted suggestions as pending decisions, tolerating failures."""
    if not (context.engram_enabled and context.engram_dir and filtered_items):
        return
    try:
        from code_reviewer.review_memory import store_decisions_batch  # pylint: disable=import-outside-toplevel

        pending = [
            {
                "suggestion": item.get("comment", ""),
                "file_pattern": item.get("file", "*"),
                "decision": "suggested",
                "reason": "",
            }
            for item in filtered_items
        ]
        stored = store_decisions_batch(context.engram_dir, context.github_repo, context.pr_number, pending)
        logger.info(f"Stored {stored} suggested decisions in Engram")
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(f"Failed to store decisions in Engram: {exc}")


if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    main()
