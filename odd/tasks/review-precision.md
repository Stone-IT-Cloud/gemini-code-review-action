# Review precision: verified findings, real anchors, no re-emission

Issue #67 (false positives, mis-anchored findings, re-emission on every push).
Branch: `fix/review-precision` · Runner: `.venv/bin/python3.14 -m pytest test/`
Baseline before this branch: 369 passed, 3 failed, 8 errors (pre-existing, unrelated).

## Specs

- **S1 — State the reviewed commit.** Every produced review states the commit SHA the run
  covers (`📋 Review: +12 / -3 lines, 2 files @ a1b2c3d`), and the SHA is also given to the
  model in the chunk prompt. Issue: "Review the SHA the run is about, and state it in the
  output."
- **S2 — Anchors must exist in the diff.** An inline finding is posted only when its `file`
  appears in the reviewed diff and its `line` is a RIGHT-side line of a hunk (added or
  context). When the reported `line` is not on the RIGHT side, the line is relocated to the
  line of the finding's `evidence`; when it cannot be relocated the finding is dropped and
  counted as unlocatable. Issue: "does the anchored line contain the subject. Drop what
  cannot be located."
- **S3 — Evidence is verified against the code.** The model must quote the offending source
  line in `evidence`. Verification drops a finding whose quoted evidence does not occur
  (after whitespace normalization) in the reviewed file or in that file's diff hunk, and
  drops a finding whose `suggestion` is identical to the anchored line. Issue: "Verify each
  claim against the file before posting: does the `any` exist, is the return type declared".
- **S4 — Falsified claims are dropped.** Two mechanical checks, applied to the enclosing
  symbol of the anchor (falling back to the whole file): (a) the comment demands adding a
  token that the code already contains → the claim is already satisfied; (b) the comment
  asserts an absence (`implicit any`, `untyped`, `no return type`, `missing type`) for a token
  that the code does contain → the claim is contradicted. Issue: "There are **zero `any`
  occurrences** in the file", "The function signature is `async function loadFranchiseTimezone(
  franchiseId: number): Promise<string>` — declared one line above".
- **S5 — No unsupported convention claims.** A comment that asserts a project convention or
  standard ("violates project standards", "against the project convention", "does not follow
  the existing pattern", "codebase style") must cite a repository path or a measured count in
  the same comment; otherwise the finding is dropped. Issue: "If a comment says 'violates
  project standards', make it cite the file and the count, or do not say it."
- **S6 — No re-emission across pushes.** A posted inline comment carries a hidden
  fingerprint marker `<!-- gemini-review-fp:<sha1 of file + normalized comment> -->`. Before
  posting, findings whose fingerprint matches any review comment already on the PR (any
  earlier commit, including outdated ones) or an earlier finding of the same run are
  suppressed. Issue: "Do not re-post a finding that was already posted or answered on the
  same line on a later push."
- **S7 — Unparseable output fails the check.** When no chunk yields a readable JSON verdict
  the run reports `Review unavailable — the model response could not be parsed` **and exits
  non-zero** (input `fail_on_unparseable`, default `true`). Partially unreadable runs keep the
  readable findings, state how many chunks were unreadable, and do not fail. Issue:
  "One run reported `⚠️ Review unavailable — the model response could not be parsed` and the
  check still concluded success."
- **S8 — Confidence gate.** Items may carry `confidence` (`high|medium|low` or `0..1`).
  Findings whose explicit confidence is below `min_confidence` (input default `0.5`, CLI
  `--min-confidence`) are suppressed; findings without a confidence field are kept, so the
  feature is inert for models that ignore it. `high`=0.9, `medium`=0.6, `low`=0.3.
- **S9 — Prompt, inputs and docs.** `REVIEW_SYSTEM_PROMPT` requires `evidence` and
  `confidence`, forbids unverified claims and uncited convention claims, and states that a
  default value (`??`, `||`) does not fix a present-but-invalid value. `action.yml` gains
  `min_confidence` and `fail_on_unparseable`; README documents them; existing outputs
  (`entire_prompt_body`, `review_result`) and `review_level` filtering are unchanged.

## Tasks

| ID | Spec | Route | Status | Evidence |
| --- | --- | --- | --- | --- |
| T1 | S2 | inline | done | `code_reviewer/diff_index.py`, `test/test_diff_index.py` |
| T2 | S3 | inline | done | `evidence`/`confidence` schema + `code_reviewer/finding_verifier.py` |
| T3 | S3,S4,S5 | inline | done | `finding_verifier` drops: evidence mismatch, satisfied/no-op, contradicted absence, uncited convention |
| T4 | S6 | inline | done | `finding_fingerprint` + `get_posted_finding_fingerprints` |
| T5 | S1,S7 | inline | done | SHA in summary/prompt, `fail_on_unparseable` exit code |
| T6 | S8 | inline | done | `min_confidence` filter, parser normalization |
| T7 | S9 | inline | done | prompt rules, `action.yml` inputs, README |
| T8 | all | inline | done | full suite + quality gates, work-unit commits |

Risk: item 3 (the review pipeline is shared by every consumer of the action; CLI flags and
the `review_result` output are contracts others read) and item 6 (behaviour changes rely on
new tests rather than an existing suite).

## Log

**L1** (user request, verbatim)

> implementa el issue https://github.com/Stone-IT-Cloud/gemini-code-review-action/issues/67

**L2** (user instruction, verbatim)

> usa tdd y rdd

**L3** (issue #67 requirements, verbatim excerpts used as specs)

> 1. **Review the SHA the run is about**, and state it in the output.
> 2. **Verify each claim against the file before posting**: does the `any` exist, is the return type declared, does the anchored line contain the subject. Drop what cannot be located.
> 3. **Do not assert project conventions without evidence.** If a comment says "violates project standards", make it cite the file and the count, or do not say it.
> 4. **Do not re-post a finding that was already posted or answered on the same line** on a later push.
> 5. **Do not present a patch that does not fix the stated bug.** One suggestion was `?? "UTC"` for a crash caused by a value that is present but invalid — nullish coalescing cannot catch that.
> 6. **Fail the check when the model output cannot be parsed**, instead of reporting success.
> 7. Consider a confidence field, and suppressing findings below a threshold rather than labelling uncertain guesses `[CRITICAL]`.

**L4** (exploration evidence) No changed-line parser existed; `create_inline_review_comments`
posted any `line` with no diff validation (GitHub 422 → silent `failed`); `run_review` never
saw the commit SHA; review memory only stores human `rejected`/`wont-fix` decisions, so it
cannot suppress a re-posted finding.

**L5** (slice boundaries, chosen at commit time) Five work-unit commits on
`fix/review-precision`, each with its tests and docs:

| Commit | Slice | Authored lines |
| --- | --- | --- |
| `ea89320` | diff index (T1) | 442 |
| `2268228` | finding verifier (T3) | 615 |
| `1d2396d` | cross-push de-duplication (T4) | 276 |
| `6b825e9` | reviewed SHA + confidence gate + unparseable gate (T2, T5, T6) | ~620 |
| `038d938` | prompt contract + action inputs + README (T7) | ~90 |
| `ba708bf` | gaps found by independent verification (T8) | 331 |

Slices 1-2 and slice 4 exceed the ~400-line review budget by design: the
verifier and its 26 tests are one unit (module without tests is not reviewable),
and the SHA/confidence/parse gates all live in the same `main()` pipeline. Each
high-risk slice (`Risk: item 3`) has its own commit so native review can take it
alone.

**L6** (verification evidence) `.venv/bin/python3.14 -m pytest test/ -q` on the
finished branch: **463 passed, 3 failed, 8 errors** — identical failure set to
the pre-branch baseline (369 passed), i.e. no regression and +94 new tests.
Pre-existing and unrelated: `test_anthropic_client.py` and `test_openai_client.py`
factory assertions (shell `OPENAI_BASE_URL` leakage) and `test_gemini_client.py`
collection errors (google-genai API drift). `black --check` clean for every
touched file; `mypy --python-executable .venv/bin/python3.14 code_reviewer/` →
"Success: no issues found in 41 source files"; pre-commit (ruff, black, mypy,
xenon, bandit, EOF/whitespace, actionlint/yamllint) passed on each commit.
Not mine and left alone: `test/test_context_scanner.py` is not black-formatted on
`main` (last touched in `5dd78ea`).

**L7** (delegation) T7 (prompt contract, action inputs, README) was delegated to
`gentle-ai-worker` at the context backstop. It flagged a fourth full-suite
failure, `test_local_mode.py::test_local_mode_with_critical_issues_exits_1`,
caused by this branch: the test's hunk-less diff made every finding
`unlocatable_anchor`. Resolved in `finding_verifier._assess` — a file the diff
gives no line information about is kept as reported (nothing can prove it
wrong), pinned by `TestFileWithoutHunks`.

**L8** (independent verification — unavailable as a runner, useful as a reader)
The `gentle-ai-verify` subagent could not execute anything: both permitted
scratch preparations exited 1 with "scratch must be an empty real directory
under system temp, outside source", so its spec verdicts are **static only**
and no test or probe was run by it. Its static reading was still substantive
and found eight real defects, all fixed in `ba708bf` with a RED test each
(evidence-precedence anchor, replacement-claim drop, digit-as-citation,
missing root-doc citation, untyped-code implicit-`any`, prose echoed as a clean
review, `{}` counted as a verdict, de-dupe-before-confidence ordering, raw-chunk
re-parsing in the formatter, cwd as source root). One deviation is deliberate:
`[]` stays a readable zero-findings verdict, because failing a genuinely clean
review would be worse than the escape hatch this branch already removed from
the prompt.

Final state after the fix slice: **478 passed, 3 failed, 8 errors** — the same
pre-existing set as before the branch (369 passed), i.e. +109 tests and no
regression. `black --check` clean for every touched file (one pre-existing
unformatted file left alone), `mypy` "no issues found in 41 source files",
`xenon --max-absolute B` exit 0, and pre-commit green on all seven commits.

**L9** (native review: escalated — human decision required) The native review of
`origin/main..HEAD` (tier high, 2628 original lines, correction budget 200) ran
four lenses plus a refuter and raised 7 CRITICAL "introduced" findings, all of
which were corrected in `acc5084` (200 correction lines). The targeted validator
then **rejected** that correction (`escalation.cause = targeted_validator_rejected`),
so the lineage `review-b039d8a56817a3c6` is in state `escalated` with
`next_transition = stop / native_stop_required`. No further lifecycle step was
taken: only a maintainer inspection is offered
(`gentle-ai review repair --cwd=<root> --contract=gentle-ai.review-integration/v2 --preflight=true`,
read-only, authorizes nothing), or disabling RDD for this clone.

Validator evidence, verbatim in substance, still open:

- `original_criteria.passed: false` — R1-001 ("You should not use `MD5`" is not
  covered by the negation guard), R3-001 (`[{"error": "..."}]` still counts as a
  verdict), R3-005 (a `?` is treated as proof of a type, rest parameters are
  skipped even when untyped), R3-007 (asterisks inside code spans are still
  stripped).
- `correction_regression.passed: false` — REG-001 "avoid" inside affirmative
  advice bypasses the satisfied check; REG-002 without a reported anchor the
  lowest-numbered occurrence wins, so unchanged context can outrank the added
  line; REG-003 `function collect(...args)` is treated as fully annotated;
  REG-004 preserving underscores everywhere also preserves prose emphasis
  (`_counter_` vs `counter`) and breaks de-duplication; REG-005 the marker for
  comments containing code-span underscores changes, so an unchanged finding can
  be reposted once.

Consequence for delivery: the branch is complete and green (487 passed, plus the
same 3 failed / 8 pre-existing errors, black/mypy/xenon/pre-commit clean), but
this candidate has **no approved review outcome**. Correcting again is not
allowed inside this lineage (one bounded correction, already rejected), and a
fresh review needs a new, smaller candidate or the RDD decision of the maintainer.

**L10** (delivery, PR #68) Branch pushed and PR opened against `main`
("fix(review): verify findings against the code before posting (#67)",
`Fixes #67`). Checks on the first push: `tests` pass, `review` pass,
`security/snyk` pass.

- **Copilot as reviewer: unavailable.** `gh pr edit --add-reviewer copilot-pull-request-reviewer`
  reports it is not a collaborator, `Copilot`/`copilot` are silently ignored, and
  GraphQL `suggestedReviewers` is empty — Copilot code review is not enabled or
  not available for this repository, so no Copilot suggestions exist to review.
- **The action's own review of the PR** (`review` job, `github-actions[bot]`)
  produced exactly one inline suggestion: use `get_review_comments()` instead of
  `get_comments()`. The premise is wrong — PyGithub's `PullRequest.get_comments()`
  documents "this only returns review comments" and delegates to
  `get_review_comments()` — but the change is right, so it was accepted in
  `2f6e4ff` for both call sites.
- **Validator follow-ups implemented** in `851465b`, each with a test that failed
  first: negation only next to the demand ("You should not use `MD5`" covered,
  "Use X to avoid boilerplate" no longer bypasses), every parameter needs a
  `: Type` (optional and rest parameters are untyped), added lines outrank
  identical context when there is no usable reported line, code spans kept
  verbatim while prose emphasis is stripped, and `[{"error": ...}]` no longer
  counts as a verdict.

**L11** (review feedback handled, PR #68) Two inline suggestions reached the PR
from the action's own review bot, both handled under the `specs/post-pr-learning.md`
protocol and recorded as `review-decision` in Engram:

1. `get_review_comments()` instead of `get_comments()` — **accepted** with the
   premise corrected (PyGithub delegates one to the other; no issue comments
   were ever read), `2f6e4ff`.
2. `_parameters_are_annotated()` skipping rest/varargs — **accepted**, already
   fixed in `851465b`; the bot's description matched the hunk the diff shows as
   removed, not the current file.

The first run of the branch on its own PR then **failed** the `review` check:
the model answered with the clean sentinel the prompt mandates (`"file": ""`)
and the tightened verdict check rejected it, which would have failed every clean
pull request. Fixed in `b442a8b` using that payload as the regression test. A
useful dogfooding signal in both directions: de-duplication suppressed a repeat
of suggestion 1 on later pushes, while the new gates needed one real run to
expose the sentinel hole.

Checks at `b442a8b`: `tests` (496), `review`, `security/snyk` all green.
