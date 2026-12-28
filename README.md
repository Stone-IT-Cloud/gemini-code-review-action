# AI Code Review Action

GitHub Action that uses AI (Gemini, OpenRouter, OpenAI, Anthropic, DeepSeek, etc.) to automatically review Pull Requests.

If the diff exceeds the model's context window, the Action splits it into chunks and requests feedback per chunk, then produces a final summary and posts a single PR review. The Action also reads existing PR discussion (general comments, inline review comments, and past review summaries) and feeds them to the AI as context so the review considers prior feedback.

## Pre-requisites

- Set a repository secret with your preferred provider's API key (see [Provider Configuration](#provider-configuration) below).
- The workflow should grant `contents: read` and `pull-requests: write` permissions (see example below).

## Inputs

- `llm_provider` (optional): LLM provider (`gemini`, `openai`, `anthropic`). Defaults to `gemini`.
- `gemini_api_key` (optional, required when provider=gemini): Gemini API key.
- `openai_api_key` (optional, required when provider=openai): API key for OpenAI/OpenRouter/DeepSeek/etc.
- `anthropic_api_key` (optional, required when provider=anthropic): Anthropic API key.
- `openai_base_url` (optional): Base URL for OpenAI-compatible APIs. Defaults to `https://openrouter.ai/api/v1`.
- `github_token` (required): GitHub token. Use the default `${{ secrets.GITHUB_TOKEN }}`.
- `dockerhub_username` (optional): Docker Hub username to authenticate pulls during the action image build (helps avoid Docker Hub rate limits).
- `dockerhub_token` (optional): Docker Hub access token/password (secret recommended).
- `github_repository` (required): Target repository (defaults to `${{ github.repository }}`).
- `github_pull_request_number` (required): PR number (defaults to `${{ github.event.pull_request.number }}`).
- `git_commit_hash` (required): PR head SHA (defaults to `${{ github.event.pull_request.head.sha }}`).
- `model` (required): AI model name (e.g., `gemini-2.5-flash`, `openai/gpt-4o`, `anthropic/claude-sonnet-4`, `deepseek/deepseek-chat`).
- `fallback_models` (optional): Comma-separated models tried when the primary fails irrecoverably (HTTP 5xx, quota exhausted, model not found) or answers without a readable review verdict. Empty means the provider default: for Gemini `gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite`; other providers get no automatic fallback.
- `model_health_ttl_seconds` (optional): How long a model flagged as saturated, out of quota or missing (404) is skipped by later runs (defaults to `3600`).
- `extra_prompt` (optional): Additional system guidance to steer the review.
- `temperature` (optional): Sampling temperature.
- `top_p` (optional): Nucleus sampling.
- `pull_request_diff_file` (required): Path to the PR diff file to review.
- `pull_request_chunk_size` (optional): Maximum characters per request when the diff exceeds the model's context budget. A diff that fits the budget is reviewed in a single request regardless of this value.
- `log_level` (optional): Logging level (e.g., `INFO`, `DEBUG`).
- `review_level` (optional): Minimum severity level to post comments (defaults to `IMPORTANT`).
  - `TRIVIAL`: Include all comments (style issues, formatting, minor refactoring, etc.)
  - `IMPORTANT`: Include important and critical issues (logic errors, bugs, performance issues)
  - `CRITICAL`: Only include critical issues (security vulnerabilities, crashes, data loss risks)
- `min_confidence` (optional): Suppress findings whose reported `confidence` is below this value, between `0` and `1` (defaults to `0.5`). `0` disables the gate; findings with no confidence field are always kept.
- `fail_on_unparseable` (optional): Fail the check when the model produced no readable verdict (defaults to `true`). Set to `false` to only report `Review unavailable` and conclude success.

### Environment Variables for Quota Management

The following optional environment variables can be set to configure quota tracking and fail-fast behavior:

- `GEMINI_FAIL_FAST_ON_NO_QUOTA` (default: `1`): legacy Gemini client knob (used by the deprecated `code_reviewer/gemini_client.py` path). The review pipeline is governed by `LLM_FAIL_FAST_ON_DAILY_QUOTA` below.
- `GEMINI_QUOTA_RPM` (optional): Your Gemini API requests-per-minute quota limit. When provided, the action logs estimated remaining RPM after each request.
- `GEMINI_QUOTA_TPM` (optional): Your Gemini API tokens-per-minute quota limit. When provided, the action logs estimated remaining TPM after each request.
- `GEMINI_QUOTA_RPD` (optional): Your Gemini API requests-per-day quota limit. When provided, the action logs estimated remaining RPD after each request.

**Example with quota tracking:**
```yaml
env:
  GEMINI_FAIL_FAST_ON_NO_QUOTA: "1"
  GEMINI_QUOTA_RPM: "60"
  GEMINI_QUOTA_TPM: "32000"
  GEMINI_QUOTA_RPD: "1500"
```

## Model fallback and saturation handling

Providers answer `503 UNAVAILABLE` ("this model is currently experiencing high demand") when the serving pool of **that specific model** is saturated. It is not a quota problem, and it can last from seconds to hours, so retrying the same model forever is a losing strategy.

The action handles it in four layers, for every provider:

1. **Bounded retries.** Each model gets `LLM_MAX_ATTEMPTS` attempts (default `3`) with exponential backoff plus jitter (`LLM_INITIAL_BACKOFF_SECONDS`, default `2`; `LLM_MAX_BACKOFF_SECONDS`, default `20`).
2. **Model fallback.** When a model exhausts its retries on 5xx, is out of quota, is no longer served (404), or returns an answer that carries no readable review verdict, the next model in the chain is used: `model` first, then `fallback_models` (which replaces the provider defaults when given), otherwise the provider default chain. A model that answers with a readable verdict stays selected for the rest of the run.
3. **One-hour saturation flag.** The saturated, out-of-quota or missing model is flagged for `model_health_ttl_seconds` (default `3600`) so later chunks and later runs skip it instead of burning the retry budget again. The flag is a hint, not a hard stop: when every model in the chain is flagged, the whole chain is tried again with a warning.
4. **Quota exhaustion.** A `429` that reports an exhausted *daily* quota cannot recover inside the run, so the model is tried once, flagged, and skipped in favour of the next model. Detection uses the provider's own evidence — a per-day quota id in a Gemini `QuotaFailure`, the OpenAI-compatible `insufficient_quota` code, or an unambiguous daily-exhaustion phrasing — read from both the exception and the HTTP response body. A plain rate limit (`429` with none of that evidence, including a per-minute quota id that reports the same "exceeded your current quota" wording) is retried with backoff and never flags the model. Setting `LLM_FAIL_FAST_ON_DAILY_QUOTA=0` makes the action spend the full retry budget on the exhausted model before switching; the default is `1`, one try then switch.

Requests rejected with a non-retryable status (invalid key, malformed request) are not retried and do not flag anything: only an actual 5xx, a model no longer served (404) or an exhausted quota flags a model.

An answer without a readable verdict (for example Gemini reasoning text) counts as a failed attempt but does not flag the model as saturated. If every model in the chain fails that way, the run is still reported as unparseable (`fail_on_unparseable`). Gemini thinking parts are excluded from the parsed answer, and Gemini requests use enough `max_output_tokens` for both thoughts and the JSON verdict.

```yaml
with:
  llm_provider: gemini
  model: gemini-3.8-flash
  fallback_models: gemini-3.6-flash,gemini-3.5-flash-lite
```

**How the flag is shared between runs.** The composite action stores the state directory with `actions/cache` (`restore-keys: llm-model-health-`) and only saves it when the state changed. This needs no extra permissions or secrets, but GitHub scopes a cache written by a `pull_request` run to that PR's merge ref, so **other pull requests cannot restore it**: only re-runs of the same PR, plus runs on the default branch.

### Model chain environment variables

- `LLM_MODEL_CHAIN`: full comma-separated chain, overriding `model` and `fallback_models`. The composite action forwards it from the workflow `env`.
- `LLM_FAIL_FAST_ON_DAILY_QUOTA` (default `1`): `1` skips an out-of-quota model after one try and switches; `0` retries it first.
- `LLM_MAX_ATTEMPTS` (default `3`): attempts per model before switching.
- `LLM_INITIAL_BACKOFF_SECONDS` / `LLM_MAX_BACKOFF_SECONDS` (defaults `2` / `20`). Both, like `LLM_MAX_ATTEMPTS`, can be set on the job `env` and read directly inside the container.
- `LLM_MODEL_HEALTH_FILE` / `LLM_MODEL_HEALTH_TTL_SECONDS`: state location and flag lifetime (the action sets these for you).

## Provider Configuration

The action supports multiple LLM providers. Set the `llm_provider` input (or `LLM_PROVIDER` env var) to choose one.

### Gemini (default)

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: gemini
    gemini_api_key: ${{ secrets.GEMINI_API_KEY }}
    model: gemini-2.5-flash
```

### OpenAI (default for openai provider)

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: openai
    openai_api_key: ${{ secrets.OPENAI_API_KEY }}
    model: gpt-4o
```

### OpenRouter (any model from 300+ providers)

[OpenRouter](https://openrouter.ai) gives you access to 300+ models (OpenAI, Anthropic, Google, Meta, Mistral, DeepSeek, Qwen, etc.) through a single API. Use `llm_provider: openrouter` (no need to set `openai_base_url`).

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: openrouter
    openai_api_key: ${{ secrets.OPENROUTER_API_KEY }}
    model: openai/gpt-4o          # Any OpenRouter model slug
```

To use any model from OpenRouter, just change the `model` parameter to the [model slug](https://openrouter.ai/models) you want:

| Model | Slug |
|-------|------|
| GPT-4o | `openai/gpt-4o` |
| Claude Sonnet 4 | `anthropic/claude-sonnet-4` |
| Gemini 2.5 Flash | `google/gemini-2.5-flash` |
| DeepSeek V3 | `deepseek/deepseek-chat` |
| Llama 3.1 405B | `meta-llama/llama-3.1-405b` |
| Mistral Large | `mistral/mistral-large` |
| Qwen Turbo | `qwen/qwen-turbo` |

### OpenAI Direct

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: openai
    openai_api_key: ${{ secrets.OPENAI_API_KEY }}
    model: gpt-4o
    openai_base_url: https://api.openai.com/v1
```

### DeepSeek (via dedicated deepseek provider)

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: deepseek
    deepseek_api_key: ${{ secrets.DEEPSEEK_API_KEY }}
    model: deepseek-chat
```

Or via the generic `openai` provider (any OpenAI-compatible API):

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: openai
    openai_api_key: ${{ secrets.DEEPSEEK_API_KEY }}
    model: deepseek-chat
    openai_base_url: https://api.deepseek.com/v1
```

### Qwen (Alibaba Cloud)

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: qwen
    qwen_api_key: ${{ secrets.QWEN_API_KEY }}
    model: qwen-plus
```

### Kimi (Moonshot AI)

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: kimi
    kimi_api_key: ${{ secrets.KIMI_API_KEY }}
    model: moonshot-v1-128k
```

### Baichuan AI

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: baichuan
    baichuan_api_key: ${{ secrets.BAICHUAN_API_KEY }}
    model: Baichuan4
```

### Zhipu AI (GLM)

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: zhipu
    zhipu_api_key: ${{ secrets.ZHIPU_API_KEY }}
    model: glm-4-plus
```

## Features
- Splits large diffs and aggregates per-chunk analysis.
- Summarizes into a single review comment posted to the PR.
- Reads existing PR comments and reviews using PyGithub and injects them into the AI context so prior feedback is respected.
- Configurable prompt, model, and chunk size.
- **Severity-based filtering** to reduce noise from trivial suggestions (see [Severity Filtering](#severity-filtering)).
- **Verified findings** instead of guesses: every item must quote the offending source line in `evidence`, and a finding is posted only when its file is in the diff, its anchor is a changed line, and the quoted line really occurs in the file (see [Review precision](#review-precision)).
- **No re-emission across pushes**: each posted comment carries a hidden fingerprint, so a finding already posted on the pull request (even on an earlier commit) is skipped instead of repeated.
- **Loud on unreadable output**: when no chunk yields a readable verdict the check fails instead of reporting success.
- **Silent when clean**: if the review finds nothing to correct, no comment is posted and `review_result` is empty. The model is explicitly forbidden from emitting praise or summary items.
- **Always formatted**: review findings are rendered as readable items. If the model returns malformed or truncated JSON, the intact items are recovered; if nothing can be recovered, the comment says so instead of dumping the raw payload.
- **Cross-PR review memory**: Remembers past review decisions using Engram's native chunk format (``.engram/chunks/*.jsonl.gz``). The ``.engram/`` directory is cached via GitHub Actions cache, so the action won't repeat suggestions that were already rejected in previous PRs. The same cache can be imported locally with ``engram sync --import`` from the cloned repo.

  **Usage with GitHub Actions cache:**

  ```yaml
  - name: Restore Engram review memory
    id: engram-cache
    uses: actions/cache@v4
    with:
      path: .engram
      key: engram-${{ github.repository }}

  - uses: ./
    name: "Code Review by Gemini AI"
    with:
      gemini_api_key: ${{ secrets.GEMINI_API_KEY }}
      github_token: ${{ secrets.GITHUB_TOKEN }}
      review_memory_path: .engram
      # ... other inputs

  - name: Save Engram review memory
    if: always() && steps.engram-cache.outputs.cache-hit != 'true'
    uses: actions/cache@v4
    with:
      path: .engram
      key: engram-${{ github.repository }}
  ```

As you might know, a model of Gemini has limitation of the maximum number of input tokens.
When the diff exceeds the model's context budget it is split into chunks; a diff that fits is sent as a
single request and `pull_request_chunk_size` does not apply. When the split happens, the chunk size can
be tuned to the model in use.

## Severity Filtering

To reduce review noise, the action classifies comments by severity and allows you to filter which ones get posted. This is useful for focusing on important issues while avoiding trivial style suggestions.

### Severity Levels

- **TRIVIAL**: Style issues, formatting, minor refactoring, missing docstrings
- **IMPORTANT**: Logic errors, potential bugs, performance inefficiencies (e.g., O(n²)), bad practices
- **CRITICAL**: Security vulnerabilities (SQLi, XSS), potential crashes, breaking changes, data loss risks

### Configuration

**In GitHub Actions workflows:**

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@1.1.4
  with:
    review_level: IMPORTANT  # Default: filters out TRIVIAL comments
    # Other parameters...
```

**When running locally:**

```bash
# Option 1: Use CLI parameter
python -m code_reviewer.main \
    --diff-file=/tmp/my-changes.diff \
    --review-level=CRITICAL

# Option 2: Use environment variable
export REVIEW_LEVEL=CRITICAL
python -m code_reviewer.main --diff-file=/tmp/my-changes.diff
```

**Behavior:**
- `review_level: TRIVIAL` → Posts all comments (including style suggestions)
- `review_level: IMPORTANT` (default) → Posts IMPORTANT + CRITICAL only
- `review_level: CRITICAL` → Posts only CRITICAL security/stability issues

Comments that don't meet the threshold are logged but not posted to the PR.

## Review precision

The review is verified before anything is posted, so a confident-looking comment cannot invent code that is not there.

- **State the reviewed commit.** The review header names the commit the run covers, for example `📋 Review: +12 / -3 lines, 2 files @ a1b2c3d`.
- **Anchors must exist in the diff.** An inline comment is posted only when its file is part of the reviewed diff and its line is a new (RIGHT-side) line. A line that cannot be located is relocated to the line of its `evidence`, or dropped and counted.
- **Evidence is verified.** The model must copy the offending source line verbatim into `evidence`. A finding whose quoted line does not occur in the file, whose claim the code already satisfies, that contradicts the code, that asserts an uncited project convention, or whose `suggestion` equals the anchored line is dropped and counted in the review summary.
- **No repeated findings.** Posted comments carry a hidden `<!-- gemini-review-fp:… -->` marker; a finding whose fingerprint is already on the pull request or earlier in the same run is suppressed.
- **Confidence gate.** Items may carry a `confidence` of `high` (`0.9`), `medium` (`0.6`), `low` (`0.3`) or a number `0..1`. Findings below `min_confidence` are suppressed; findings without a confidence field are kept, so the gate stays inert for models that ignore it.
- **Unparseable output fails the check.** Nothing readable means `⚠️ Review unavailable — the model response could not be parsed` and a non-zero exit. A partially readable run keeps the findings it recovered, states how many chunks were unreadable, and does not fail.

| Input | Default | Effect |
|-------|---------|--------|
| `min_confidence` | `0.5` | Suppress findings whose confidence is below the threshold; `0` disables the gate. |
| `fail_on_unparseable` | `true` | Exit non-zero when no chunk yields a readable verdict. |

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    min_confidence: "0.6"
    fail_on_unparseable: "true"
```

When running locally, the same controls are the CLI flags `--min-confidence` and `--fail-on-unparseable` / `--no-fail-on-unparseable`.

## Example usage
The workflow below writes the PR diff to a file and passes its path to the Action. The Action will also fetch PR comments automatically via the provided `github_token` and include them in the review context.

As a result, a single consolidated review is posted to the PR.
![An example comment of the code review](./docs/images/example.png)

```yaml
name: "Code Review by Gemini AI"

on:
  pull_request:

# This configuration limits concurrency per pull request, allowing different PRs in the same repository to run in parallel.
concurrency:
  group: gemini-review-${{ github.repository }}-${{ github.event.pull_request.number }}
  cancel-in-progress: true
env:
  GEMINI_MODEL: "gemini-2.5-flash"

jobs:
  review:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pull-requests: write
    env:
      PR_DIFF_PATH: pull-request.diff
      # Optional: Configure quota tracking and fail-fast behavior
      GEMINI_FAIL_FAST_ON_NO_QUOTA: "1"
      GEMINI_QUOTA_RPM: "60"
      GEMINI_QUOTA_TPM: "32000"
      GEMINI_QUOTA_RPD: "1500"
    steps:
      - uses: actions/checkout@v4
      - name: "Get diff of the pull request"
        id: get_diff
        shell: bash
        env:
          PULL_REQUEST_HEAD_REF: "${{ github.event.pull_request.head.ref }}"
          PULL_REQUEST_BASE_REF: "${{ github.event.pull_request.base.ref }}"
        run: |-
          git fetch origin "${{ env.PULL_REQUEST_HEAD_REF }}"
          git fetch origin "${{ env.PULL_REQUEST_BASE_REF }}"
          git checkout "${{ env.PULL_REQUEST_HEAD_REF }}"
          git diff "origin/${{ env.PULL_REQUEST_BASE_REF }}" > "${{ env.PR_DIFF_PATH }}"
      - uses: Stone-IT-Cloud/gemini-code-review-action@1.1.4
        name: "Code Review by Gemini AI"
        id: review
        with:
          gemini_api_key: ${{ secrets.GEMINI_API_KEY }}
          github_token: ${{ secrets.GITHUB_TOKEN }}
          # Optional: authenticate Docker Hub pulls to avoid rate limits
          # dockerhub_username: ${{ secrets.DOCKERHUB_USERNAME }}
          # dockerhub_token: ${{ secrets.DOCKERHUB_TOKEN }}
          github_repository: ${{ github.repository }}
          github_pull_request_number: ${{ github.event.pull_request.number }}
          git_commit_hash: ${{ github.event.pull_request.head.sha }}
          model: gemini-2.5-flash
          pull_request_diff_file: ${{ env.PR_DIFF_PATH }}
          pull_request_chunk_size: "100000"
          extra_prompt: |
            Please review as a senior Python and security engineer. Be concise and actionable.
          log_level: INFO
          # Optional: Set minimum severity level for comments (TRIVIAL, IMPORTANT, CRITICAL)
          # Default is IMPORTANT (filters out trivial style suggestions)
          # review_level: CRITICAL
```

## How it works
1. The workflow produces a unified diff file of the PR and provides it to the Action.
2. The Action loads the diff and, when it exceeds the model's context budget, splits it into chunks of at
   most `pull_request_chunk_size` characters. A diff that fits the budget is sent as a single request.
3. For each chunk, it makes a single Gemini request containing:
   - The review instruction prompt,
   - The diff chunk,
   - Existing PR comments (when available) as additional context.
4. If there are multiple chunks, the Action automatically summarizes the chunk-level feedback and posts a single review on the PR.

## Avoiding Gemini rate limits (recommended)
Gemini quotas are shared across your project/account. If multiple workflows run in parallel using the same `GEMINI_API_KEY`, they can compete for the same quota.

- Use workflow `concurrency` (example above) to serialize runs per pull request (avoid overlapping runs for the same PR).
- If you still hit rate limits, avoid running reviews for every PR update (e.g., only when specific labels are added using an `if:` condition such as `if: contains(github.event.pull_request.labels.*.name, 'needs-review')`, or by triggering the workflow manually via `workflow_dispatch`).

## Permissions and security
- Uses the default `GITHUB_TOKEN` to read PR metadata and post reviews.
- Requires `pull-requests: write` to create a PR review.
- Keep your `GEMINI_API_KEY` in repository secrets; never commit it.

## Local testing
Set the `LOCAL` environment variable to any value to prevent posting comments and log the review output instead.

### Running as a Pre-Commit Hook (Recommended)

You can use this action as a [pre-commit](https://pre-commit.com/) hook to get AI-powered code reviews **before** you commit. This enables "Shift Left" development practices by catching issues early in your development workflow.

**Prerequisites:**
- Install pre-commit: `pip install pre-commit`
- Set your Gemini API key in your shell environment

**1. Add to your `.pre-commit-config.yaml`:**

```yaml
repos:
  - repo: https://github.com/Stone-IT-Cloud/gemini-code-review-action
    rev: v1.1.4  # Use the latest release tag
    hooks:
      - id: gemini-code-review
        # Optional: customize the review level
        # args: ['--review-level=CRITICAL']
```

**2. Set your API key:**

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

**3. Install the hook:**

```bash
pre-commit install
```

**4. Use it:**

Now when you run `git commit`, the hook will automatically:
- Analyze your staged changes using Gemini AI
- Display findings in a colorized, human-readable format
- Block the commit if **CRITICAL** issues are found
- Allow the commit if only IMPORTANT or TRIVIAL issues are found

**Example output:**

```
================================================================================
🤖 Gemini AI Code Review
================================================================================

Found 2 issue(s):
  🔴 1 CRITICAL (blocking)
  🟡 1 IMPORTANT

🔴 Issue #1  CRITICAL
   📄 src/auth.py:45
   💬 Comment:
      SQL injection vulnerability detected. User input is directly
      concatenated into SQL query without sanitization.
   💡 Suggested Fix:
   ──────────────────────────────────────────────────────────────────────────
   -  query = f"SELECT * FROM users WHERE id = {user_id}"
   +  query = "SELECT * FROM users WHERE id = ?"
   +  cursor.execute(query, (user_id,))
   ──────────────────────────────────────────────────────────────────────────
```

**Customizing the Review Level:**

By default, only CRITICAL issues block commits. You can customize this in your `.pre-commit-config.yaml`:

```yaml
- id: gemini-code-review
  args: ['--review-level=IMPORTANT']  # Show IMPORTANT and CRITICAL (only CRITICAL blocks)
```

**Bypassing the hook (when needed):**

```bash
git commit --no-verify  # Skip all pre-commit hooks
```

### Running locally without Docker

You can run the review tool directly from your machine using Python. This is useful for testing diffs before pushing to GitHub.

**1. Install dependencies:**

```bash
pip install -r requirements.txt
```

**2. Set environment variables:**

```bash
export GEMINI_API_KEY="your-gemini-api-key"
export LOCAL=1
```

**3. Generate a diff and run the review:**

```bash
# Generate a diff from your branch
git diff main > /tmp/my-changes.diff

# Run the review
python -m code_reviewer.main \
    --diff-file=/tmp/my-changes.diff \
    --model=gemini-2.5-flash \
    --extra-prompt="Review as a senior Python engineer." \
    --temperature=0.7 \
    --top-p=1 \
    --diff-chunk-size=2000000 \
    --review-level=IMPORTANT
```

**Review Level Options:**
- `--review-level=TRIVIAL`: Show all comments including style suggestions
- `--review-level=IMPORTANT` (default): Show important and critical issues only
- `--review-level=CRITICAL`: Show only critical security and stability issues

Or use the bundled helper script:

```bash
bash test/run-local.sh /tmp/my-changes.diff
```

You can also set the review level via environment variable:

```bash
export REVIEW_LEVEL=CRITICAL
bash test/run-local.sh /tmp/my-changes.diff
```

## Project structure

The source code follows the **Single Responsibility Principle (SRP)**, with each module handling one concern:

```
code_reviewer/
├── main.py              # CLI entry point and orchestration
├── config.py            # Configuration and environment validation
├── diff_index.py        # RIGHT-side line map of the reviewed diff
├── finding_fingerprint.py  # Fingerprints that stop re-posting a finding
├── finding_verifier.py  # Drops findings the code contradicts
├── gemini_client.py     # Backward-compat shim for Gemini
├── github_client.py     # GitHub API interactions (comments, PR data)
├── prompts.py           # Prompt templates for the AI model
├── quota.py             # Rate limiting and quota tracking
├── review_formatter.py  # Formatting review output for GitHub
├── review_parser.py     # Parsing structured JSON from AI responses
├── utils.py             # General-purpose utilities
├── learner.py           # Post-PR learning from human feedback
├── review_memory.py     # Cross-PR review memory via Engram
└── llm/                 # LLM provider abstraction layer
    ├── __init__.py      # Module exports
    ├── base.py          # LLMClient ABC + LLMConfig/LLMResponse
    ├── provider_registry.py  # Provider registration and factory
    ├── gemini_client.py # Gemini provider
    ├── openai_client.py # OpenAI-compatible provider (OpenRouter, DeepSeek, etc.)
    ├── chinese_providers.py  # DeepSeek, Qwen, Kimi, Baichuan, ZhipuAI
    └── review.py        # Provider-agnostic review workflow (chunking, summarization)
```
## Architecture: LLM Provider Abstraction

The action uses a clean provider abstraction to support multiple LLM backends:

```
┌─────────────────────────────────────────────┐
│  main.py  (orchestration, CLI)              │
│    ↓ run_review(client, config)             │
├─────────────────────────────────────────────┤
│  code_reviewer/llm/review.py (chunking,   │
│  budget, summarization)                 │
│    ↓ client.generate_content(prompt, cfg)   │
├─────────────────────────────────────────────┤
│  LLMClient (ABC)  ←── OpenAIClient          │
│                   ←── GeminiClient          │
│                   ←── (your provider here)   │
└─────────────────────────────────────────────┘
```

### How to add a new LLM provider

Adding a new provider requires **one file and one import**:

**1. Create the provider class** in `code_reviewer/llm/<name>_client.py`:

```python
from code_reviewer.llm.base import LLMClient, LLMConfig, LLMResponse
from code_reviewer.llm.provider_registry import register_provider

class MyCustomClient(LLMClient):
    @classmethod
    def from_env(cls) -> MyCustomClient:
        # Read API keys / config from environment
        api_key = os.getenv("MY_API_KEY")
        return cls(api_key)

    def generate_content(self, prompt: str, config: LLMConfig) -> LLMResponse:
        # Send prompt to the API, return LLMResponse with text + usage
        ...

    def get_context_limit(self, model: str) -> int:
        # Return max tokens for this model
        return 128_000

register_provider("mycustom", MyCustomClient)
```

**2. Register in `code_reviewer/llm/__init__.py`** — add one line:

```python
from code_reviewer.llm import my_custom_client  # noqa: F401
```

**3. Configure via env vars:**

```yaml
- uses: Stone-IT-Cloud/gemini-code-review-action@v1
  with:
    llm_provider: mycustom
    model: my-model-name
```

The rest (chunking, summarization, severity filtering, PR posting) is handled automatically.

### Provider contract

Each provider must implement:

| Method | Purpose |
|--------|---------|
| `from_env()` | Classmethod factory. Reads env vars, returns configured client instance. |
| `generate_content(prompt, config)` | Core method. Sends prompt to LLM, returns `LLMResponse(text, usage)`. |
| `get_context_limit(model)` | Returns max input tokens for the model. Used for budget-based chunking. |

The `LLMConfig` dataclass provides: `model`, `system_instruction`, `temperature`, `top_p`, `max_output_tokens`, `extra_kwargs`.

## Notes
- This Action fetches PR comments using [PyGithub](https://github.com/PyGithub/PyGithub) and includes them in the model context to avoid redundant feedback and align with ongoing discussion.
