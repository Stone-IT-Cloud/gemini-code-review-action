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
"""Every provider API key an input or env var can supply must reach the container (issue #77)."""

from __future__ import annotations

from pathlib import Path

import pytest

from code_reviewer.config import check_required_env_vars

ACTION = (Path(__file__).resolve().parents[1] / "action.yml").read_text(encoding="utf-8")

PROVIDER_INPUTS = {
    "gemini_api_key": "GEMINI_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "deepseek_api_key": "DEEPSEEK_API_KEY",
    "qwen_api_key": "QWEN_API_KEY",
    "kimi_api_key": "KIMI_API_KEY",
    "baichuan_api_key": "BAICHUAN_API_KEY",
    "zhipu_api_key": "ZHIPU_API_KEY",
}

# Forwarded into `docker run`: the primary names, the alternates the clients
# accept, and the base URL overrides.
FORWARDED = (
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "QWEN_API_KEY",
    "DASHSCOPE_API_KEY",
    "KIMI_API_KEY",
    "MOONSHOT_API_KEY",
    "BAICHUAN_API_KEY",
    "ZHIPU_API_KEY",
    "OPENAI_BASE_URL",
    "DEEPSEEK_BASE_URL",
    "QWEN_BASE_URL",
    "KIMI_BASE_URL",
    "BAICHUAN_BASE_URL",
    "ZHIPU_BASE_URL",
)


class TestActionDeclaration:
    """The composite action declares, maps and forwards every provider key."""

    def test_every_provider_key_has_an_input(self):
        for input_name in PROVIDER_INPUTS:
            assert f"  {input_name}:\n" in ACTION, input_name

    def test_every_provider_key_is_mapped_from_its_input(self):
        for input_name, env_name in PROVIDER_INPUTS.items():
            assert f"{env_name}_INPUT: ${{{{ inputs.{input_name} }}}}" in ACTION, env_name

    def test_every_provider_key_is_forwarded_into_the_container(self):
        docker_run = ACTION.split("docker run --rm", 1)[1]
        for env_name in FORWARDED:
            assert f"-e {env_name}" in docker_run, env_name

    def test_inputs_are_exported_under_the_name_the_cli_reads(self):
        run_script = ACTION.split("docker run --rm", 1)[0]
        for env_name in PROVIDER_INPUTS.values():
            assert env_name in run_script, env_name


class TestEnvCheckAlternates:
    """The env check accepts the alternate variable names the clients accept."""

    def test_dashscope_key_satisfies_qwen(self, monkeypatch):
        monkeypatch.setenv("LOCAL", "1")
        monkeypatch.setenv("LLM_PROVIDER", "qwen")
        monkeypatch.delenv("QWEN_API_KEY", raising=False)
        monkeypatch.setenv("DASHSCOPE_API_KEY", "key")

        check_required_env_vars()

    def test_moonshot_key_satisfies_kimi(self, monkeypatch):
        monkeypatch.setenv("LOCAL", "1")
        monkeypatch.setenv("LLM_PROVIDER", "kimi")
        monkeypatch.delenv("KIMI_API_KEY", raising=False)
        monkeypatch.setenv("MOONSHOT_API_KEY", "key")

        check_required_env_vars()

    def test_missing_key_names_every_accepted_variable(self, monkeypatch):
        monkeypatch.setenv("LOCAL", "1")
        monkeypatch.setenv("LLM_PROVIDER", "kimi")
        monkeypatch.delenv("KIMI_API_KEY", raising=False)
        monkeypatch.delenv("MOONSHOT_API_KEY", raising=False)

        with pytest.raises(ValueError, match="KIMI_API_KEY or MOONSHOT_API_KEY"):
            check_required_env_vars()
