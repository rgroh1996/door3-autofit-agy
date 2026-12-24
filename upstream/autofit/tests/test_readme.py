"""The README's setup prompt installs this plugin and checks the versions it needs."""

from __future__ import annotations

import json
import re

from autofit.agents.claude import MIN_CLAUDE_CODE
from autofit.prerequisites import MIN_UV
from tests.plugin_install import PLUGIN, ROOT


def _setup_prompt() -> str:
    readme = (PLUGIN / "README.md").read_text()
    section = readme.split("### Install with a prompt", 1)[1]
    return re.search(r"```text\n(.+?)\n```", section, re.S)[1]


def test__readme__installs_and_updates_plugin_from_its_marketplace() -> None:
    marketplace = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    repo = plugin["repository"].removeprefix("https://github.com/")
    plugin_id = f"{plugin['name']}@{marketplace['name']}"
    readme = (PLUGIN / "README.md").read_text()
    prompt = _setup_prompt()

    assert f"`claude plugin marketplace add {repo}`" in prompt
    assert f"`claude plugin install {plugin_id}`" in prompt
    assert "\n" not in prompt  # one line, so it pastes as one message
    install = f"/plugin marketplace add {repo}\n/plugin install {plugin_id}\n"
    assert install in readme
    assert install in (ROOT / "README.md").read_text()  # the repository's front page
    update = f"claude plugin marketplace update {marketplace['name']}"
    assert f"{update} && claude plugin update {plugin_id}\n" in readme


def test__readme__command_line_tool_installs_from_the_plugin_folder() -> None:
    # The Python project is in the plugin folder, not at the repository's root.
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    folder = PLUGIN.relative_to(ROOT).as_posix()
    source = f"git+{plugin['repository']}#subdirectory={folder}"
    readme = (PLUGIN / "README.md").read_text()

    assert re.findall(r"^uv tool install .*", readme, re.M) == [
        f'uv tool install --exclude-newer "2 days" "{source}"'
    ]


def test__setup_prompt__minimum_versions__match_prerequisites() -> None:
    prompt = _setup_prompt()
    claude_code = ".".join(map(str, MIN_CLAUDE_CODE))
    uv = ".".join(map(str, MIN_UV))

    assert f"uv is {uv} or newer" in prompt
    assert f"Claude Code is {claude_code} or newer" in prompt


def test__claude_code_version__readme_and_ci__match_prerequisites() -> None:
    claude_code = ".".join(map(str, MIN_CLAUDE_CODE))
    readme = (PLUGIN / "README.md").read_text()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()

    assert set(re.findall(r"\b2\.\d+\.\d+", readme)) == {claude_code}
    assert re.findall(r"claude-code@([\d.]+)", ci) == [claude_code]
