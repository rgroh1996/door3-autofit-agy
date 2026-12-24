"""The plugin folder holds the plugin and nothing of the repository's own tooling.

The marketplace installs `plugins/autofit` alone: tests, QA, CI and the
repository's Claude Code settings stay outside it, so they never ship.
"""

from __future__ import annotations

import json
import subprocess
import tomllib

from tests.plugin_install import PLUGIN, ROOT


def test__marketplace__installs_the_plugin_folder() -> None:
    marketplace = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())

    (entry,) = marketplace["plugins"]
    assert (ROOT / entry["source"]).resolve() == PLUGIN.resolve()
    assert entry["name"] == plugin["name"]


def test__plugin_folder__holds_no_repository_tooling_or_links() -> None:
    # `<mode> <object> <stage>\t<path>`, relative to the plugin folder.
    staged = subprocess.run(
        ["git", "ls-files", "--stage", "--", "."],
        cwd=PLUGIN,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    tracked = {line.split("\t", 1)[1]: line.split()[0] for line in staged}

    assert tracked
    tooling = ("tests/", "qa/", ".claude/", ".github/")
    assert [path for path in tracked if path.startswith(tooling)] == []
    # A symbolic link would ship dangling, or reach outside the plugin folder.
    assert [path for path, mode in tracked.items() if mode == "120000"] == []


def test__plugin_folder__holds_what_its_package_names() -> None:
    # The install builds Autofit from the plugin folder alone.
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text())["project"]

    for name in [project["readme"], *project["license-files"]]:
        assert (PLUGIN / name).is_file(), name


def test__license__same_in_repository_and_plugin() -> None:
    assert (ROOT / "LICENSE").read_bytes() == (PLUGIN / "LICENSE").read_bytes()
