"""The Claude Code skill names only tools and commands that exist."""

from __future__ import annotations

import asyncio
import re

from autofit.session import mcp_server
from autofit.session.cli import _parser
from tests.plugin_install import PLUGIN

SKILL = PLUGIN / "skills" / "autofit" / "SKILL.md"


def test__skill__frontmatter__name_and_description() -> None:
    text = SKILL.read_text()
    head = text.split("---")[1]

    assert re.search(r"^name: autofit$", head, re.M)
    assert re.search(r"^description: .{80,}", head, re.M)


def test__skill__tools_and_commands__all_exist() -> None:
    text = SKILL.read_text()
    tools = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    commands = set(_parser()._subparsers._group_actions[0].choices)  # noqa: SLF001

    named_tools = set(
        re.findall(
            r"`([a-z_]+_(?:session|experiment|approval|budget|"
            r"ensemble|results|brief|sessions))[`(]",
            text,
        )
    )
    named_commands = set(re.findall(r"`autofit ([a-z]+)", text))

    assert named_tools and named_tools <= tools
    assert named_commands and named_commands <= commands
    assert tools <= set(re.findall(r"`([a-z_]+)`", text))  # every tool is covered
