"""The shell the Claude Code mod (`hooks/register.ts`) runs `autofit` through."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from tests.plugin_install import PLUGIN, checkout, install_dir, installed

REGISTER_TS = PLUGIN / "hooks" / "register.ts"


def _autofit_script() -> str:
    source = REGISTER_TS.read_text()
    match = re.search(r"export const AUTOFIT_SCRIPT =\s*('(?:[^'\\]|\\.)*')", source)
    assert match, "AUTOFIT_SCRIPT not found in register.ts"
    return json.loads('"' + match.group(1)[1:-1].replace('"', '\\"') + '"')


def _run(root: Path, data: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """The mod's `autofit` run, with the variables `$.process.hookEnv()` gives it."""
    return subprocess.run(
        ["sh", "-c", _autofit_script(), "autofit", *args],
        env={
            "PATH": os.environ["PATH"],
            "CLAUDE_PLUGIN_ROOT": str(root),
            "CLAUDE_PLUGIN_DATA": str(data),
        },
        capture_output=True,
        text=True,
    )


def test__autofit_script__two_checkouts_one_data_folder__each_runs_its_own(
    tmp_path: Path,
) -> None:
    # Checkouts loaded with `--plugin-dir` share one data folder (`autofit-inline`).
    data = tmp_path / "autofit-inline"
    first, second = checkout(tmp_path / "first"), checkout(tmp_path / "second")
    installed(first, data, said="first")
    installed(second, data, said="second")

    ran_first = _run(first, data, "status").stdout.strip()
    ran_second = _run(second, data, "status").stdout.strip()

    assert ran_first == "first status"
    assert ran_second == "second status"


def test__autofit_script__its_runs_marked_as_the_plugins(tmp_path: Path) -> None:
    # `/af doctor` then names /af login, not `autofit login` in a shell.
    data = tmp_path / "data"
    root = checkout(tmp_path / "plugin")
    program = installed(root, data) / "venv" / "bin" / "autofit"
    program.write_text('#!/bin/sh\nprintf "%s" "$AUTOFIT_VIA_PLUGIN"\n')

    assert _run(root, data, "doctor").stdout == "1"


def test__autofit_script__not_installed_yet__error_not_another_install(
    tmp_path: Path,
) -> None:
    data = tmp_path / "autofit-inline"
    # A quote and a backslash in the folder's path: the error is still JSON.
    first, second = checkout(tmp_path / "first"), checkout(tmp_path / 'sec"o\\nd')
    installed(first, data, said="first")

    as_json = _run(second, data, "status", "--json")
    as_text = _run(second, data, "status")

    assert as_json.returncode == 1 and as_text.returncode == 1
    assert "not installed for" in json.loads(as_json.stdout)["error"]
    assert "not installed for" in as_text.stderr and as_text.stdout == ""
    assert str(second) in json.loads(as_json.stdout)["error"]


def test__autofit_script__plugin_folder_unknown__error() -> None:
    # `$.process.hookEnv()` rejected: no plugin folder, and no other install either.
    out = subprocess.run(
        ["sh", "-c", _autofit_script(), "autofit", "status"],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
    )

    assert out.returncode == 1 and out.stdout == ""
    assert "plugin folder is unknown" in out.stderr


def test__autofit_script__install_pending_or_failed__json_says_which(
    tmp_path: Path,
) -> None:
    # The mod tries `autofit doctor` again while the setup is still to come or
    # running, and names a failed one at once.
    data = tmp_path / "autofit-inline"
    root = checkout(tmp_path / "first")
    install = install_dir(root, data)

    to_come = json.loads(_run(root, data, "doctor", "--json").stdout)
    install.mkdir(parents=True)
    (install / "setup.log").write_text("resolving...\n")
    (install / "installing").touch()
    running = json.loads(_run(root, data, "doctor", "--json").stdout)
    (install / "installing").unlink()
    failed = _run(root, data, "doctor", "--json")
    failed_text = _run(root, data, "doctor")

    assert to_come["installing"] is True and running["installing"] is True
    assert json.loads(failed.stdout) == {
        "error": f"Installing Autofit for {root} failed: see {install}/setup.log",
        "installing": False,
    }
    assert failed.returncode == 1 and failed_text.returncode == 1
    assert failed_text.stderr.startswith("autofit: Installing Autofit for")
