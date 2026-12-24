"""Plugin folders and their installs as `hooks/install.sh` lays them out."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# The repository, and the plugin folder in it as Claude Code loads it.
ROOT = Path(__file__).parents[1]
PLUGIN = ROOT / "plugins" / "autofit"
SCRIPTS = ("install.sh", "autofit.sh", "session_start.sh", "mcp_server.sh", "setup.sh")


def checkout(folder: Path) -> Path:
    """A plugin folder with the plugin's scripts and lock: a checkout of its own."""
    (folder / "hooks").mkdir(parents=True)
    for name in SCRIPTS:
        shutil.copy2(PLUGIN / "hooks" / name, folder / "hooks" / name)
    shutil.copy2(PLUGIN / "uv.lock", folder / "uv.lock")
    (folder / "src").mkdir()
    return folder


def _cksum(text: str) -> str:
    out = subprocess.run(["cksum"], input=text, capture_output=True, text=True)
    return out.stdout.strip()


def install_dir(root: Path, data: Path) -> Path:
    """Where `root`'s install lives in the plugin data folder `data`."""
    return data / "installs" / _cksum(str(root)).split()[0]


def _program(path: Path, said: str) -> None:
    """An executable at `path` that prints `said` and its arguments."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\necho {said} "$@"\n')
    path.chmod(0o755)


def installed(root: Path, data: Path, said: str = "autofit") -> Path:
    """A current install of `root`, so the setup skips `uv sync`.

    Its `autofit` prints `said` and its arguments; its `autofit-mcp`, `said mcp`.
    """
    install = install_dir(root, data)
    _program(install / "venv" / "bin" / "autofit", said)
    _program(install / "venv" / "bin" / "autofit-mcp", f"{said} mcp")
    (install / "installed").write_text(_cksum((root / "uv.lock").read_text()) + "\n")
    return install


def fake_uv(
    folder: Path,
    log: Path,
    said: str = "rebuilt",
    fail: bool = False,
    seconds: float = 0,
    version: str = "0.13.5",
) -> Path:
    """A `uv` in `folder` that logs the venv it syncs into.

    It then copies in an `autofit` that prints `said`, or fails, with `fail`; it
    takes `seconds` first. `uv --version` says `version`.
    """
    _program(folder / "built" / "autofit", said)
    _program(folder / "uv", "")
    (folder / "uv").write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = --version ]; then echo "uv {version} (fake)"; exit 0; fi\n'
        f'echo "$UV_PROJECT_ENVIRONMENT" >>"{log}"\n'
        + (f"sleep {seconds}\n" if seconds else "")
        + ("exit 1\n" if fail else "")
        + 'mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"\n'
        + f'cp "{folder}/built/autofit" "$UV_PROJECT_ENVIRONMENT/bin/autofit"\n'
    )
    return folder
