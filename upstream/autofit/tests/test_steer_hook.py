from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autofit import steer_hook


def test__main__waiting_steers__oldest_first_the_users_asked_to_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    (tmp_path / "000002.txt").write_text("budget changed")  # a notice of the host
    (tmp_path / "000001.user.txt").write_text("first")

    steer_hook.main(str(tmp_path), "c0de")

    out = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert out["hookEventName"] == "PostToolUse"
    note = steer_hook.ANSWER_NOTE
    assert out["additionalContext"] == (
        f"Message from the user [c0de]: first\n{note}\n\n"
        "Message from the user [c0de]: budget changed"
    )
    assert list(tmp_path.iterdir()) == []


def test__main__empty_inbox__prints_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    steer_hook.main(str(tmp_path), "c0de")

    assert capsys.readouterr().out == ""


def test__take__file_claimed_by_another_hook__not_handed_over_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "000001.txt").write_text("first")
    rename = Path.rename

    def lose_race(self: Path, target: Path) -> Path:
        rename(self, tmp_path / "taken-by-the-other-hook")
        raise FileNotFoundError(self)

    monkeypatch.setattr(Path, "rename", lose_race)

    assert steer_hook.take(tmp_path) == []


def test__script__run_by_path_isolated__imports_no_autofit_or_pandas(
    tmp_path: Path,
) -> None:
    probe = (
        "import runpy, sys; "
        f"runpy.run_path({steer_hook.__file__!r}, run_name='hook'); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "('pandas', 'autofit', 'tabpfn_client')))"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True
    )

    assert out.stdout.strip() == "[]"
