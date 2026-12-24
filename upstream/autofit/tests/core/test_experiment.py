"""Tests for autofit.core.experiment.new_experiment."""

from __future__ import annotations

from pathlib import Path

import pytest

from autofit.core.experiment import new_experiment


def test__new_experiment__template_resolved_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    working_dir = tmp_path / "wd"
    session = working_dir / "experiments_x"
    session.mkdir(parents=True)
    (working_dir / "train.py").write_text('"""tmpl"""\nx = 1\n')

    # cwd is somewhere unrelated — the bare "train.py" template must still
    # resolve from the session dir's parent (the working dir).
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    dest = new_experiment("myexp", experiments_dir=str(session))

    assert dest == session / "001_myexp" / "train.py"
    assert "x = 1" in dest.read_text()


def test__new_experiment__missing_template__no_dangling_dir(tmp_path: Path) -> None:
    session = tmp_path / "experiments_x"
    session.mkdir()

    with pytest.raises(FileNotFoundError):
        new_experiment(
            "myexp", template="does_not_exist.py", experiments_dir=str(session)
        )

    # The run directory must not be created when the template is missing.
    assert not list(session.glob("*_myexp"))
