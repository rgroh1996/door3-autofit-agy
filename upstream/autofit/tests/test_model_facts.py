"""The guidance and the skill state the model facts that `models.py` defines.

The markdown stays prose, not a template; these checks catch a fact left behind
when the model changes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autofit.core.models import (
    MAX_FEATURES_PER_ESTIMATOR,
    MODEL_NAME,
    MODEL_PATH,
    N_ESTIMATORS,
)
from autofit.core.prompt import _PORTFOLIO_PREPROCESS_TRANSFORMS
from tests.plugin_install import PLUGIN, ROOT

GUIDANCE = PLUGIN / "src" / "autofit" / "core" / "guidance" / "tabpfn.md"
SKILL = PLUGIN / "skills" / "autofit" / "SKILL.md"
LARGE_SCENARIO = ROOT / "qa" / "scenarios" / "large.md"

_N = r"(\d[\d,]*)"

# Each way the guidance states a fact, with the value it must state. Every
# pattern matches the guidance at least once, and every match in the guidance
# or the skill is that value.
_FACTS = [
    # The estimator count.
    (rf"n_estimators={_N}", N_ESTIMATORS),
    (rf"keep at {_N}", N_ESTIMATORS),
    (rf"Fixed at {_N}", N_ESTIMATORS),
    (rf"With {_N}, each of the {_N}", N_ESTIMATORS),
    (rf"the {_N}\s+estimators", N_ESTIMATORS),
    (rf"{_N} entries \(see below\)", N_ESTIMATORS),
    (rf"gets {_N} // len", N_ESTIMATORS),
    (rf"a list of {_N} gives each\s+entry one estimator", N_ESTIMATORS),
    (rf"after the {_N}th never run", N_ESTIMATORS),
    (rf"first {_N} pairs", N_ESTIMATORS),
    (rf"the default {_N} pipelines", N_ESTIMATORS),
    (rf"keeps all {_N}", N_ESTIMATORS),
    (rf"pipelines; {_N} keep only", N_ESTIMATORS),
    (rf"is {_N} pairs", N_ESTIMATORS),
    # The portfolio run's estimators per pipeline.
    (
        rf"{_N} estimators\s+each",
        N_ESTIMATORS // len(_PORTFOLIO_PREPROCESS_TRANSFORMS),
    ),
    # The feature cap per estimator.
    (rf"max_features_per_estimator={_N}", MAX_FEATURES_PER_ESTIMATOR),
    (rf'"max_features_per_estimator": {_N}', MAX_FEATURES_PER_ESTIMATOR),
    (rf"the checkpoint uses `{_N}`", MAX_FEATURES_PER_ESTIMATOR),
    (rf"each estimator sees up to {_N}", MAX_FEATURES_PER_ESTIMATOR),
    (rf"{_N}-features-per-estimator", MAX_FEATURES_PER_ESTIMATOR),
    (rf"[Aa]bove {_N} columns each estimator", MAX_FEATURES_PER_ESTIMATOR),
    (rf"wider than {_N} columns", MAX_FEATURES_PER_ESTIMATOR),
    # The columns beyond what all estimators together see.
    (rf"above {_N} columns some", N_ESTIMATORS * MAX_FEATURES_PER_ESTIMATOR),
]

# Any spelling of a TabPFN version: TabPFN-4, TabPFN-2.5, TabPFN v2, TabPFNv2.
_MODEL_NAME = r"TabPFN[- ]?v?\d+(?:\.\d+)?"


def _stated(pattern: str, text: str) -> list[int]:
    found = re.findall(pattern, text)
    groups = [g for m in found for g in (m if isinstance(m, tuple) else (m,))]
    return [int(g.replace(",", "")) for g in groups]


@pytest.mark.parametrize(("pattern", "value"), _FACTS)
def test__docs__model_facts__are_the_models(pattern: str, value: int) -> None:
    in_guidance = _stated(pattern, GUIDANCE.read_text())
    in_skill = _stated(pattern, SKILL.read_text())

    assert in_guidance, f"the guidance no longer states {pattern!r}"
    assert set(in_guidance + in_skill) == {value}, pattern


@pytest.mark.parametrize(
    "path", [GUIDANCE, SKILL, LARGE_SCENARIO], ids=lambda p: p.name
)
def test__docs__model_name__is_the_models(path: Path) -> None:
    assert set(re.findall(_MODEL_NAME, path.read_text())) == {MODEL_NAME}


def test__model_name__matches_model_path() -> None:
    # "TabPFN-4" goes with "v4_default": a new checkpoint needs a new name.
    assert MODEL_PATH.split("_")[0] == "v" + MODEL_NAME.removeprefix("TabPFN-")
