"""A pipeline saved by `evaluate()` loads outside the train.py that built it."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import cloudpickle
import pandas as pd

from autofit.session.host import _dump

# An experiment's train.py: its pipeline is defined in STEPS and scored with a
# stub model, as an agent's would be with TabPFN.
_TRAIN_PY = """
import functools
import importlib

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

ev = importlib.import_module("autofit.core.evaluate")
ev.allowed_model_classes = lambda: (DummyClassifier,)

HELPERS

pipeline = Pipeline([STEPS, ("model", DummyClassifier())])
ev.evaluate(
    pipeline,
    X=pd.DataFrame({"a": range(20)}),
    y=pd.Series([0, 1] * 10),
    task="classification",
    metric="roc_auc",
    experiment_name="probe",
    experiment_dir=EXPERIMENT_DIR,
    n_splits=2,
)
"""

# Cached helpers (functools.cache, lru_cache) and a transformer class with static,
# class and cached methods: none may keep the saved pipeline from loading.
_CACHED_HELPERS = """
@functools.lru_cache(maxsize=None)
def _double(v):
    return v * 2


def double(X):
    return X.map(_double)


@functools.cache
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)


def add_fib(X):
    return X.assign(fib=X["a"].map(fib))


class AddOne(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    @staticmethod
    def _one():
        return 1

    @classmethod
    def _name(cls):
        return "plus_one"

    @functools.lru_cache(maxsize=None)
    def _add(self, v):
        return v + self._one()

    def transform(self, X):
        return X.assign(**{self._name(): X["a"].map(self._add)})
"""


def _run_train_py(tmp_path: Path, helpers: str, steps: str) -> tuple[Path, str]:
    """Run a train.py as the agent would; its experiment dir and its stderr."""
    exp_dir = tmp_path / "work" / "experiments_x" / "001_probe"
    exp_dir.mkdir(parents=True)
    train_py = exp_dir / "train.py"
    train_py.write_text(
        textwrap.dedent(_TRAIN_PY)
        .replace("HELPERS", helpers)
        .replace("STEPS", steps)
        .replace("EXPERIMENT_DIR", repr(str(exp_dir)))
    )
    run = subprocess.run(
        [sys.executable, str(train_py)], cwd=exp_dir, capture_output=True, text=True
    )
    return exp_dir, run.stderr


def test__evaluate__cached_helpers_in_train_py__pipeline_loads_outside_it(
    tmp_path: Path,
) -> None:
    exp_dir, stderr = _run_train_py(
        tmp_path,
        _CACHED_HELPERS,
        '("double", FunctionTransformer(double)), '
        '("fib", FunctionTransformer(add_fib)), ("add_one", AddOne())',
    )
    assert (exp_dir / "pipeline.pkl").exists(), stderr

    # This process's __main__ is not the train.py, as the session's is not.
    with open(exp_dir / "pipeline.pkl", "rb") as f:
        pipeline = cloudpickle.load(f)
    X = pd.DataFrame({"a": [1, 2, 3]})
    expected = pd.DataFrame({"a": [2, 4, 6], "fib": [1, 3, 8], "plus_one": [3, 5, 7]})
    pd.testing.assert_frame_equal(pipeline[:-1].fit_transform(X), expected)

    # The host saves the final model as model.pkl, and predict loads it again.
    _dump(tmp_path / "model.pkl", pipeline)
    with open(tmp_path / "model.pkl", "rb") as f:
        reloaded = cloudpickle.load(f)
    pd.testing.assert_frame_equal(reloaded[:-1].fit_transform(X), expected)


# A callable that pickles as its name in train.py, which exists only there.
_BY_NAME_HELPER = """
class Lookup:
    def __call__(self, X):
        return X

    def __reduce__(self):
        return "lookup"


lookup = Lookup()
"""


def test__evaluate__helper_saved_by_name__experiment_fails_with_advice(
    tmp_path: Path,
) -> None:
    exp_dir, stderr = _run_train_py(
        tmp_path, _BY_NAME_HELPER, '("lookup", FunctionTransformer(lookup))'
    )

    assert "does not load outside train.py" in stderr
    assert "plain `def` functions" in stderr
    assert not (exp_dir / "pipeline.pkl").exists()


def test__evaluate__cached_helper_from_a_session_module__model_saves_and_loads(
    tmp_path: Path,
) -> None:
    # A helper module next to the experiments, which the host never imports.
    work = tmp_path / "work"
    work.mkdir()
    (work / "text_helpers.py").write_text(
        "import functools\n\n\n"
        "@functools.lru_cache(maxsize=None)\n"
        "def triple(v):\n"
        "    return v * 3\n"
    )
    exp_dir, stderr = _run_train_py(
        tmp_path,
        "import sys\n"
        f"sys.path.insert(0, {str(work)!r})\n"
        "from text_helpers import triple\n\n\n"
        "def apply(X):\n"
        "    return X.map(triple)\n",
        '("triple", FunctionTransformer(apply))',
    )
    assert (exp_dir / "pipeline.pkl").exists(), stderr
    with open(exp_dir / "pipeline.pkl", "rb") as f:
        pipeline = cloudpickle.load(f)

    _dump(tmp_path / "model.pkl", pipeline)
    with open(tmp_path / "model.pkl", "rb") as f:
        reloaded = cloudpickle.load(f)

    X = pd.DataFrame({"a": [1, 2]})
    expected = pd.DataFrame({"a": [3, 6]})
    pd.testing.assert_frame_equal(reloaded[:-1].fit_transform(X), expected)
