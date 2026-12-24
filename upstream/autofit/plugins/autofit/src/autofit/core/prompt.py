"""Template rendering and workspace setup for the agent loop."""

from __future__ import annotations

import builtins
import json
import keyword
import shutil
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from autofit import hooks, steering
from autofit.core.evaluate import evaluate, file_sha256
from autofit.core.experiment import new_session
from autofit.core.metrics import LOWER_IS_BETTER
from autofit.core.models import (
    MAX_FEATURES_PER_ESTIMATOR,
    MODEL_NAME,
    N_ESTIMATORS,
    UsageLimitReached,
    get_model,
)
from autofit.core.postprocess import describe

# ---------------------------------------------------------------------------
# Program.md template
# ---------------------------------------------------------------------------

_PROGRAM_MD_TEMPLATE = """\
# Autofit — Agent Instructions

## Setup (already done for you)
- **Working directory**: `{working_dir}` — already the shell's cwd, and every
  path below is relative to it, so keep them short and never `cd`.
- **Session directory**: `{session_rel}/`
- **Data file**: `train.csv`
- **Target column**: `{target}`
- **Task**: `{task}`
- **Metric**: `{metric}` (the single metric to optimize){metric_direction}
- **Baseline result**: score = {baseline_score:.4f}
{context_section}{multi_table_section}{datetime_section}{custom_metric_section}
The baseline experiment has already been run. Your job is to improve on it.
{portfolio_section}
## Available Models
Models must be created via `get_model(name, **kwargs)`. You cannot import models directly.

| Model | Name | Guidance |
|-------|------|----------|
| {model_display} | `"{model_name}"` | See guidance below |

Example: `get_model("{model_name}")`

## How to Run an Experiment

Work entirely from this directory — **do NOT `cd`** and use the paths exactly
as written below. `train.py` in this directory is the exact baseline pipeline
and doubles as your template. `001_baseline/` holds only results; each
`00N_portfolio_*/` also has a `train.py` with its config, to start from.

1. Read the `train.py` in this working directory once to see the structure (it is
   here, not under a subdirectory — do not prefix a path).
2. **Write a complete `train.py`** to a new numbered experiment directory
   `{session_rel}/NNN_<name>/train.py` — {numbering_line} Change the `Pipeline` and the
   `experiment_name` / `description`, and set `based_on` to the experiment
   folder whose `train.py` you started from (`based_on="004_<name>"`), or
   `"baseline"` for the template: the user sees your change as a diff against
   that script. Keep the rest of the `evaluate(...)` call as-is.
   Do **not** pass `experiment_dir`, `experiments_dir`, or `log_path` —
   `evaluate()` resolves them from the script's own location.
{run_step}
4. Review results with `cat {session_rel}/leaderboard.md` — it is rewritten
   after every run, sorted best-first with the leader flagged. (The raw records
   are in `{session_rel}/experiments.jsonl`.)

## What You Control
Each experiment's `train.py` contains a Pipeline and an `evaluate()` call. You may modify:
- The `Pipeline` definition (add/remove/reorder preprocessing steps)
- Which model via `get_model(name, **hyperparameters)`
- `experiment_name`, `description` and `based_on` arguments to `evaluate()`

## What You Must NOT Change
- The `evaluate(...)` call arguments: `data_path`, `target`, `task`, `metric` are fixed
- **NEVER change the CV setup.** `n_splits`, `n_repeats`, and `single_fold` are
  fixed for the entire session — leave them at whatever value is already in
  `train.py`, and do not pass `random_state`. Changing them makes scores incomparable across experiments and
  invalidates the leaderboard. Stabilizing a noisy score is NOT a valid reason.
- Do not pass `experiment_dir`, `experiments_dir`, or `log_path` — they are
  inferred from the script location; overriding them writes outside the session.
- Do not import or instantiate models directly — use `get_model()` only
- The pipeline's last step is the model `get_model()` returns, as it is: no class
  of your own around it (a residual, stacking or target-transforming wrapper).
  `evaluate()` refuses those and the experiment fails. Change what the model sees
  with the steps before it; transform a regression target with
  `REGRESSION_Y_PREPROCESS_TRANSFORMS` (see the guidance)
- Do not load the data inside the pipeline — `evaluate()` handles data loading

## Inspecting the Data
Peeking at the data is useful for feature engineering, but full dumps burn context fast.
- Prefer **schema** (`df.shape`, `df.dtypes`, `df.columns`, `df.isna().sum()`) and
  **summaries** (`df.describe()`, `df[col].value_counts().head()`).
- Cap row previews at **20 rows**: `head -20 train.csv` or `df.head(20)`.
- **Do NOT** use `read` on `train.csv`/`data/*.csv`, `cat`/`less`/`more` on the data
  file, `df.to_string()`, `df.to_markdown()`, or `print(df)` — these dump the full
  frame and burn the context you need for later experiments.

## Feature Engineering
All feature engineering must live inside the Pipeline as sklearn-compatible transformers.

**Every `train.py` must be fully self-contained.** Define every custom
transformer in the file itself; NEVER import code from another experiment's
`train.py` (no `SourceFileLoader` or `sys.path` tricks) — copy the class into
the new file instead. Importing another experiment's `train.py` also re-runs
its `evaluate()` call, wasting budget.

Two patterns:
- **Stateless transforms** (no fitting needed): subclass `BaseEstimator`/`TransformerMixin`, leave `fit` as a no-op
- **Stateful transforms** (learn from training data): implement `fit` to store learned state, `transform` to apply it

**No target snooping:** Do NOT analyze correlations with the target (or any target-dependent statistics) and then hardcode the results (e.g., top-N feature names, thresholds) into a stateless transformer. This is data leakage and causes overfitting. If you need data-dependent feature selection or interactions, implement it inside `fit()` so it only sees training-fold data during cross-validation. Referencing column names for domain-motivated transforms (ratios, date extraction, known interactions) is fine. This holds for analysis of your own outside the pipeline too, even when it only picks an approach (ranking columns against the target, a quick model to compare encodings): `train.csv` holds the scored rows, so they would shape the experiment. Make such choices inside `fit()`, or try them as experiments.

**Data issues:** If you find that the data itself makes the baseline score better than it will on new rows (the same record in several rows, so one copy trains and another is scored; an id column that lets the model recognize such rows; a column recorded after the outcome), make your next experiment the one that addresses it as far as `train.py` can (drop the id or leaking column; a pipeline cannot drop repeated rows, so name them), and start its `description` with `Data issue:`, then what you found: which columns, how many rows. The user is told and decides whether to start again on cleaned data. That experiment can score worse than the baseline because the baseline is inflated; keep the fix in later experiments anyway.

**Asking the user:** If you find something that makes the session's scores misleading and that `train.py` cannot fix (the metric scores the wrong class, the target or the folds do not fit the task), or the user asked for something you cannot do and the way on is theirs to choose, do not work around it on your own. End your turn with a message that starts with `Question for the user:`, then what you found, with the numbers that show it, and the choices, in a few lines, and nothing else (no recap of results: those are in the leaderboard). Autofit pauses the session and shows the user your message; their answer reaches you as a message from the user, and if they resume without one, go on as you think best. Ask only what you cannot decide yourself.

Do NOT use `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `PolynomialFeatures`, or imputers — TabPFN handles these natively (see guidance).

### Train/test consistency
Transformers must produce **identical columns** at train and test time. Any operation
whose output schema depends on the data it sees will break at prediction time.

- **NEVER** use `pd.get_dummies()` — it creates columns from observed values, so
  train and test get different column sets.
- Leave categoricals to TabPFN, which encodes them itself. Only when a step of
  yours needs them as codes, use a **fitted encoder** (`OrdinalEncoder`) that
  learns the categories during `fit()` and applies the same mapping in
  `transform()`.
- When pivoting or unstacking, learn the set of values in `fit()` and reindex
  to that set in `transform()`.
- `transform()` must survive missing and unseen values in EVERY column, even
  columns that are clean in `train.csv` — the deployment data can differ, and
  missing values may arrive as `None` rather than float NaN. Guard string
  operations with `pd.isna()` / `.fillna()` and give lookups a default
  (`dict.get(key, fallback)`). An unguarded `.split()` or dict lookup that
  crashes at deployment predict forfeits the entire run — CV passing does NOT
  prove `transform()` is safe.
- A row's features come from that row and what `fit()` learned, never from the
  other rows passed to `transform()` with it. Counts, means, ranks or shares per
  group (per store, per zip code) computed inside `transform()` change with the
  rows predicted together: one row at a time gets other features than a whole
  file. Learn group statistics in `fit()` from the training rows and look them
  up in `transform()`, with a default for a group `fit()` never saw.
{row_rule}

### Feature Engineering Patterns
- **Datetime features:** Extract year/month/day/dayofweek/hour, use sin/cos for cyclical fields.
- **Text features:** Feed short categorical text directly, or extract stats (length, word count) for longer text.
- **Domain features:** Ratios, known interactions, group aggregations learned in `fit()`.

## Limits
- **Up to 20,000 columns, 6,000 recommended; each estimator sees up to {max_features_per_estimator:,}.** A wider table is spread across estimators, so each estimator sees only part of the columns. If the raw data already has many features, consider dropping low-importance ones or using dimensionality reduction rather than adding more.

## Guidelines
- **Run one experiment at a time** — create, edit, run, review before the next
- Try one change at a time for clear attribution
- Use descriptive `experiment_name` values, unique within the session — reusing the name of an experiment that already succeeded is rejected
- Write a clear `description` explaining what changed and why
- If an experiment fails, read its error. When the script has a bug, fix it in a
  new experiment with a new name, since the failed run already used one of the
  budget. When it ran out of time or memory, or the idea cannot work, try a
  different change
- When summarizing results, show both `score` and `score_ensemble`
- Your messages reach the user: give scores and differences as numbers, and do not call them large, small, real or noise
- Every experiment of the budget runs: there is no early stop. Do not write a closing summary, or say you stopped, before the harness tells you the budget is used; out of ideas, try a different kind of change
- Write files only inside your working directory (scratch files in a `tmp/` folder there), never to `/tmp` or elsewhere
"""

# The train/test rule on features from other rows, and with a fixed test set,
# how to use the rows to predict (`unlabeled_rows`).
_ROW_RULE = """\
  `evaluate()` transforms the validation rows whole and in two halves, and fails
  the experiment when the features differ."""
_TEST_SET_RULE = (
    _ROW_RULE
    + """

### Rows to predict: `unlabeled_rows()`
This session has a fixed test set, so a step's `fit()` may also learn from the
rows the pipeline will predict, without their target:

```python
from autofit.core import unlabeled_rows

def fit(self, X, y=None):
    rows = unlabeled_rows()  # same columns as X, no target; None outside a fit
    both = X if rows is None else pd.concat([X, rows])
    self.counts_ = both["v22"].value_counts()  # how common, over both
    return self
```

- In each cross-validation fold they are the fold's validation rows; in the
  final model, the user's test set. So the score shows what statistics over the
  rows to predict add, as the final model will use them.
- Use them for anything that needs no target: counts and rarity of values,
  groups that span training and predicted rows (contracts, customers, a value's
  other occurrences), their positions and sizes. Targets come from `y` only.
- They are never training rows: `fit()` keeps its `X`, and `transform()` still
  works on each row by itself, looking up what `fit()` learned."""
)


# Standard probes run automatically right after the baseline, so every session
# starts from a board that has tried the common levers and the agent's budget
# goes to dataset-specific ideas.
#
# The first two of the model's default pipelines, which share its estimators:
# fewer pipelines, more repeats of each. Every field is spelled out, since a
# field left out takes PreprocessorConfig's default (500 features, no flips).
_PORTFOLIO_PREPROCESS_TRANSFORMS = [
    {
        "name": name,
        "categorical_name": categorical_name,
        "append_original": False,
        "differentiable": False,
        "global_transformer_name": None,
        "max_features_per_estimator": MAX_FEATURES_PER_ESTIMATOR,
        "max_onehot_cardinality": None,
        "random_sign_flip_numericals": True,
    }
    for name, categorical_name in (
        ("none", "ordinal"),
        ("safepower", "ordinal_shuffled"),
    )
]
# The model leaves a regression target untransformed; one transform keeps all
# default pipelines (more would take estimators from them).
_PORTFOLIO_TARGET_TRANSFORMS = ["safepower"]

# TabPFN seed of the baseline, so sessions on the same data and folds start from
# the same scores. Portfolio run NNN uses this plus NNN: fixed too, but not one
# seed shared by ensemble candidates. The seeds stay out of their train.py: the
# agent's experiments start from those scripts and draw a fresh seed each.
_SETUP_SEED = 0

# Below this budget the portfolio would crowd out the agent's own experiments.
_PORTFOLIO_MIN_ITERATIONS = 8
# Skipped experiments keep their directory, so their number is taken too.
_NEXT_NUMBER = (
    " Always take the next number after the highest `NNN_` directory, skipped"
    " ones included."
)


def _auto_categorical_columns(X: pd.DataFrame) -> list[str]:
    """Integer-coded feature columns whose cardinality suggests nominal codes.

    The model treats every numeric column as continuous unless marked. Integer
    columns with 4-30 unique values are the ones most often nominal codes; with
    2 or 3 values marking makes little difference, and above 30 counts,
    amounts and per-row IDs dominate, where marking can cost a lot, so they are
    left to the agent. Float columns count when every non-null value is integral:
    an integer code column with missing values is float in pandas, and those
    are precisely the codes that need marking. The injected `fold` split
    column is never a feature.
    """
    cols = []
    for c in X.columns:
        if str(c).lower() == "fold":
            continue
        s = X[c]
        if pd.api.types.is_integer_dtype(s):
            values = s.dropna()
        elif pd.api.types.is_float_dtype(s):
            values = s.dropna()
            if values.empty or not (values % 1 == 0).all():
                continue
        else:
            continue
        if 4 <= values.nunique() <= 30:
            cols.append(str(c))
    return cols


def _literal(value: object) -> str:
    """`value` as Python source for train.py: a string in double quotes, else repr."""
    return json.dumps(value) if isinstance(value, str) else repr(value)


# The names the multi-table train.py binds itself; a table named so would rebind one.
_TRAIN_PY_NAMES = frozenset(
    {
        "pd",
        "Pipeline",
        "ExtraTablesTransformer",
        "evaluate",
        "get_model",
        "load_table",
        "extra_tables",
        "join_keys",
        "pipeline",
    }
)


def check_table_name(name: str) -> None:
    """Refuse an extra table name that train.py cannot use as a variable."""
    if (
        not name.isidentifier()
        or keyword.iskeyword(name)
        or name in _TRAIN_PY_NAMES
        or name in dir(builtins)
    ):
        raise ValueError(
            f"extra table name {name!r}: train.py names a variable after each "
            "table, so it must be a Python identifier that is not a keyword, a "
            f"builtin or one of {', '.join(sorted(_TRAIN_PY_NAMES))}"
        )


def check_table_keys(
    X: pd.DataFrame, tables: dict[str, pd.DataFrame], keys: object
) -> None:
    """Refuse a join key that does not join the rows to its table.

    It must be a column of both, and they must share a value: a key whose values
    differ in kind (`1` and `"001"`) would leave the table empty in every fold.
    """
    if keys is None:
        return
    if not isinstance(keys, dict):
        raise ValueError(f"table_keys must map table names to columns, not {keys!r}")
    for name, key in keys.items():
        if name not in tables:
            raise ValueError(f"table_keys names {name!r}, which is not a lookup table")
        if not isinstance(key, str):
            raise ValueError(f"the join key of table {name!r} must be a column name")
        table = tables[name]
        for frame, what in ((X, "the main table"), (table, f"table {name!r}")):
            if key not in frame.columns:
                raise ValueError(
                    f"join key {key!r} of table {name!r} is not a column of {what}"
                )
        if len(table) and not table[key].isin(X[key]).any():
            raise ValueError(
                f"join key {key!r} of table {name!r}: no value in the table is one "
                "of the main table's"
            )


def _model_call(model_name: str, kwargs: dict) -> str:
    """`get_model(...)` with these arguments as train.py source, one per line."""
    if not kwargs:
        return f'get_model("{model_name}")'
    args = "".join(f"        {k}={_source(v, 8)},\n" for k, v in kwargs.items())
    return f'get_model(\n        "{model_name}",\n{args}    )'


def _source(value: object, indent: int) -> str:
    """`value` as train.py source: on one line if it fits, else an item per line."""
    if isinstance(value, dict):
        items = [f"{_literal(k)}: {_source(v, indent + 4)}" for k, v in value.items()]
        ends = "{}"
    elif isinstance(value, list):
        items = [_source(v, indent + 4) for v in value]
        ends = "[]"
    else:
        return _literal(value)
    flat = ends[0] + ", ".join(items) + ends[1]
    if indent + len(flat) <= 88 and "\n" not in flat:
        return flat
    pad = " " * (indent + 4)
    return (
        f"{ends[0]}\n"
        + "".join(f"{pad}{item},\n" for item in items)
        + " " * indent
        + ends[1]
    )


# ---------------------------------------------------------------------------
# train.py templates
# ---------------------------------------------------------------------------

_TRAIN_PY_TEMPLATE = '''\
"""Experiment template."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

pipeline = Pipeline([
    ("model", {model}),
])

evaluate(
    pipeline,
    data_path="{data_path}",
    target={target},
    task={task},
    metric={metric},{custom_metric_line}{postprocess_line}
    experiment_name={experiment_name},
    description={description},{based_on_line}
{cv_args}
    timeout={timeout},
)
'''

_TRAIN_PY_MULTI_TABLE_TEMPLATE = '''\
"""Experiment template (multi-table).

Extra tables are available via ExtraTablesTransformer. Subclass it
and override build_features() to engineer features from lookup tables:

    from autofit.core import ExtraTablesTransformer

    class MyFeatures(ExtraTablesTransformer):
        def build_features(self, X, extra_tables):
            table = extra_tables["{first_extra_name}"]
            ...  # join a keyed table on its key; learn from a reference table whole
            return features

    pipeline = Pipeline([
        ("features", MyFeatures(extra_tables=extra_tables, join_keys=join_keys)),
        ("model", get_model("{model_name}")),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment. Always pass
join_keys=join_keys: a keyed table then reaches build_features() with only
the rows of the entities being transformed.
"""
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
{extra_table_loads}
extra_tables = {extra_tables_dict}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {join_keys_dict}

pipeline = Pipeline([
    ("model", {model}),
])

evaluate(
    pipeline,
    data_path="{data_path}",
    target={target},
    task={task},
    metric={metric},{custom_metric_line}{postprocess_line}
    experiment_name={experiment_name},
    description={description},{based_on_line}
{cv_args}
    timeout={timeout},
)
'''


_CLAUDE_MD_TEMPLATE = """\
Read and follow the instructions in `program.md` before doing anything else.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_table_descriptions(tables: dict[str, pd.DataFrame]) -> str:
    """Build a markdown description of available tables for program.md."""
    parts = []
    for name, df in tables.items():
        cols = ", ".join(f"`{c}`" for c in df.columns)
        parts.append(
            f"### `{name}` ({df.shape[0]} rows x {df.shape[1]} cols)\nColumns: {cols}\n"
        )
    return "\n".join(parts)


def _resolve_model(task: str) -> tuple[str, str]:
    """Return (model_name, model_display) for a task."""
    if task == "regression":
        return "tabpfn-regressor", "TabPFN Regressor"
    return "tabpfn", "TabPFN"


def _build_datetime_section(datetime_columns: dict[str, list[str]] | None) -> str:
    """Render the datetime-columns section of program.md, or empty if none."""
    entries = {name: cols for name, cols in (datetime_columns or {}).items() if cols}
    if not entries:
        return ""
    lines = "\n".join(
        f"- `{name}`: " + ", ".join(f"`{c}`" for c in cols)
        for name, cols in entries.items()
    )
    return (
        "\n## Datetime Columns\n"
        "These columns hold datetimes/timedeltas, serialized as strings "
        "(ISO 8601 for datetimes):\n"
        f"{lines}\n\n"
        "Parse them inside a transformer — "
        '`pd.to_datetime(col, format="ISO8601")` (timedeltas with '
        "`pd.to_timedelta`) — and extract features from the parsed values; "
        "raw date strings are opaque categoricals to TabPFN. See Feature "
        "Engineering Patterns below.\n"
    )


def _build_table_roles(
    extra_tables: dict[str, pd.DataFrame], join_keys: dict[str, str]
) -> str:
    """One line per table: the key it joins on, or that it is reference data."""
    lines = []
    for name in extra_tables:
        key = join_keys.get(name)
        lines.append(
            f"- `{name}` joins to the rows on `{key}`."
            if key
            else f"- `{name}` has no key: reference rows that do not join to the "
            "rows, such as the original dataset a synthetic table was made from. "
            "Learn from all of it (per-value target rates or statistics over a "
            "column it shares with `train.csv`), without merging by row."
        )
    return "\n".join(lines) + "\n"


def _build_multi_table_section(
    extra_tables: dict[str, pd.DataFrame], join_keys: dict[str, str]
) -> str:
    """Build the multi-table guidance section for program.md."""
    table_names = ", ".join(f"`{n}`" for n in extra_tables)
    key = next(iter(join_keys.values()), "key")
    return (
        "\n## Multi-Table Data\n"
        "`train.csv` contains the primary entity table. Additional lookup\n"
        f"tables ({table_names}) are loaded in `train.py` and available\n"
        "via `ExtraTablesTransformer`.\n\n"
        f"{_build_table_roles(extra_tables, join_keys)}\n"
        f"{_build_table_descriptions(extra_tables)}\n"
        "### How to use extra tables\n\n"
        "Subclass `ExtraTablesTransformer` and override `build_features()`:\n"
        "```python\n"
        "from autofit.core import ExtraTablesTransformer\n\n"
        "class MyFeatures(ExtraTablesTransformer):\n"
        "    def build_features(self, X, extra_tables):\n"
        "        tbl = extra_tables['...']\n"
        f"        agg = tbl.groupby('{key}').agg(...).reset_index()\n"
        f"        return X.merge(agg, on='{key}', how='left').fillna(0)\n\n"
        "pipeline = Pipeline([\n"
        "    ('features', MyFeatures(extra_tables=extra_tables, "
        "join_keys=join_keys)),\n"
        "    ('model', get_model(...)),\n"
        "])\n"
        "```\n"
        "The extra tables are stored inside the transformer and survive\n"
        "`clone()` during CV. Always pass `join_keys=join_keys` (defined in\n"
        "`train.py`): each keyed table then reaches `build_features()` with\n"
        "only the rows of the entities in the `X` it is given, so a fold's\n"
        "training rows never learn from its validation rows' records. A\n"
        "reference table (no key) arrives whole.\n\n"
        "### Feature engineering patterns for multi-table data\n\n"
        "Use **Deep Feature Synthesis** — aggregate linked records using "
        "many functions, then stack for multi-hop depth.\n\n"
        "**Important:** While the table stays under the recommended 6,000 "
        "columns, do NOT apply dimensionality reduction (PCA, feature "
        "selection) to engineered features — TabPFN copes well with "
        "uninformative features.\n\n"
        "**1. Numeric aggregation:** `groupby(key).agg(mean, std, sum, min, max, count)`\n\n"
        "**2. Categorical aggregation:** `nunique`, mode, proportion features\n\n"
        "**3. Multi-hop:** If C links to B links to A, aggregate C->B then B->A\n\n"
        "**4. Temporal:** Recency, frequency in windows, inter-event timing\n\n"
        "**5. Existence:** Whether any linked records exist\n\n"
        "Start with rich depth-1 aggregation across all extra tables, "
        "then add multi-hop and temporal features.\n"
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def setup_working_directory(
    working_dir: Path,
    X: pd.DataFrame | dict[str, pd.DataFrame],
    y: pd.Series | pd.DataFrame,
    *,
    target: str | list[str] = "target",
    task: str = "classification",
    metric: str = "roc_auc",
    single_fold: bool = False,
    n_repeats: int | str = 1,
    n_splits: int = 8,
    timeout: int = 1800,
    context: str | None = None,
    custom_metric_path: str | None = None,
    custom_metric_info: dict | None = None,
    postprocess: str | None = None,
    extra_tables: dict[str, pd.DataFrame] | None = None,
    table_keys: dict[str, str] | None = None,
    datetime_columns: dict[str, list[str]] | None = None,
    max_iterations: int = 20,
    use_portfolio: bool = True,
    test_set: bool = False,
) -> tuple[str, float]:
    """Set up a working directory, create a session, and run the baseline.

    `test_set`: the session has a fixed test set, so the steps' `fit()` may also
    read the rows to predict (`unlabeled_rows`): each fold's validation rows in
    cross-validation, the test set in the final model.

    `table_keys`: the column each lookup table joins to the rows on; a table
    without one is reference data, passed whole to the agent's steps.

    Returns (session_dir, baseline_score).
    """
    working_dir = Path(working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)

    model_name, model_display = _resolve_model(task)

    if isinstance(target, list):
        target_cols = target
    elif isinstance(y, pd.DataFrame):
        target_cols = list(y.columns)
    else:
        target_cols = [target]

    # Values from the user's data and config go into train.py as Python literals
    # (`_literal`), never between hand-written quotes: a column named `a"b` must
    # not end the string and run as code.
    target_for_template = _literal(target)

    custom_metric_line = ""
    if custom_metric_path:
        custom_metric_line = (
            f"\n    custom_metric_path={_literal(str(custom_metric_path))},"
        )
    postprocess_line = (
        f"\n    postprocess={_literal(postprocess)}," if postprocess else ""
    )

    if isinstance(X, dict):
        from autofit.core.autofit import Autofit

        X, extra_tables, _ = Autofit._split_primary_and_extras(X, y)

    data_path = working_dir / "train.csv"
    df = X.copy()
    if isinstance(y, pd.DataFrame):
        for col in y.columns:
            df[col] = y[col].values
    else:
        df[target_cols[0]] = y.values
    df.to_csv(data_path, index=False)

    if extra_tables:
        data_dir = working_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for name, tbl in extra_tables.items():
            tbl.to_csv(data_dir / f"{name}.csv", index=False)

    session_dir = new_session(prefix=str(working_dir / "experiments"))

    # CV setup is locked for the entire session. evaluate() reads this file
    # and rejects any call whose CV args differ — agents must not change it.
    # A `fold` column in the data sets the folds: the counts and the shuffle's
    # seed do not apply, so they are not recorded or written into train.py.
    predefined = isinstance(X, pd.DataFrame) and any(
        str(c).lower() == "fold" for c in X.columns
    )
    cv_config = {
        "n_splits": None if predefined else n_splits,
        "n_repeats": None if predefined else n_repeats,
        "single_fold": single_fold,
        # `evaluate()`'s default seed of the fold shuffle; `train.py` passes none.
        "random_state": None if predefined else 42,
    }
    if test_set:
        cv_config["test_set"] = True
    if extra_tables:
        # The tables' join keys are locked too: a keyed table passed whole lets
        # a fold's steps see the validation rows' entities.
        cv_config["join_keys"] = dict(table_keys or {})
    cv_args = f"    single_fold={single_fold},\n" + (
        "    # The folds come from the data's `fold` column."
        if predefined
        else f"    n_repeats={n_repeats!r},\n    n_splits={n_splits},"
    )
    (Path(session_dir) / "_cv_config.json").write_text(json.dumps(cv_config))

    if custom_metric_info is not None:
        greater_is_better = bool(custom_metric_info.get("greater_is_better", True))
    else:
        greater_is_better = metric not in LOWER_IS_BETTER

    budget = {
        "max_iterations": max_iterations,
        "metric": metric,
        "greater_is_better": greater_is_better,
    }
    if custom_metric_path:
        # `evaluate()` refuses any other metric file than this one, by its hash;
        # the file sits in the working dir, where `session_metric` finds it.
        budget |= {
            "metric_file": Path(custom_metric_path).name,
            "metric_sha256": file_sha256(custom_metric_path),
        }
        if custom_metric_info and custom_metric_info.get("description"):
            budget["metric_description"] = custom_metric_info["description"]
    if postprocess:
        # `evaluate()` refuses a run with another step than this one.
        budget["postprocess"] = postprocess
    elif (custom_metric_info or {}).get("postprocess"):
        # Locked with the file's hash; noted for the report.
        budget["metric_postprocess"] = True

    template_args: dict = {
        # Relative: `evaluate()` anchors it to the working directory, and the
        # agent copies this line into every experiment script.
        "data_path": data_path.name,
        "target": target_for_template,
        "task": _literal(task),
        "metric": _literal(metric),
        "custom_metric_line": custom_metric_line,
        "postprocess_line": postprocess_line,
        "cv_args": cv_args,
        "timeout": timeout,
        "model_name": model_name,
    }
    template = _TRAIN_PY_TEMPLATE
    if extra_tables:
        load_lines = []
        dict_items = []
        first_extra_name = next(iter(extra_tables))
        for name in extra_tables:
            check_table_name(name)
            path = str(working_dir / "data" / f"{name}.csv")
            load_lines.append(f"{name} = load_table({_literal(path)})")
            dict_items.append(f"{_literal(name)}: {name}")

        template = _TRAIN_PY_MULTI_TABLE_TEMPLATE
        template_args |= {
            "first_extra_name": first_extra_name,
            "extra_table_loads": "\n".join(load_lines),
            "extra_tables_dict": "{" + ", ".join(dict_items) + "}",
            "join_keys_dict": json.dumps(table_keys or {}),
        }

    def train_py(
        name: str, description: str, model_kwargs: dict, based_on: str | None
    ) -> str:
        """The template with this model's arguments, name and description."""
        return template.format(
            **template_args,
            model=_model_call(model_name, model_kwargs),
            experiment_name=_literal(name),
            description=_literal(description),
            based_on_line=f"\n    based_on={_literal(based_on)}," if based_on else "",
        )

    (working_dir / "train.py").write_text(
        train_py("baseline", "Baseline, no preprocessing", {}, None)
    )

    pipeline = Pipeline([("model", get_model(model_name, random_state=_SETUP_SEED))])
    log_path = str(Path(session_dir) / "experiments.jsonl")

    baseline_dir = Path(session_dir) / "001_baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    result = evaluate(
        pipeline,
        data_path=str(data_path),
        target=target,
        task=task,
        metric=metric,
        custom_metric_path=custom_metric_path,
        postprocess=postprocess,
        experiment_name="baseline",
        description="Baseline, no preprocessing",
        experiment_dir=str(baseline_dir),
        experiments_dir=session_dir,
        log_path=log_path,
        single_fold=single_fold,
        n_repeats=n_repeats,
        n_splits=n_splits,
        timeout=timeout,
    )

    baseline_score = result.get("metrics", {}).get("score", 0.0)
    baseline_ok = result.get("status") == "success"

    # Attempted configs occupy experiment numbers; only successful ones are
    # documented as standard probes the agent can build on.
    portfolio_attempted = 0
    portfolio_rows: list[tuple[str, str]] = []
    # Not after a failed baseline: the portfolio varies the baseline's model on
    # the same table, so it would fail the same way, one full run at a time.
    if use_portfolio and baseline_ok and max_iterations >= _PORTFOLIO_MIN_ITERATIONS:
        preprocess_kwargs = {
            "inference_config": {
                "PREPROCESS_TRANSFORMS": _PORTFOLIO_PREPROCESS_TRANSFORMS
            }
        }
        configs: list[tuple[str, str, dict]] = [
            (
                "portfolio_preprocess",
                f"Portfolio: {MODEL_NAME}'s first two preprocessing pipelines "
                "only (none / safepower), "
                f"{N_ESTIMATORS // len(_PORTFOLIO_PREPROCESS_TRANSFORMS)} estimators "
                "each.",
                preprocess_kwargs,
            )
        ]
        if task == "regression":
            configs.append(
                (
                    "portfolio_target_safepower",
                    "Portfolio: power-transform the target (safepower), keeping "
                    "all default preprocessing pipelines.",
                    {
                        "inference_config": {
                            "REGRESSION_Y_PREPROCESS_TRANSFORMS": (
                                _PORTFOLIO_TARGET_TRANSFORMS
                            )
                        }
                    },
                )
            )
        auto_cats = _auto_categorical_columns(X) if isinstance(X, pd.DataFrame) else []
        if auto_cats:
            configs.append(
                (
                    "portfolio_autocat",
                    "Portfolio: mark integer code columns as categorical: "
                    f"{auto_cats}.",
                    {"categorical_features": auto_cats},
                )
            )

        def run_config(index: int, name: str, description: str, kwargs: dict) -> dict:
            exp_dirname = f"{index:03d}_{name}"
            exp_dir = Path(session_dir) / exp_dirname
            exp_dir.mkdir(parents=True, exist_ok=True)
            # Not run: the script that does what this run does, but for its
            # fixed seed, for its diff and for the agent to start from.
            (exp_dir / "train.py").write_text(
                train_py(name, description, kwargs, "baseline")
            )
            model = get_model(model_name, random_state=_SETUP_SEED + index, **kwargs)
            # Running, like the agent's experiments: a stop names it as dropped.
            marker = steering.mark_running(exp_dir / "train.py")
            try:
                # Unlike the baseline, which the fit needs as its fallback model.
                with hooks.stoppable():
                    result = evaluate(
                        Pipeline([("model", model)]),
                        data_path=str(data_path),
                        target=target,
                        task=task,
                        metric=metric,
                        custom_metric_path=custom_metric_path,
                        postprocess=postprocess,
                        experiment_name=name,
                        description=description,
                        experiment_dir=str(exp_dir),
                        experiments_dir=session_dir,
                        log_path=log_path,
                        single_fold=single_fold,
                        n_repeats=n_repeats,
                        n_splits=n_splits,
                        timeout=timeout,
                    )
            except hooks.Stopped:
                print(f"[Autofit] Stopped: {exp_dirname} is dropped, unscored.")
                return {}
            finally:
                marker.unlink(missing_ok=True)
            if result.get("status") == "success":
                portfolio_rows.append((exp_dirname, description))
            return result

        refused = False  # the token limit, or the user's endpoint, refused a run

        def held() -> bool:
            """The setup's probes are optional: none after a stop or at a limit."""
            limit = steering.read_control(working_dir).get("limit")
            return refused or hooks.stop_requested() or bool(limit)

        winners: list[tuple[str, dict]] = []
        for i, (name, description, model_kwargs) in enumerate(configs, start=2):
            if held():
                break
            portfolio_attempted += 1
            result = run_config(i, name, description, model_kwargs)
            error = str(result.get("metrics", {}).get("error") or "")
            # Out of tokens, or the user's endpoint failing: no more probes.
            refused = error.startswith(
                (f"{UsageLimitReached.__name__}: ", "EndpointError: ")
            )
            score = result.get("metrics", {}).get("score")
            if result.get("status") == "success" and baseline_ok and score is not None:
                beats = (
                    score > baseline_score
                    if greater_is_better
                    else score < baseline_score
                )
                if beats:
                    winners.append((name, model_kwargs))

        # Evidence-gated combination: when two or more single-lever probes beat
        # the baseline, run one more config merging exactly those levers.
        if len(winners) >= 2 and not held():
            merged: dict = {}
            for _, kwargs in winners:
                for key, value in kwargs.items():
                    if key == "inference_config":
                        merged.setdefault(key, {}).update(value)
                    else:
                        merged[key] = value
            lever_names = " + ".join(name for name, _ in winners)
            portfolio_attempted += 1
            run_config(
                len(configs) + 2,
                "portfolio_combo",
                f"Portfolio: combination of the probes that beat the baseline "
                f"({lever_names}).",
                merged,
            )

    # Written only now: the budget (max_iterations) gates the agent's
    # experiments, and a `_check_budget` raise mid-baseline/portfolio would abort
    # the whole setup.
    (Path(session_dir) / "_budget.json").write_text(json.dumps(budget))

    if portfolio_attempted:
        last = portfolio_attempted + 1
        numbering_line = (
            f"the baseline and portfolio runs occupy `001`-`{last:03d}`, so your "
            f"first is `{last + 1:03d}_<name>`, then `{last + 2:03d}_...`, and so on."
            + _NEXT_NUMBER
        )
    else:
        numbering_line = (
            "the baseline is `001`, so your first is `002_<name>`, then "
            "`003_...`, and so on." + _NEXT_NUMBER
        )
    if portfolio_rows:
        bullets = "\n".join(f"- `{d}`: {desc}" for d, desc in portfolio_rows)
        portfolio_section = (
            "\n## Portfolio Experiments (already run)\n"
            "Standard probes were evaluated automatically after the baseline — "
            "see the leaderboard:\n"
            f"{bullets}\n"
            "Build on the ones that beat the baseline and move away from the ones "
            "that did not. Do NOT run blind generic preprocessing mixes or "
            "blanket categorical marking: change a TabPFN setting or the marked "
            "column set only with a data-grounded reason (see the guidance), and "
            "spend most of your budget on dataset-specific, schema-grounded "
            "ideas.\n"
        )
    else:
        portfolio_section = ""

    context_section = ""
    if context:
        (working_dir / "context.md").write_text(context)
        context_section = (
            "\n## Context\n"
            "What the user told Autofit about this task (the goal, what a row "
            "is, what the columns mean) comes as their message in your first "
            "prompt; use it. `context.md` holds a copy to look things up in; the "
            "message is what counts.\n"
        )

    multi_table_section = ""
    if extra_tables:
        multi_table_section = _build_multi_table_section(extra_tables, table_keys or {})

    datetime_section = _build_datetime_section(datetime_columns)

    has_fold_col = isinstance(X, pd.DataFrame) and any(
        str(c).lower() == "fold" for c in X.columns
    )
    fold_section = ""
    if has_fold_col:
        fold_section = (
            "\n## Cross-Validation\n"
            "The data has a `fold` column. `evaluate()` uses it directly: rows with "
            "the same `fold` value form one validation fold (values `0, 1, 2, ...`), "
            "and any negative value (e.g. `-1`) is pinned to train. The column is "
            "auto-dropped before fitting, so do not reference it as a feature.\n"
        )

    custom_metric_section = ""
    if custom_metric_info:
        direction = (
            "higher is better"
            if custom_metric_info.get("greater_is_better", True)
            else "lower is better"
        )
        description = custom_metric_info.get("description")
        custom_metric_section = (
            f"\n## Custom Metric\n"
            f"This problem uses a custom metric: **{custom_metric_info['name']}**\n"
            + (f"- What it measures: {description}\n" if description else "")
            + f"- Direction: {direction}\n"
            "- The metric is pre-configured in `evaluate()` via `custom_metric_path`.\n"
            "- You do not need to import or define the metric yourself.\n"
            "- It is locked for the session: do not change `metric`, "
            "`custom_metric_path` or the metric file; `evaluate()` refuses a run "
            "that does.\n"
        )

    postprocess_section = ""
    step = describe(postprocess, bool((custom_metric_info or {}).get("postprocess")))
    if step:
        postprocess_section = (
            "\n## Post-processing\n"
            f"Every score in this session comes after a post-processing step: {step}. "
            "`evaluate()` fits it on each experiment's out-of-fold predictions, and "
            "the ensemble on each blend it tries, before the metric scores them; the "
            "final model fits it on its own out-of-fold predictions and applies it "
            "to new rows. So leave the model's raw predictions as they are: do not "
            "round, clip, threshold or calibrate them in the pipeline. "
            + (
                "It is set in `evaluate()` via `postprocess`: do not change it.\n"
                if postprocess
                else "It is part of the metric file: do not change it.\n"
            )
        )

    metric_direction = ""
    if custom_metric_info:
        metric_direction = (
            " (higher is better)"
            if custom_metric_info.get("greater_is_better", True)
            else " (lower is better)"
        )
    elif metric in LOWER_IS_BETTER:
        metric_direction = " (lower is better)"

    from autofit.core.agent import BASH_TIMEOUT_SECONDS
    from autofit.core.worker import RUNNER_NAME, write_runner

    write_runner(working_dir)
    session_rel = Path(session_dir).name
    run_step = (
        f"3. Run it synchronously with the Bash tool, without a `timeout` (the "
        f"default already waits {BASH_TIMEOUT_SECONDS // 60} minutes):\n"
        f"   `python {RUNNER_NAME} {session_rel}/NNN_<name>/train.py`\n"
        f"   - That path is the script you just wrote, relative to this "
        f"working directory — pass it exactly in that short form.\n"
        f"   - It runs the script the way `python train.py` would and writes "
        f"a record to experiments.jsonl, also when the script fails early.\n"
        f"   - This window is long enough to wait through full CV; "
        f"`evaluate()` enforces its own per-fold cap so a single stuck fold "
        f'still errors out cleanly with a `status="error"` record.\n'
        f"   - **Do NOT poll** for completion. Wait for the bash call to "
        f"return, then review the result (step 4)."
    )

    program_md = _PROGRAM_MD_TEMPLATE.format(
        working_dir=working_dir,
        session_rel=session_rel,
        target=target_for_template,
        task=task,
        metric=metric,
        metric_direction=metric_direction,
        baseline_score=baseline_score,
        portfolio_section=portfolio_section,
        numbering_line=numbering_line,
        model_name=model_name,
        model_display=model_display,
        context_section=context_section,
        multi_table_section=multi_table_section,
        datetime_section=datetime_section,
        custom_metric_section=custom_metric_section
        + postprocess_section
        + fold_section,
        run_step=run_step,
        max_features_per_estimator=MAX_FEATURES_PER_ESTIMATOR,
        row_rule=_TEST_SET_RULE if test_set else _ROW_RULE,
    )
    (working_dir / "program.md").write_text(program_md)
    (working_dir / "CLAUDE.md").write_text(_CLAUDE_MD_TEMPLATE)

    guidance_src = Path(__file__).parent / "guidance"
    guidance_dst = working_dir / "guidance"
    if guidance_src.exists() and not guidance_dst.exists():
        shutil.copytree(guidance_src, guidance_dst)

    return session_dir, baseline_score
