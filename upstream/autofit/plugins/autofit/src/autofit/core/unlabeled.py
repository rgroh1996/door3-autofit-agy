"""The rows a pipeline will predict, without their target, for its steps' `fit()`.

In a session with a fixed test set (`test_set`), a step may learn statistics
from the rows it will predict as well as from its training rows: counts,
groupings, how rare a value is. `unlabeled_rows()` hands them to `fit()`:

- in each cross-validation fold, the fold's validation rows, so the score
  shows what statistics from rows without a target add;
- in the final model, the session's test set.

Their target is never there, and they are never training rows for the model.
Outside such a session, and outside a fit, it returns None.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import pandas as pd

_ROWS: ContextVar[pd.DataFrame | None] = ContextVar("unlabeled_rows", default=None)


def unlabeled_rows() -> pd.DataFrame | None:
    """The rows this fit's pipeline will predict, without the target; or None.

    Call it in a step's `fit()`. It holds the same columns as the training rows
    `fit()` gets. Use it for statistics over training and predicted rows
    together; never as training rows. Each call returns a copy, so changing it
    leaves the rows that are scored or predicted as they are.
    """
    rows = _ROWS.get()
    return None if rows is None else rows.copy()


@contextmanager
def providing(rows: pd.DataFrame | None) -> Iterator[None]:
    """`unlabeled_rows()` returns `rows` inside this block (this thread only)."""
    token = _ROWS.set(rows)
    try:
        yield
    finally:
        _ROWS.reset(token)
