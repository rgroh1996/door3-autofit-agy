"""Tests for autofit.core.usage: the TabPFN API's token budget."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from tabpfn_client.client import ServiceClient

from autofit.core import models, usage
from autofit.core.usage import TokensLeft, experiment_tokens, tokens_left

_DAY = "2026-11-28 00:00:00 UTC"
_MONTH = "2026-12-01 00:00:00 UTC"


@pytest.fixture(autouse=True)
def _no_client_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    import tabpfn_client.config

    monkeypatch.setattr(usage, "_authorize_newest", lambda: None)
    monkeypatch.setattr(tabpfn_client.config, "get_access_token", lambda: "t")


def _usage(**fields: object) -> dict:
    """`get_api_usage`'s answer: 5M a day, 20M a month."""
    return {
        "daily_usage": 0,
        "daily_limit": 5_000_000,
        "daily_reset_time": _DAY,
        "monthly_usage": 0,
        "monthly_limit": 20_000_000,
        "monthly_reset_time": _MONTH,
        **fields,
    }


def _answer(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    def call(*args: object, **kwargs: object) -> object:
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(ServiceClient, name, call)


def _quotes(monkeypatch: pytest.MonkeyPatch, per_row: int) -> list:
    """`estimate_cost` faked: `per_row` tokens per predicted row; the requests."""
    asked: list = []

    def quote(request: object, access_token: object = None) -> SimpleNamespace:
        asked.append(request)
        return SimpleNamespace(estimated_cost=per_row * request.test_rows)

    monkeypatch.setattr(ServiceClient, "estimate_cost", quote)
    return asked


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {"daily_usage": 4_000_000},
            TokensLeft(1_000_000, "daily", _DAY, 5_000_000),
        ),
        (  # after the month resets, a day still holds 5M at most
            {"monthly_usage": 19_500_000},
            TokensLeft(500_000, "monthly", _MONTH, 5_000_000),
        ),
        (
            {"daily_limit": -1, "monthly_usage": 21_000_000},
            TokensLeft(0, "monthly", _MONTH, 20_000_000),
        ),
        (  # the token fields, where the server sends them, come first
            {"daily_tokens_used": 4_500_000, "daily_token_limit": 6_000_000},
            TokensLeft(1_500_000, "daily", _DAY, 6_000_000),
        ),
        (  # both used up: the month waits longer, and a day gives 5M after it
            {"daily_usage": 5_000_000, "monthly_usage": 20_000_000},
            TokensLeft(0, "monthly", _MONTH, 5_000_000),
        ),
        (  # the day used up: after it resets, the month has 200,000 left
            {"daily_usage": 5_000_000, "monthly_usage": 19_800_000},
            TokensLeft(0, "daily", _DAY, 200_000),
        ),
        (  # the month used up, the day not
            {"daily_usage": 1_000_000, "monthly_usage": 20_000_000},
            TokensLeft(0, "monthly", _MONTH, 5_000_000),
        ),
    ],
)
def test__tokens_left__daily_and_monthly__the_tighter_one(
    fields: dict, expected: TokensLeft, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, "get_api_usage", _usage(**fields))

    assert tokens_left() == expected


def test__tokens_left__no_limit__none_left(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, "get_api_usage", _usage(daily_limit=-1, monthly_limit=-1))

    assert tokens_left() == TokensLeft(None, None, None)


@pytest.mark.parametrize(
    "answer",
    [
        RuntimeError("[HTTP 500]"),
        {"current_usage": 3},  # an older server
        # No daily limit, and the monthly one unreadable: not "no limit".
        _usage(daily_limit=-1, monthly_usage=None),
    ],
)
def test__tokens_left__no_answer__none(
    answer: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, "get_api_usage", answer)

    assert tokens_left() is None


@pytest.mark.parametrize(("saved", "used"), [("tok-new", "tok-new"), ("", "tok-old")])
def test__tokens_left__signed_in_anew__asks_with_the_new_token(
    monkeypatch: pytest.MonkeyPatch, saved: str, used: str
) -> None:
    # A long-running process (the MCP server) asked with the old sign-in; the
    # user signed in again since. A missing saved token keeps the one in use.
    monkeypatch.setattr(usage, "_authorize_newest", models._authorize_newest)
    handed: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", handed.append)
    monkeypatch.setattr(models, "_token_in_use", "tok-old")
    monkeypatch.setattr(models, "tabpfn_token", lambda: saved or None)
    _answer(monkeypatch, "get_api_usage", _usage())

    assert tokens_left() is not None
    assert models._token_in_use == used
    assert handed == ([used] if used != "tok-old" else [])


def test__tokens_left__tabpfn_token_refused__asks_again_with_the_sign_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The MCP server never fits: its questions about the account must switch to
    # the sign-in themselves, or the budget and the quotes are lost.
    monkeypatch.setattr(usage, "_authorize_newest", models._authorize_newest)
    handed: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", handed.append)
    monkeypatch.setattr(models, "_token_in_use", None)
    monkeypatch.setenv("TABPFN_TOKEN", "tok-env")
    (tmp_path / "login").write_text("tok-saved\n")
    monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login"))
    asked: list[str] = []

    def get_api_usage(access_token: object = None) -> object:
        asked.append(models._token_in_use)
        if models._token_in_use == "tok-env":
            raise RuntimeError("Fail to call get_api_usage: [HTTP 401] Invalid token.")
        return _usage()

    monkeypatch.setattr(ServiceClient, "get_api_usage", get_api_usage)

    assert tokens_left() is not None
    assert asked == ["tok-env", "tok-saved"] and handed == ["tok-env", "tok-saved"]
    # Asked again: the sign-in at once.
    assert tokens_left() is not None
    assert asked[2:] == ["tok-saved"]


@pytest.mark.parametrize(("elapsed", "second"), [(4.0, 6.0), (11.0, None)])
def test__ask__a_401_retried_within_the_same_time_limit(
    monkeypatch: pytest.MonkeyPatch, elapsed: float, second: float | None
) -> None:
    # `_TIMEOUT_S` bounds the whole question: the retry has what is left of it.
    monkeypatch.setattr(usage, "_TIMEOUT_S", 10.0)
    monkeypatch.setattr(models, "_reauthorize", lambda used: True)
    clock = iter([0.0, elapsed])
    monkeypatch.setattr(usage.time, "monotonic", lambda: next(clock))
    limits: list[float] = []

    def within(timeout_s: float, call: object) -> str:
        limits.append(timeout_s)
        if len(limits) == 1:
            raise RuntimeError("Fail to call get_api_usage: [HTTP 401] Invalid token.")
        return "answer"

    monkeypatch.setattr(usage, "_within", within)

    assert usage._ask(lambda: None) == ("answer" if second else None)
    assert limits == [10.0, *([second] if second else [])]


def test__experiment_tokens__each_fold_size_quoted_once__summed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _quotes(monkeypatch, per_row=10)

    # Three repeats of 8 equal folds, then a fold of another size.
    assert experiment_tokens(1000, 12, [125] * 24 + [200]) == 10 * (125 * 24 + 200)
    shapes = sorted((r.train_rows, r.test_rows, r.raw_columns) for r in asked)
    assert shapes == [(800, 200, 12), (875, 125, 12)]


def test__experiment_tokens__many_fold_sizes__close_ones_share_a_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _quotes(monkeypatch, per_row=10)
    lock, running, most = threading.Lock(), [0], [0]
    quote = ServiceClient.estimate_cost

    def counted(request: object, access_token: object = None) -> object:
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        try:
            return quote(request, access_token)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(ServiceClient, "estimate_cost", counted)
    # Predefined folds of 30 sizes: the first quoted exactly, the rest rounded.
    held_out = [1_234] + [2_000 + 7 * i for i in range(29)]

    assert experiment_tokens(100_000, 12, held_out) is not None
    sizes = sorted(r.test_rows for r in asked)
    assert sizes[0] == 1_234 and len(sizes) == len(set(sizes)) < len(held_out)
    assert all(n % 100 == 0 for n in sizes[1:])
    assert most[0] <= usage._MAX_QUOTES
    request = asked[0]
    assert request.n_estimators == 4 and str(request.operation.value) == "predict"
    assert str(getattr(request.model_version, "value", request.model_version)) == "v4"


@pytest.mark.parametrize(
    "answer", [RuntimeError("[HTTP 404]"), SimpleNamespace(estimated_cost=None)]
)
def test__experiment_tokens__no_quote__none(
    answer: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, "estimate_cost", answer)

    assert experiment_tokens(1000, 12, [125] * 8) is None


def test__ask__no_answer_in_time__none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(usage, "_TIMEOUT_S", 0.05)
    release = threading.Event()

    def slow(*args: object, **kwargs: object) -> dict:
        release.wait(5)
        return _usage()

    monkeypatch.setattr(ServiceClient, "get_api_usage", slow)
    try:
        assert tokens_left() is None
    finally:
        release.set()


@pytest.mark.parametrize(
    ("left", "budget", "fit"),
    [(10_000, 20, 10), (0, 20, 0), (None, 20, None)],
)
def test__budget_fit__what_the_budget_takes_of_what_is_left(
    left: int | None, budget: int, fit: int | None
) -> None:
    out = usage.budget_fit(1_000, TokensLeft(left, "daily", _DAY, 50_000), budget)

    assert out == {
        "budget": budget,
        "tokens_per_experiment": 1_000,
        "tokens_for_budget": 1_000 * budget,
        "tokens_left": left,
        "after_reset": 50_000,
        "period": "daily",
        "resets": _DAY,
        "experiments_that_fit": fit,
    }


@pytest.mark.parametrize(
    ("per", "left"), [(None, TokensLeft(10_000, "daily", _DAY)), (1_000, None)]
)
def test__budget_fit__the_api_cannot_tell__none(
    per: int | None, left: TokensLeft | None
) -> None:
    assert usage.budget_fit(per, left, 20) is None


# One fold of 100 rows takes 1,000 tokens (10 a row): 8 folds take 8,000.
@pytest.mark.parametrize(
    ("left", "after_reset", "budget", "repeats", "fit_all", "fit_one", "advised"),
    [
        (200_000, 200_000, 20, 1, 25, 200, False),  # the budget fits on all folds
        (100_000, 200_000, 20, 1, 12, 100, True),  # it does not: one fold helps
        (100_000, 200_000, 20, 2, 6, 100, True),  # repeats take it again
        (300_000, 300_000, 20, 2, 18, 300, True),
        (100_000, 100_000, 10, 1, 12, 100, False),  # a smaller budget fits
        # Nothing left now: judged by what is left once the limit resets.
        (500, 200_000, 20, 1, 0, 0, False),
        (500, 100_000, 20, 1, 0, 0, True),
        (500, 500, 20, 1, 0, 0, False),  # not even one fold fits then
    ],
)
def test__fold_quote__budget_against_the_tokens_left__one_fold_when_it_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
    left: int,
    after_reset: int,
    budget: int,
    repeats: int,
    fit_all: int,
    fit_one: int,
    advised: bool,
) -> None:
    _quotes(monkeypatch, per_row=10)
    monkeypatch.setattr(
        usage, "tokens_left", lambda: TokensLeft(left, "daily", _DAY, after_reset)
    )

    out = usage.fold_quote(800, 50, [100] * 8 * repeats, budget)

    assert out is not None
    assert out["all_folds"]["tokens_per_experiment"] == 8_000 * repeats
    assert out["one_fold"]["tokens_per_experiment"] == 1_000
    fits = (
        out["all_folds"]["experiments_that_fit"],
        out["one_fold"]["experiments_that_fit"],
    )
    assert fits == (fit_all, fit_one)
    assert out["one_fold_advised"] is advised


def test__fold_quote__uneven_predefined_folds__each_by_its_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A time holdout: fold 0 is the latest fifth, the rest only trains.
    asked = _quotes(monkeypatch, per_row=10)
    monkeypatch.setattr(usage, "tokens_left", lambda: TokensLeft(None, None, None))

    out = usage.fold_quote(1_000, 5, [200], 20)

    assert [(r.train_rows, r.test_rows) for r in asked] == [(800, 200)]
    assert out is not None
    assert out["all_folds"]["tokens_per_experiment"] == 2_000
    assert out["all_folds"]["experiments_that_fit"] is None
    assert out["one_fold_advised"] is False  # no limit, and one fold already


@pytest.mark.parametrize(
    ("cost", "left"),
    [(None, TokensLeft(10_000, "daily", _DAY)), (10, None)],
)
def test__fold_quote__the_api_cannot_tell__none(
    monkeypatch: pytest.MonkeyPatch, cost: int | None, left: TokensLeft | None
) -> None:
    _answer(monkeypatch, "estimate_cost", SimpleNamespace(estimated_cost=cost))
    monkeypatch.setattr(usage, "tokens_left", lambda: left)

    assert usage.fold_quote(800, 50, [100] * 8, 20) is None
