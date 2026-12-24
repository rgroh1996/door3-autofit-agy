"""Tests for autofit.core.models."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from tabpfn_client.client import ServiceClient

import autofit.core.models as models
from autofit.core.models import (
    _CategoricalFeaturesMixin,
    _TabPFNClassifier,
    _TabPFNRegressor,
    get_model,
)
from autofit.prerequisites import tabpfn_token


class _StubBase:
    """Stand-in for a TabPFN estimator: records the indices seen at fit time.

    Avoids API calls so the categorical-resolution logic can be tested offline.
    """

    def __init__(self, categorical_features: list[str] | None = None) -> None:
        self.categorical_features = categorical_features
        self.categorical_features_indices: list[int] | None = None
        self.seen_indices: object = "UNSET"

    def fit(self, X: object, y: object, *args: object, **kwargs: object) -> "_StubBase":
        self.seen_indices = self._get_tabpfn_config()["categorical_features_indices"]
        return self

    def _get_tabpfn_config(self) -> dict:
        # As the API client does, at fit and at every predict.
        return {"categorical_features_indices": self.categorical_features_indices}


class _StubModel(_CategoricalFeaturesMixin, _StubBase):
    pass


def _frame() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame({"num": range(20), "cat": list(range(10)) * 2})
    y = pd.Series([0, 1] * 10)
    return X, y


def test__mixin__names__resolved_to_positions_at_fit() -> None:
    X, y = _frame()
    m = _StubModel(categorical_features=["cat"])
    m.fit(X, y)
    assert m.seen_indices == [1]


def test__mixin__reordered_columns__resolved_by_name() -> None:
    X, y = _frame()
    m = _StubModel(categorical_features=["cat"])
    m.fit(X[["cat", "num"]], y)  # 'cat' now at position 0
    assert m.seen_indices == [0]


def test__mixin__after_fit__parameter_unchanged_and_predict_sends_the_indices() -> None:
    X, y = _frame()
    m = _StubModel(categorical_features=["cat"])
    m.fit(X, y)
    assert m.categorical_features_indices is None  # clone-safe
    assert m._get_tabpfn_config()["categorical_features_indices"] == [1]
    assert m.categorical_features_indices is None


def test__mixin__missing_name__ignored_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X, y = _frame()
    m = _StubModel(categorical_features=["cat", "does_not_exist"])
    with caplog.at_level(logging.WARNING, logger="autofit.core.models"):
        m.fit(X, y)
    assert m.seen_indices == [1]
    assert any("does_not_exist" in r.message for r in caplog.records)


def test__mixin__ndarray_input__no_marking() -> None:
    X, y = _frame()
    m = _StubModel(categorical_features=["cat"])
    m.fit(X.to_numpy(), y)
    assert m.seen_indices is None


def test__mixin__no_categorical_features__no_marking() -> None:
    X, y = _frame()
    m = _StubModel(categorical_features=None)
    m.fit(X, y)
    assert m.seen_indices is None


def test__wrappers__categorical_features__preserved_by_clone() -> None:
    reg = _TabPFNRegressor(categorical_features=["a", "b"])
    assert reg.categorical_features == ["a", "b"]
    assert clone(reg).categorical_features == ["a", "b"]

    clf = _TabPFNClassifier(categorical_features=["a"])
    assert clf.categorical_features == ["a"]
    assert clone(clf).categorical_features == ["a"]


def test__regressor__output_type__kept_by_clone_and_not_sent_to_the_server() -> None:
    reg = get_model("tabpfn-regressor", output_type="median")

    assert clone(reg).output_type == "median"
    assert "output_type" not in reg._get_tabpfn_config().model_dump()


def test__regressor__predict_without_output_type__uses_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    monkeypatch.setattr(
        models.TabPFNRegressor,
        "predict",
        lambda self, X, output_type="mean": seen.append(output_type),
    )
    monkeypatch.setattr(models, "_authorize", lambda: None)

    get_model("tabpfn-regressor", output_type="median").predict(None)
    get_model("tabpfn-regressor", output_type="median").predict(None, "mean")
    get_model("tabpfn-regressor").predict(None)

    assert seen == ["median", "mean", "mean"]


def test__get_model__output_type_on_the_classifier__refused() -> None:
    with pytest.raises(ValueError, match="output_type is for regression only"):
        get_model("tabpfn", output_type="median")


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test__get_model__default__vanilla_v4_with_fixed_estimators(name: str) -> None:
    model = get_model(name)
    assert model.model_path == "v4_default"
    assert model.paper_version is True
    assert model.n_estimators == 4
    assert model.ignore_pretraining_limits is True
    assert get_model(name, n_estimators=4).n_estimators == 4


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_estimators": 8}, "n_estimators is fixed at 4"),
        ({"inference_config": {"FINGERPRINT_FEATURE": True}}, "FINGERPRINT_FEATURE"),
    ],
)
def test__get_model__fixed_setting_changed__refused(
    name: str, kwargs: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        get_model(name, **kwargs)


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test__get_model__no_random_state__samples_fresh_seed_per_model(name: str) -> None:
    seeds = {get_model(name).random_state for _ in range(5)}
    assert len(seeds) > 1
    assert all(isinstance(seed, int) for seed in seeds)


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test__get_model__explicit_random_state__respected(name: str) -> None:
    assert get_model(name, random_state=7).random_state == 7


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test__get_model__default__text_and_date_expansion_off(name: str) -> None:
    config = get_model(
        name, inference_config={"TRANSFORM_TEXT": True, "OUTLIER_REMOVAL_STD": None}
    ).inference_config
    assert config == {
        "TRANSFORM_TEXT": True,
        "OUTLIER_REMOVAL_STD": None,
        "TRANSFORM_DATES": False,
    }
    assert get_model(name).inference_config == {
        "TRANSFORM_TEXT": False,
        "TRANSFORM_DATES": False,
    }


def test__call_with_retry__429__retries_after_first_backoff_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    calls = iter([RuntimeError("Fail to call predict: [HTTP 429] slow down."), "ok"])

    def fn() -> str:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert models._call_with_retry(fn) == "ok"
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 2.0


def test__call_with_retry__other_error__raises_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models.time, "sleep", lambda s: pytest.fail("slept"))

    def fn() -> None:
        raise RuntimeError("Fail to call fit: [HTTP 400] bad input.")

    with pytest.raises(RuntimeError, match="HTTP 400"):
        models._call_with_retry(fn)


def test__call_with_retry__429_persists__backoff_grows_to_cap_then_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)

    def fn() -> None:
        raise RuntimeError("Fail to call fit: [HTTP 429] slow down.")

    with pytest.raises(RuntimeError, match="HTTP 429"):
        models._call_with_retry(fn)
    assert len(sleeps) == models._MAX_RETRIES
    assert sleeps[1] > sleeps[0]
    assert max(sleeps) <= models._BACKOFF_CAP_S
    assert sleeps[-1] >= models._BACKOFF_CAP_S / 2


def test__call_with_retry__connect_timeout__retries_with_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    calls = iter([httpx.ConnectTimeout("timed out"), "ok"])

    def fn() -> str:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert models._call_with_retry(fn) == "ok"
    assert len(sleeps) == 1


def _flaky(*errors: Exception) -> Callable[[], str]:
    """A call that raises `errors` in turn, then answers "ok"."""
    calls = iter([*errors, "ok"])

    def fn() -> str:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    return fn


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadError("[Errno 54] Connection reset by peer"),
        httpx.ReadTimeout("The read operation timed out"),
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        RuntimeError("Fail to call predict: [HTTP 500] Internal Server Error."),
        RuntimeError("Fail to call fit: [HTTP 529] Overloaded."),
        RuntimeError(
            "GCS upload permanently failed for dataset x_train at chunk 0: 400 "
            "<?xml version='1.0' encoding='UTF-8'?><Error><Code>ExpiredToken</Code>"
            "<Message>Invalid argument.</Message><Details>The provided token has "
            "expired. Request signature expired at: 2026-12-01T00:40:27+00:00"
            "</Details></Error>"
        ),
    ],
)
def test__call_with_retry__dropped_connection_timeout_or_5xx__retried(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)

    assert models._call_with_retry(_flaky(error)) == "ok"
    assert len(sleeps) == 1


def test__call_with_retry__api_refuses_the_token__says_it_is_not_valid() -> None:
    error = RuntimeError(
        "Fail to call fit: [HTTP 401] Invalid token. Report trace ID: x."
    )

    with pytest.raises(RuntimeError, match="TabPFN API token is not valid"):
        models._call_with_retry(_flaky(error))


@pytest.mark.parametrize(("saved", "retried"), [("tok-new", True), ("tok-old", False)])
def test__call_with_retry__401__retried_once_with_a_new_token_only(
    monkeypatch: pytest.MonkeyPatch, saved: str, retried: bool
) -> None:
    # A login token expired while the process ran, and the user signed in again.
    handed: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", handed.append)
    monkeypatch.setattr(models, "_token_in_use", "tok-old")
    monkeypatch.setenv("TABPFN_TOKEN", saved)
    error = RuntimeError("Fail to call fit: [HTTP 401] Invalid token.")

    if retried:
        assert models._call_with_retry(_flaky(error)) == "ok"
        assert handed == ["tok-new"]
        # A second 401 with the new token stands: no loop.
        with pytest.raises(RuntimeError, match="token is not valid"):
            models._call_with_retry(_flaky(error, error))
    else:
        with pytest.raises(RuntimeError, match="token is not valid"):
            models._call_with_retry(_flaky(error))
        assert handed == []


def test__call_with_retry__401_on_tabpfn_token__the_sign_in_takes_its_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An old API key exported in a shell profile, next to a valid sign-in: the
    # refused key cannot work, so the sign-in is used for the rest of the process.
    handed: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", handed.append)
    monkeypatch.setattr(models, "_token_in_use", "tok-env")
    monkeypatch.setenv("TABPFN_TOKEN", "tok-env")
    (tmp_path / "login").write_text("tok-saved\n")
    monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login"))
    error = RuntimeError("Fail to call fit: [HTTP 401] Invalid token.")

    assert models._call_with_retry(_flaky(error)) == "ok"
    assert handed == ["tok-saved"]
    assert tabpfn_token() == "tok-saved"
    # A refused sign-in then stands: no loop back to the variable.
    with pytest.raises(RuntimeError, match="token is not valid"):
        models._call_with_retry(_flaky(error, error))
    assert handed == ["tok-saved"]


def test__call_with_retry__401_after_another_thread_took_the_new_token__retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Calls in flight on the old token all get 401; the first to read the new
    # one hands it to the client, and the others retry on it, not raise.
    handed: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", handed.append)
    monkeypatch.setattr(models, "_token_in_use", "tok-old")
    monkeypatch.setenv("TABPFN_TOKEN", "tok-new")
    calls = iter(["401", "ok"])

    def fn() -> str:
        if next(calls) == "401":
            # Another thread swapped the token while this call was in flight.
            models._token_in_use = "tok-new"
            raise RuntimeError("Fail to call fit: [HTTP 401] Invalid token.")
        return "ok"

    assert models._call_with_retry(fn) == "ok"
    assert handed == []


def test__call_with_retry__other_wording_with_a_reset__raises_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models.time, "sleep", lambda s: pytest.fail("slept"))
    error = RuntimeError(
        "Fail to call predict: [HTTP 429] Insufficient monthly tokens. Resets at "
        "2026-12-01 00:00:00 UTC."
    )

    with pytest.raises(models.UsageLimitReached, match="Insufficient monthly"):
        models._call_with_retry(_flaky(error))


@pytest.mark.parametrize("period", ["Daily", "Monthly"])
def test__call_with_retry__token_limit_used_up__raises_at_once_with_the_reset(
    period: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The API's refusal, as it answered a used-up account.
    monkeypatch.setattr(models.time, "sleep", lambda s: pytest.fail("slept"))
    error = RuntimeError(
        f"Fail to call cross_validate: [HTTP 429] {period} usage limit reached. "
        f"Your {period.lower()} limit is 5000000 tokens. Resets at 2026-11-28 "
        "00:00:00 UTC. To learn more or request an increase: "
        "https://platform.priorlabs.ai/account/usage. Report trace ID: abc123."
    )

    with pytest.raises(models.UsageLimitReached) as raised:
        models._call_with_retry(_flaky(error))

    assert str(raised.value) == (
        f"the TabPFN API's token limit is used up: {period} usage limit reached. "
        f"Your {period.lower()} limit is 5000000 tokens. Resets at 2026-11-28 "
        "00:00:00 UTC. To learn more or request an increase: "
        "https://platform.priorlabs.ai/account/usage"
    )


@pytest.mark.parametrize(("asked", "expected"), [(28, 28.0), (3600, 300.0)])
def test__call_with_retry__api_asks_for_a_wait__waits_that_long_up_to_the_cap(
    asked: int, expected: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    error = RuntimeError(
        "Fail to call predict: [HTTP 429] at most 60 predict requests per minute "
        f"are allowed. Retry in {asked}s."
    )

    assert models._call_with_retry(_flaky(error)) == "ok"
    assert sleeps == [expected]


def test__call_with_retry__streamed_fit_rate_limit__retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    calls = iter(
        [
            RuntimeError(
                "Fail to call fit with error: streamed, Rate limit exceeded: at most "
                "60 fit requests per minute are allowed. Retry in 28s."
            ),
            "ok",
        ]
    )

    def fn() -> str:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert models._call_with_retry(fn) == "ok"
    assert len(sleeps) == 1


@pytest.fixture(autouse=True)
def _no_client_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "_authorize", lambda: None)


_real_authorize = models._authorize


def test__authorize__concurrent_first_calls__sets_token_once_without_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokens: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", tokens.append)
    monkeypatch.setattr(models, "_token_in_use", None)
    monkeypatch.setenv("TABPFN_TOKEN", "tok")

    threads = [threading.Thread(target=_real_authorize) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert tokens == ["tok"]


@pytest.mark.parametrize(("env", "expected"), [(None, 3000.0), ("90", 90.0)])
def test__authorize__upload_timeout__under_the_url_lifetime_unless_the_user_set_it(
    monkeypatch: pytest.MonkeyPatch, env: str | None, expected: float
) -> None:
    import os

    from tabpfn_client import options

    monkeypatch.setattr(models.tabpfn_client, "set_access_token", lambda t: None)
    monkeypatch.setattr(models, "_token_in_use", None)
    monkeypatch.setenv("TABPFN_TOKEN", "tok")
    if env is None:
        monkeypatch.delenv("TABPFN_CLIENT_UPLOAD_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("TABPFN_CLIENT_UPLOAD_TIMEOUT", env)
    options.reload_opts()

    try:
        _real_authorize()

        assert options.get_opts().TABPFN_CLIENT_UPLOAD_TIMEOUT == expected
        # The client's own option, not the environment its children inherit.
        assert os.environ.get("TABPFN_CLIENT_UPLOAD_TIMEOUT") == env
    finally:
        monkeypatch.undo()
        options.reload_opts()


def test__call_with_retry__upload_url_keeps_expiring__gives_up_after_two_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)

    def fn() -> None:
        raise RuntimeError(
            "GCS upload permanently failed for dataset x_train at chunk 0: 400 "
            "<Error><Code>ExpiredToken</Code></Error>"
        )

    with pytest.raises(RuntimeError, match="ExpiredToken"):
        models._call_with_retry(fn)
    assert len(sleeps) == models._MAX_EXPIRED_RETRIES


@pytest.mark.parametrize(
    ("token", "message"),
    [("", "needs a token"), ("my token is\nsk 123", "token is not valid")],
)
def test__authorize__token_missing_or_malformed__raises_without_it(
    monkeypatch: pytest.MonkeyPatch, token: str, message: str
) -> None:
    tokens: list[str] = []
    monkeypatch.setattr(models.tabpfn_client, "set_access_token", tokens.append)
    monkeypatch.setattr(models, "_token_in_use", None)
    monkeypatch.setenv("TABPFN_TOKEN", token)

    with pytest.raises(RuntimeError, match=message) as raised:
        _real_authorize()

    assert "TABPFN_TOKEN" in str(raised.value)
    assert "sk 123" not in str(raised.value) and tokens == []


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: _empty_response_error("FitResponse"),
        lambda: models.RetryableServerError(
            "Fail to call fit: [HTTP 502] Bad Gateway."
        ),
    ],
    ids=["empty_fit_response", "bad_gateway"],
)
def test__call_with_retry__transient_server_error__retried(
    monkeypatch: pytest.MonkeyPatch, error_factory: object
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    calls = iter([error_factory(), "ok"])

    def fn() -> str:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert models._call_with_retry(fn) == "ok"
    assert len(sleeps) == 1


def test__call_with_retry__request_validation_error__raises_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models.time, "sleep", lambda s: pytest.fail("slept"))
    error = _empty_response_error("ClassifierTabPFNConfig")

    def fn() -> None:
        raise error

    with pytest.raises(type(error)):
        models._call_with_retry(fn)


def _empty_response_error(model_name: str) -> Exception:
    """The pydantic error the client raises when a body fails `model_name`."""
    import pydantic

    model = pydantic.create_model(model_name, status=(str, ...))
    try:
        model.model_validate({})
    except pydantic.ValidationError as e:
        return e
    raise AssertionError("unreachable")


@pytest.mark.parametrize(
    ("shell", "login", "expected"),
    [
        ("from-shell", "login-token\n", "from-shell"),
        ("", "login-token\n", "login-token"),
        ("", "", None),
        ("", None, None),
        ("my token is\nsk 123", "login-token\n", "login-token"),
        ("my token is\nsk 123", None, "my token is\nsk 123"),
    ],
)
def test__tabpfn_token__the_variable_then_the_login(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shell: str,
    login: str | None,
    expected: str | None,
) -> None:
    from autofit.prerequisites import tabpfn_token

    monkeypatch.setenv("TABPFN_TOKEN", shell)
    if login is not None:
        (tmp_path / "login").write_text(login)
    monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login"))

    assert tabpfn_token() == expected


def test__call_with_retry__experiment_ended_during_backoff__no_further_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models, "_authorize", lambda: None)
    ended = threading.Event()
    calls = []

    def fn() -> str:
        calls.append(1)
        ended.set()  # the experiment times out while this call is rate limited
        raise RuntimeError("Fail to call fit: [HTTP 429] slow down.")

    started = time.monotonic()
    with models.cancel_scope(ended), pytest.raises(models.Canceled):
        models._call_with_retry(fn)

    assert calls == [1] and time.monotonic() - started < 1.0


def _client_fit_recorded(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the client's fit and predict calls; record what each is sent."""
    calls: list[dict] = []

    def fit(
        self: object, X: pd.DataFrame, y: object, *args: object, **kwargs: object
    ) -> object:
        calls.append({"call": "fit", "columns": list(X.columns), **kwargs})
        return self

    def predict(
        self: object, X: pd.DataFrame, *args: object, **kwargs: object
    ) -> np.ndarray:
        calls.append({"call": "predict", "columns": list(X.columns)})
        return np.zeros(len(X))

    monkeypatch.setattr(models, "_authorize", lambda: None)
    for cls in (models.TabPFNClassifier, models.TabPFNRegressor):
        monkeypatch.setattr(cls, "fit", fit)
        monkeypatch.setattr(cls, "predict", predict)
    monkeypatch.setattr(models.TabPFNClassifier, "predict_proba", predict)
    return calls


@pytest.mark.parametrize("name", ["tabpfn", "tabpfn-regressor"])
def test__weight_columns__fit__taken_out_of_the_features_and_sent_as_weights(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    calls = _client_fit_recorded(monkeypatch)
    model = get_model(name, sample_weight_column="w", label_reliability_column="r")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "w": [1, 2, 3], "r": [1.0, 0.5, 0.0]})

    model.fit(X, pd.Series([0, 1, 0]))
    model.predict(X)

    fit, predict = calls
    assert fit["columns"] == predict["columns"] == ["a"]
    np.testing.assert_array_equal(fit["sample_weight"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(fit["label_reliability"], [1.0, 0.5, 0.0])


def test__weight_columns__predict_proba__weight_column_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _client_fit_recorded(monkeypatch)
    model = get_model("tabpfn", label_reliability_column="r")
    X = pd.DataFrame({"a": [1.0, 2.0], "r": [1.0, 0.5]})

    model.fit(X, pd.Series([0, 1]))
    model.predict_proba(X)

    assert [c["columns"] for c in calls] == [["a"], ["a"]]
    assert "sample_weight" not in calls[0]


def test__weight_columns__none_set__fit_sends_no_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _client_fit_recorded(monkeypatch)

    get_model("tabpfn").fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([0, 1]))

    assert calls == [{"call": "fit", "columns": ["a"]}]


@pytest.mark.parametrize(
    "X",
    [pd.DataFrame({"a": [1.0, 2.0]}), np.ones((2, 2))],
    ids=["column-missing", "array"],
)
def test__weight_columns__not_in_the_frame__fit_refused_before_the_api(
    monkeypatch: pytest.MonkeyPatch, X: object
) -> None:
    calls = _client_fit_recorded(monkeypatch)

    with pytest.raises(ValueError, match=r"Weight column\(s\) \['w'\]"):
        get_model("tabpfn", sample_weight_column="w").fit(X, pd.Series([0, 1]))
    assert calls == []


def test__weight_columns__preserved_by_clone() -> None:
    model = get_model("tabpfn", sample_weight_column="w", label_reliability_column="r")

    copy = clone(model)

    assert copy.sample_weight_column == "w"
    assert copy.label_reliability_column == "r"


def test__import__tabpfn_api_calls__carry_autofit_source_header() -> None:
    assert ServiceClient.httpx_client.headers["X-Prior-Source"] == "autofit"
