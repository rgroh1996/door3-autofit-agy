"""TabPFN on the user's own endpoint, through `tabpfn_client`'s own clients.

Over real HTTP to a fake TabPFN server (`tests.fake_tabpfn_server`), and through
a fake SageMaker runtime and S3 that forward to it.
"""

from __future__ import annotations

import contextlib
import contextvars
import pickle
import threading
from collections.abc import Iterator
from pathlib import Path

import botocore.exceptions
import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import NoCredentialsError

from autofit import settings
from autofit.core import endpoints, models
from autofit.core.evaluate import fit_workers, predict_workers
from tests.fake_tabpfn_server import (
    Answer,
    FakeS3,
    FakeSageMakerRuntime,
    FakeServer,
    fake_tabpfn_server,
)

X = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20) % 3})
y = np.arange(20) % 2


@pytest.fixture(autouse=True)
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    # Retries back off for a moment, not seconds.
    monkeypatch.setattr(models, "_BACKOFF_BASE_S", 0.01)


@pytest.fixture
def server() -> Iterator[FakeServer]:
    with fake_tabpfn_server() as s:
        yield s


def _use(endpoint: settings.Endpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(*settings.pin(endpoint).popitem())


def _azure(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> settings.Endpoint:
    """An Azure endpoint at the fake server, in use: plain http, past the https check.

    In use for this process (`settings.using`'s override), as a pin would check it.
    """
    endpoint = object.__new__(settings.Endpoint)
    fields = dict.fromkeys(settings.Endpoint.__dataclass_fields__)
    for name, value in {
        **fields,
        "platform": "azure",
        "url": f"{server.url}/score",
    }.items():
        object.__setattr__(endpoint, name, value)
    in_use = (settings.Choice(endpoint, "session"), None)
    monkeypatch.setattr(
        settings, "_override", contextvars.ContextVar("in_use", default=in_use)
    )
    return endpoint


def _sagemaker(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, s3: str | None = None
) -> FakeSageMakerRuntime:
    runtime = FakeSageMakerRuntime(server, "us-east-1", FakeS3())
    clients = {"sagemaker-runtime": runtime, "s3": runtime.s3}
    monkeypatch.setattr(
        endpoints, "_aws_client", lambda e, service, t: clients[service]
    )
    _use(settings.parse("sagemaker://us-east-1/tabpfn", s3=s3), monkeypatch)
    return runtime


# --- the request ---------------------------------------------------------------


def test_container__the_request__model_systems_categoricals_presets_parquet(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn", categorical_features=["b"])
    model.presets = "zero_inflated"

    model.fit(X, y)
    proba = model.predict_proba(X.head(3))

    assert proba.shape == (3, 2)
    request = server.requests[-1]
    assert request["model_version"] == "v4" and request["tabpfn_systems"] == []
    config = request["task_config"]["tabpfn_config"]
    assert config["categorical_features_indices"] == [1]
    assert config["presets"] == "zero_inflated"
    assert "x_train" in request["_parts"]  # parquet


def test_regressor__output_type_and_weights_on_an_endpoint(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn-regressor", output_type="median")

    model.fit(X, np.arange(20.0))

    assert model.predict(X.head(2)).shape == (2,)
    assert (
        server.requests[-1]["task_config"]["predict_params"]["output_type"] == "median"
    )


def test_key__saved_for_another_host__never_sent(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The review's case: a key saved for host A, requests to the server at B.
    settings.save_key("https://host-a.example/score", "KEY-A")
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn")

    model.fit(X, y)
    model.predict_proba(X.head(2))

    assert server.headers and all("Authorization" not in h for h in server.headers)


def test_key__a_session_pinned_to_a__keeps_a_key_saved_later_for_b(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = settings.parse(server.url)
    _use(a, monkeypatch)
    settings.save(settings.parse("https://host-b.example/score", "azure"))
    settings.save_key("https://host-b.example/score", "KEY-B")
    model = models.get_model("tabpfn")

    model.fit(X, y)
    model.predict_proba(X.head(2))

    assert all("Authorization" not in h for h in server.headers)


def test_azure__the_key_saved_for_it_as_bearer__through_foundry(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.key = "K"
    endpoint = _azure(server, monkeypatch)
    settings.save_key(endpoint.url, "K")
    model = models.get_model("tabpfn", categorical_features=["b"])

    model.fit(X, y)

    assert model.predict_proba(X.head(2)).shape == (2, 2)
    request = server.requests[-1]
    assert "x_test" in request  # `tabpfn_client.foundry`'s body
    assert request["model_version"] == "v4" and request["tabpfn_systems"] == []
    assert request["task_config"]["tabpfn_config"]["categorical_features_indices"] == [
        1
    ]
    assert server.headers[-1]["Authorization"] == "Bearer K"


def test_azure__no_key__refused_before_sending(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _azure(server, monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError, match="no key") as e:
        model.predict_proba(X.head(2))

    assert e.value.field == "key" and server.requests == []


def test_azure__a_wrong_key__the_key_at_fault(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.key = "K"
    endpoint = _azure(server, monkeypatch)
    settings.save_key(endpoint.url, "WRONG")
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError, match="HTTP 401") as e:
        model.predict_proba(X.head(2))

    assert e.value.field == "key"


# --- retries -------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        Answer(503, {"message": "busy"}),
        Answer(424, {"error_code": "BUSY", "message": "the GPU is busy"}),
        Answer(500, {"error_code": "OUT_OF_MEMORY", "message": "out of memory"}),
    ],
)
def test_busy__retried_until_it_answers(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, answer: Answer
) -> None:
    server.answers = [answer, answer]
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    assert model.predict_proba(X.head(2)).shape == (2, 2)
    assert len(server.requests) == 3


def test_internal_error__not_retried__said_with_its_trace(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.answers = [
        Answer(
            500, {"error_code": "INTERNAL_ERROR", "message": "boom", "trace_id": "t1"}
        )
    ]
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError, match="HTTP 500 INTERNAL_ERROR"):
        model.predict_proba(X.head(2))

    assert len(server.requests) == 1


def test_down__a_few_tries__the_address_at_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(settings.parse("http://127.0.0.1:9"), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)
    tries = []
    monkeypatch.setattr(models, "_backing_off", lambda: tries.append(1) or _nothing())

    with pytest.raises(endpoints.EndpointError, match="no answer") as e:
        model.predict_proba(X.head(2))

    assert e.value.field == "address"
    assert len(tries) == endpoints._CONNECT_TRIES - 1


def _nothing() -> contextlib.AbstractContextManager:
    return contextlib.nullcontext()


def test_cancel__a_request_queued_for_its_slot__not_sent(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOFIT_TABPFN_CONCURRENCY", "1")
    endpoint = settings.parse(server.url)
    _use(endpoint, monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)
    slot = endpoints._slot(endpoint)
    ended = threading.Event()
    outcome: list[BaseException] = []

    def fold() -> None:
        with models.cancel_scope(ended):
            try:
                model.predict_proba(X.head(2))
            except BaseException as e:  # noqa: BLE001 - kept for the assert
                outcome.append(e)

    with slot:  # another fold's request holds the one slot
        thread = threading.Thread(target=fold)
        thread.start()
        thread.join(0.2)
        ended.set()  # the experiment ends while it waits
    thread.join(5)

    assert isinstance(outcome[0], models.Canceled)
    assert server.requests == []


# --- SageMaker -------------------------------------------------------------------


def test_sagemaker__real_time__the_same_request(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _sagemaker(server, monkeypatch)
    model = models.get_model("tabpfn", categorical_features=["b"]).fit(X, y)

    assert model.predict_proba(X.head(2)).shape == (2, 2)
    assert runtime.endpoints == ["tabpfn"] and runtime.async_calls == []
    request = server.requests[-1]
    assert request["model_version"] == "v4" and request["tabpfn_systems"] == []
    assert request["task_config"]["tabpfn_config"]["categorical_features_indices"] == [
        1
    ]


def test_sagemaker__async__through_s3_with_the_clients_own_async(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _sagemaker(server, monkeypatch, s3="s3://bkt/autofit")
    model = models.get_model("tabpfn").fit(X, y)
    model.async_poll_interval_s = 0.01

    assert model.predict_proba(X.head(2)).shape == (2, 2)
    assert runtime.async_calls and runtime.async_calls[0].startswith(
        "s3://bkt/autofit/inputs/"
    )
    # Neither the bucket nor the endpoint is kept on the model.
    assert b"bkt" not in pickle.dumps(model)


def test_sagemaker__the_containers_error__read_through_model_error(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.answers = [Answer(422, {"error_code": "BAD_INPUT", "message": "no"})]
    _sagemaker(server, monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError, match="HTTP 422 BAD_INPUT: no"):
        model.predict_proba(X.head(2))


def test_sagemaker__over_6_mb_real_time__refused_before_sending(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _sagemaker(server, monkeypatch)
    big = pd.DataFrame(np.zeros((40_000, 10)))
    model = models.get_model("tabpfn").fit(big, np.arange(40_000) % 2)

    with pytest.raises(endpoints.EndpointError, match="over the 6 MB"):
        model.predict_proba(big.head(2))

    assert runtime.endpoints == []


def test_check_size__async_has_no_6_mb_limit() -> None:
    async_endpoint = settings.parse("sagemaker://us-east-1/x", s3="s3://b")

    endpoints.check_size(async_endpoint, 10**6, 100)  # no raise
    with pytest.raises(endpoints.EndpointError):
        endpoints.check_size(settings.parse("sagemaker://us-east-1/x"), 10**6, 100)


def test_sagemaker__no_aws_credentials__aws_at_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_credentials(*_: object) -> object:
        raise NoCredentialsError()

    monkeypatch.setattr(endpoints, "_aws_client", no_credentials)
    _use(settings.parse("sagemaker://us-east-1/x"), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError) as e:
        model.predict_proba(X.head(2))

    assert e.value.field == "aws"


def test_aws_client__no_retries_of_boto3s_own() -> None:
    client = endpoints._aws_client(
        settings.parse("sagemaker://us-east-1/x"), "sagemaker-runtime", 70
    )

    assert client.meta.config.retries["total_max_attempts"] == 1
    assert client.meta.region_name == "us-east-1"


# --- the model, the setting --------------------------------------------------------


def test_pickle__no_address_and_no_key__predicts_where_it_is_loaded(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.save_key(server.url, "SECRET")
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    data = pickle.dumps(model)

    assert server.url.encode() not in data and b"SECRET" not in data
    assert pickle.loads(data).predict_proba(X.head(2)).shape == (2, 2)


def test_a_model_for_another_platform__refused(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)
    _use(settings.parse("sagemaker://us-east-1/x"), monkeypatch)

    with pytest.raises(endpoints.EndpointError, match="built for a container"):
        model.predict_proba(X.head(2))
    assert server.requests == []


def test_an_api_model__refused_while_an_endpoint_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = models.get_model("tabpfn")
    _use(settings.parse("http://gpu:8080"), monkeypatch)

    with pytest.raises(RuntimeError, match="does not call while an endpoint is set"):
        model.fit(X, y)


def test_get_model__the_estimator_of_the_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for url, platform, cls in [
        ("http://gpu:8080", None, endpoints._ContainerClassifier),
        ("https://x.example/score", "azure", endpoints._AzureClassifier),
        ("sagemaker://us-east-1/x", None, endpoints._SageMakerClassifier),
    ]:
        _use(settings.parse(url, platform), monkeypatch)
        model = models.get_model("tabpfn")
        assert type(model) is cls
        assert isinstance(model, models.allowed_model_classes())
        # sklearn can clone it: every parameter is named.
        from sklearn.base import clone

        assert type(clone(model)) is cls


def test_fit_workers__no_more_than_the_endpoint_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert fit_workers(100) == 8
    _use(settings.parse("sagemaker://us-east-1/x"), monkeypatch)

    assert fit_workers(100) == 1


def test_predict_workers__no_more_than_the_endpoint_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert predict_workers(100, 8) == 8
    _use(settings.parse("sagemaker://us-east-1/x"), monkeypatch)

    # Not the floor of 4 a prediction on the API gets.
    assert predict_workers(100, 8) == 1


# --- checks --------------------------------------------------------------------------


def test_check__a_test_prediction_through_the_same_estimator(
    server: FakeServer,
) -> None:
    server.max_concurrent_requests = 2

    result = endpoints.check(settings.parse(server.url))

    assert result.ok and "answered a test prediction" in result.detail
    assert result.concurrency == 2
    assert server.requests  # the prediction ran
    assert settings.endpoint() is None  # nothing set by the check


def test_check__a_key_not_saved_yet__checked_and_not_kept(server: FakeServer) -> None:
    server.key = "K"
    endpoint = settings.parse(server.url)

    assert not endpoints.check(endpoint).ok
    assert endpoints.check(endpoint, key="K").ok
    assert settings.tabpfn_key(server.url) is None


def test_check__refused_key__key_at_fault(server: FakeServer) -> None:
    server.key = "K"

    result = endpoints.check(settings.parse(server.url), key="WRONG")

    assert not result.ok and result.field == "key"


@pytest.mark.parametrize(
    "prediction",
    [[], [[0.5, 0.5]], [[float("nan"), 1.0]] * 2, [[0.9, 0.9]] * 2],
    ids=["none", "one-row", "nan", "not-probabilities"],
)
def test_check__an_answer_that_is_no_prediction__fails(
    server: FakeServer, prediction: list
) -> None:
    server.answers = [Answer(200, {"prediction": prediction})]

    result = endpoints.check(settings.parse(server.url))

    assert not result.ok and "no usable prediction" in result.detail


def test_check__busy__not_waited_out(server: FakeServer) -> None:
    server.answers = [Answer(503, {"message": "busy"})] * 5

    result = endpoints.check(settings.parse(server.url))

    assert not result.ok and len(server.requests) == 1


def test_reachable__no_tabpfn_4__said_without_a_prediction(server: FakeServer) -> None:
    server.models = ["v3.5"]

    result = endpoints.reachable(settings.parse(server.url))

    assert not result.ok and "no TabPFN-4" in result.detail
    assert server.requests == []


def test_reachable__down__address_at_fault() -> None:
    result = endpoints.reachable(settings.parse("http://127.0.0.1:9"))

    assert not result.ok and result.field == "address"


@pytest.mark.parametrize(
    "error",
    [
        botocore.exceptions.SSOError(),
        botocore.exceptions.TokenRetrievalError(provider="sso", error_msg="expired"),
    ],
    ids=["sso", "token"],
)
def test_sagemaker__aws_sign_in_expired__aws_at_fault(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def expired(*_: object) -> object:
        raise error

    monkeypatch.setattr(endpoints, "_aws_client", expired)
    _use(settings.parse("sagemaker://us-east-1/x"), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError) as e:
        model.predict_proba(X.head(2))

    assert e.value.field == "aws"


@pytest.mark.parametrize(
    "body",
    [{}, [1, 2], None, {"prediction": None}],
    ids=["no-prediction", "list", "null", "null-prediction"],
)
def test_container__an_answer_that_is_no_prediction__an_endpoint_error(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    server.answers = [Answer(200, body)]
    _use(settings.parse(server.url), monkeypatch)
    model = models.get_model("tabpfn").fit(X, y)

    with pytest.raises(endpoints.EndpointError, match="not a prediction"):
        model.predict_proba(X.head(2))


def test_reachable__azure_nothing_at_its_url__address_at_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    url = "https://x.eastus.inference.ml.azure.com/score"
    monkeypatch.setattr(
        endpoints.httpx, "get", lambda *_, **__: httpx.Response(404, json={})
    )

    result = endpoints.reachable(settings.parse(url, platform="azure"))

    assert not result.ok and result.field == "address"
    assert "HTTP 404" in result.detail


def test_reachable__container_no_health_at_its_path__left_to_the_prediction(
    server: FakeServer,
) -> None:
    # A gateway may pass on the scoring path alone: its health is not there.
    result = endpoints.reachable(settings.parse(f"{server.url}/gateway/predict"))

    assert result.ok


def test_check__the_check_limits_sent_to_the_model(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[dict] = []
    get_model = models.get_model

    def recorded(name: str, **kwargs: object) -> object:
        given.append(kwargs)
        return get_model(name, **kwargs)

    monkeypatch.setattr(models, "get_model", recorded)

    assert endpoints.check(settings.parse(server.url)).ok
    assert given == [{"timeout_s": endpoints._CHECK_TIMEOUT_S}]


@pytest.mark.parametrize(
    ("url", "s3", "limits"),
    [
        ("http://gpu:8080", None, {"timeout_s": endpoints._CHECK_TIMEOUT_S}),
        ("sagemaker://us-east-1/x", None, {}),
        (
            "sagemaker://us-east-1/x",
            "s3://b",
            {"async_timeout_s": endpoints._CHECK_TIMEOUT_S},
        ),
    ],
    ids=["container", "real-time", "async"],
)
def test_check__shorter_limits_than_an_experiments(
    url: str, s3: str | None, limits: dict
) -> None:
    endpoint = settings.parse(url, **({"s3": s3} if s3 else {}))

    assert endpoints._check_timeouts(endpoint) == limits


def test_check__a_test_prediction_too_late__fails(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Any check takes longer than this.
    monkeypatch.setattr(endpoints, "_CHECK_DEADLINE_S", -1.0)

    result = endpoints.check(settings.parse(server.url))

    assert not result.ok and "a session's start waits" in result.detail
