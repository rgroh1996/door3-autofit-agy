"""TabPFN on the user's own endpoint, through `tabpfn_client`'s own clients.

One estimator per platform and task, each the client's own with Autofit's
parameters (`autofit.core.models`) on top:

- `container`: `tabpfn_client.hosted`;
- `azure`: `tabpfn_client.foundry`;
- `sagemaker`: `tabpfn_client.sagemaker`, real-time or, with an S3 location
  set, through SageMaker Async Inference (the client's `use_async`).

Where a request goes (the URL, key, SageMaker endpoint, AWS profile and S3
location) is read from `autofit.settings` as it is sent, never kept on the
estimator: a saved model holds no address and no key. Every endpoint gets the
same request: the categorical columns, `presets`, the model and its systems
are added here where a client does not send them itself.

A request is retried while the endpoint is busy or restarting, and a refused
connection a few times; what fails is raised as `EndpointError`, which names
the setting at fault (`field`). At most `concurrency()` requests of a process
are on their way at once.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from tabpfn_client import foundry, hosted, sagemaker

from autofit import settings
from autofit.core import models
from autofit.core.models import (
    MODEL_NAME,
    Canceled,
    T,
    _AutofitParamsMixin,
    _call_with_retry,
    _OutputTypeMixin,
    _ProbaMixin,
    _RetryMixin,
    param_names,
)

# The model an endpoint must serve: TabPFN-4, with no systems around it, which
# is an endpoint's form of the API's `paper_version`.
MODEL_VERSION = "v4"
# The statuses an endpoint answers while busy or restarting, or a proxy in front
# of it does; a 500 is the request's own failure, which a retry repeats.
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
# The container's `error_code`s for work in the way of this request. Read from
# the body: Azure answers the container's errors with HTTP 424, and SageMaker
# wraps them in a `ModelError`.
_RETRYABLE_CODES = frozenset(
    {
        "BUSY",
        "OUT_OF_MEMORY",
        "MODEL_IN_USE",
        "PIN_GPU_BUSY",
        "FIT_IN_PROGRESS",
        "PREDICT_IN_PROGRESS",
    }
)
# SageMaker's own answers while busy or starting, before the container.
_SAGEMAKER_BUSY = frozenset(
    {"ThrottlingException", "ServiceUnavailable", "ModelNotReadyException"}
)
# AWS refusing the credentials, rather than the endpoint the request.
_AWS_REFUSALS = frozenset(
    {
        "AccessDeniedException",
        "AccessDenied",
        "UnrecognizedClientException",
        "InvalidSignatureException",
        "ExpiredTokenException",
        "ExpiredToken",
    }
)
# A down endpoint, not a busy one: a few tries ride out a restart.
_CONNECT_TRIES = 3
# How long one request may take: the fit runs within it. Azure ends a request
# at 180 s; SageMaker a real-time one at 60 s.
_CONTAINER_TIMEOUT_S = 3600.0
_AZURE_TIMEOUT_S = 185.0
_SAGEMAKER_TIMEOUT_S = 70.0
# The requests a process sends at once, unless `AUTOFIT_TABPFN_CONCURRENCY` says:
# as many as an Azure deployment of the TabPFN listing takes, one on a real-time
# SageMaker instance, whose time limit counts the wait, and a few to an async
# one, which queues them itself. None: no cap.
_CONCURRENCY = {settings.AZURE: 3, settings.SAGEMAKER: 1}
_SAGEMAKER_ASYNC_CONCURRENCY = 4
# SageMaker refuses a real-time request over 6 MB; JSON takes about this much
# per cell.
_SAGEMAKER_MAX_BYTES = 6_000_000
_BYTES_PER_CELL = 20
# How long the doctor's check waits.
_QUICK_TIMEOUT_S = 5.0
# The most the test prediction of `check` may take, well under the 120 s a
# session's caller waits for its start (`control.REPLY_TIMEOUT_S`).
_CHECK_TIMEOUT_S = 75.0
# The most the whole check may take: a test prediction later than this fails,
# since a session's caller may have given up on its start by then.
_CHECK_DEADLINE_S = 90.0


class EndpointError(RuntimeError):
    """The user's TabPFN endpoint refused a request or did not answer.

    `field` names the setting at fault: `address`, `key`, `name` or `aws`; None
    when it is the endpoint itself.
    """

    def __init__(self, message: str, field: str | None = None):
        """`message`, and the `field` at fault."""
        super().__init__(message)
        self.field = field


class RequestTooLarge(EndpointError):
    """A request too large for a real-time SageMaker endpoint, refused before sending.

    The table's fault, not the endpoint's: it does not count toward the pause
    for an endpoint failing experiment after experiment.
    """


# --- errors ----------------------------------------------------------------


def _answer(error: Exception) -> tuple[int | None, str | None, str]:
    """An endpoint's answer to a failed request: HTTP status, `error_code`, message.

    From an HTTP answer (`hosted`, `foundry`), or the container's answer that
    SageMaker wraps in a `ModelError`. Status None when it is neither.
    """
    import botocore.exceptions

    if isinstance(error, httpx.HTTPStatusError):
        status, text = error.response.status_code, error.response.text
    elif isinstance(error, botocore.exceptions.ClientError) and error.response.get(
        "OriginalStatusCode"
    ):
        status = int(error.response["OriginalStatusCode"])
        text = str(error.response.get("OriginalMessage") or "")
    else:
        return None, None, str(error)
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    if isinstance(body, dict):
        code = body.get("error_code")
        message = body.get("message") or body.get("detail") or text
        return status, code if isinstance(code, str) else None, str(message)
    return status, None, text.strip()[:500] or f"HTTP {status}"


def _aws_code(error: Exception) -> str | None:
    """AWS's own error code, for a refusal of AWS's rather than the container's."""
    import botocore.exceptions

    if isinstance(error, botocore.exceptions.ClientError):
        return error.response.get("Error", {}).get("Code")
    return None


def _connect_failed(error: Exception) -> bool:
    import botocore.exceptions

    return isinstance(
        error, (httpx.ConnectError, botocore.exceptions.EndpointConnectionError)
    )


def _retryable(error: Exception, attempt: int) -> bool:
    """Whether to send the request again: the endpoint is busy or restarting.

    Not a timeout: the request ran the fit, which a retry runs again from the
    start.
    """
    if getattr(_retry_off, "on", False):
        return False
    if _connect_failed(error):
        return attempt + 1 < _CONNECT_TRIES
    if _aws_code(error) in _SAGEMAKER_BUSY:
        return True
    status, code, _ = _answer(error)
    return status in _RETRYABLE_STATUS or code in _RETRYABLE_CODES


def _endpoint_error(error: Exception, endpoint: settings.Endpoint) -> EndpointError:
    """`error` as an `EndpointError` that says why, and which setting to fix."""
    import botocore.exceptions

    where = endpoint.label.removeprefix("your ")
    status, code, message = _answer(error)
    if status is not None:
        field = "key" if status in (401, 403) else "address" if status == 404 else None
        said = f"HTTP {status}" + (f" {code}" if code else "")
        if code == "MODEL_VERSION_NOT_AVAILABLE":
            message += f" Autofit needs {MODEL_NAME}."
        return EndpointError(f"{where} answered {said}: {message}", field)
    if _connect_failed(error):
        return EndpointError(f"no answer from {where}: {error}", "address")
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return EndpointError(f"{where} did not answer in time: {error}")
    if isinstance(error, botocore.exceptions.ReadTimeoutError):
        return EndpointError(
            f"{where} did not answer in time: SageMaker ends a real-time request at "
            "60 s. Use fewer rows, a larger instance, or async inference "
            "(an S3 location for the endpoint)."
        )
    b = botocore.exceptions
    if isinstance(
        error,
        (
            b.NoCredentialsError,
            b.ProfileNotFound,
            # An AWS sign-in that expired or cannot be read (`aws sso login`).
            b.SSOError,
            b.TokenRetrievalError,
            b.CredentialRetrievalError,
            b.PartialCredentialsError,
            b.NoAuthTokenError,
        ),
    ):
        return EndpointError(f"AWS cannot sign for {where}: {error}", "aws")
    if (aws := _aws_code(error)) is not None:
        detail = error.response.get("Error", {}).get("Message")
        field = "aws" if aws in _AWS_REFUSALS else None
        # `describe_endpoint` says ValidationException, `invoke_endpoint`
        # ValidationError: such as no endpoint of that name.
        if aws in ("ValidationException", "ValidationError"):
            field = "name"
        return EndpointError(f"{where} refused the request: {aws}: {detail}", field)
    return EndpointError(f"{where} failed: {error}")


def _is_endpoint_error(error: Exception) -> bool:
    """Whether `error` came from the endpoint or the way to it, not from the data.

    The SageMaker client raises an async request's failure as `RuntimeError`.
    """
    import botocore.exceptions

    return isinstance(
        error,
        (
            httpx.HTTPError,
            botocore.exceptions.BotoCoreError,
            botocore.exceptions.ClientError,
            TimeoutError,
        ),
    ) or (isinstance(error, RuntimeError) and "SageMaker async" in str(error))


# --- request slots ---------------------------------------------------------

_slots_lock = threading.Lock()
_slots: dict[str, threading.BoundedSemaphore] = {}
# Set for a check, which must not wait out a busy endpoint (`_retryable`).
_retry_off = threading.local()


def concurrency(endpoint: settings.Endpoint | None = None) -> int | None:
    """How many requests one process sends `endpoint` at once; None for no cap.

    `endpoint` defaults to the one in use; None on the TabPFN API.
    """
    endpoint = endpoint or settings.endpoint()
    if endpoint is None:
        return None
    asked = os.environ.get(settings.CONCURRENCY_VARIABLE, "").strip()
    if asked.isdigit() and int(asked) > 0:
        return int(asked)
    if endpoint.use_async:
        return _SAGEMAKER_ASYNC_CONCURRENCY
    return _CONCURRENCY.get(endpoint.platform)


def _slot(endpoint: settings.Endpoint) -> contextlib.AbstractContextManager:
    """A place among the requests this process sends `endpoint` at once."""
    n = concurrency(endpoint)
    if n is None:
        return contextlib.nullcontext()
    key = json.dumps(endpoint.to_dict(), sort_keys=True)
    with _slots_lock:
        return _slots.setdefault(key, threading.BoundedSemaphore(n))


def check_size(endpoint: settings.Endpoint | None, rows: int, columns: int) -> None:
    """Refuse a table too large for a real-time SageMaker request, before sending.

    Raises:
        RequestTooLarge: If `rows` x `columns` would pass SageMaker's 6 MB.
    """
    if endpoint is None or endpoint.platform != settings.SAGEMAKER:
        return
    if endpoint.use_async:
        return
    size = rows * columns * _BYTES_PER_CELL
    if size > _SAGEMAKER_MAX_BYTES:
        raise RequestTooLarge(
            f"{rows:,} rows x {columns:,} columns is about {size / 1e6:.0f} MB as "
            f"JSON, over the 6 MB SageMaker takes in a real-time request to "
            f"{endpoint.label.removeprefix('your ')}. Use fewer rows or columns, or "
            "async inference: an S3 location for the endpoint (`autofit configure "
            f"--sagemaker-s3 s3://<bucket>/<prefix>`, or {settings.S3_VARIABLE})."
        )


def _aws_client(
    endpoint: settings.Endpoint, service: str, read_timeout: float
) -> object:
    """A boto3 client for `endpoint`'s region and profile, without boto3's retries.

    Autofit retries what is worth it (`_retryable`); a retry of boto3's would
    send a fit again.
    """
    import boto3
    from botocore.config import Config

    session = boto3.Session(
        profile_name=endpoint.aws_profile, region_name=endpoint.region
    )
    return session.client(
        service,
        config=Config(
            connect_timeout=10,
            read_timeout=read_timeout,
            retries={"total_max_attempts": 1},
        ),
    )


# --- estimators ------------------------------------------------------------


class _EndpointMixin(_RetryMixin):
    """Send the estimator's requests to the user's endpoint of `_PLATFORM`."""

    _PLATFORM = ""
    # The client's arguments for where a request goes: `None` to the client, and
    # read from the settings instead (the properties of each platform).
    _ADDRESS: tuple[str, ...] = ()
    presets: str | list[str] | None = None

    def __init__(self, *, presets: str | list[str] | None = None, **kwargs):
        super().__init__(**dict.fromkeys(self._ADDRESS), **kwargs)
        self.presets = presets

    def _endpoint(self) -> settings.Endpoint:
        """The endpoint in use, if this model's platform's.

        Raises:
            EndpointError: If the API or another platform is set.
        """
        endpoint = settings.endpoint()
        if endpoint is None or endpoint.platform != self._PLATFORM:
            now = endpoint.label if endpoint else "the Prior Labs TabPFN API"
            raise EndpointError(
                f"this model was built for a {self._PLATFORM} endpoint, and Autofit "
                f"is set to use {now}: set one with {settings.HOW_TO_CONFIGURE}."
            )
        return endpoint

    def _call(self, fn: Callable[[], T]) -> T:
        """Run a request (`_call_with_retry`), in a slot (`_slot`)."""
        endpoint = self._endpoint()
        slot = _slot(endpoint)
        cancel = getattr(models._scope, "event", None)

        def held() -> T:
            with slot:
                # A request queued for the slot of an experiment that ended
                # meanwhile is not sent.
                if cancel is not None and cancel.is_set():
                    raise Canceled("the experiment ended; this TabPFN call is not made")
                return fn()

        try:
            return _call_with_retry(held, _retryable)
        except Exception as e:
            if isinstance(e, EndpointError) or not _is_endpoint_error(e):
                raise
            raise _endpoint_error(e, endpoint) from e

    def _invoke(self, X_test: ArrayLike, *args, **kwargs) -> dict:
        """The client's prediction request, its answer checked to be one.

        An answer that is not a JSON object with a `prediction` is the
        endpoint's fault, and counts toward the pause.
        """
        try:
            answer = super()._invoke(X_test, *args, **kwargs)
        except json.JSONDecodeError as e:
            raise self._no_prediction(f"not JSON: {e}") from e
        except AttributeError as e:
            # The client reads the answer's `model_id` with `.get`.
            if e.name != "get" or isinstance(e.obj, dict):
                raise
            raise self._no_prediction(f"a JSON {type(e.obj).__name__}") from e
        if not isinstance(answer, dict):
            raise self._no_prediction(f"a JSON {type(answer).__name__}")
        if answer.get("prediction") is None:
            raise self._no_prediction("no `prediction` in it")
        return answer

    def _no_prediction(self, why: str) -> EndpointError:
        where = self._endpoint().label.removeprefix("your ")
        return EndpointError(
            f"{where} answered something that is not a prediction ({why})"
        )

    def _build_tabpfn_config(self) -> dict:
        """The client's config, with the categorical columns and `presets`."""
        config = super()._build_tabpfn_config()
        indices = getattr(self, "categorical_indices_", None)
        if indices is not None:
            config.setdefault("categorical_features_indices", indices)
        if self.presets:
            config["presets"] = self.presets
        return config


class _ModelFieldsMixin:
    """The model and its systems beside `task_config`, for clients without them.

    `foundry` and `sagemaker` send neither; their one hook for top-level fields
    is the thinking block.
    """

    def _build_thinking_block(self) -> dict:
        return {
            **super()._build_thinking_block(),
            "model_version": MODEL_VERSION,
            "tabpfn_systems": [],
        }


class _UrlMixin(_EndpointMixin):
    """An HTTP endpoint's URL and key, read from the settings at each request."""

    _ADDRESS = ("endpoint_url", "api_key")

    @property
    def endpoint_url(self) -> str:
        return str(self._endpoint().url)

    @endpoint_url.setter
    def endpoint_url(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""

    @property
    def api_key(self) -> str | None:
        return settings.tabpfn_key(self.endpoint_url)

    @api_key.setter
    def api_key(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""


class _ContainerMixin(_UrlMixin):
    _PLATFORM = settings.CONTAINER


class _AzureMixin(_ModelFieldsMixin, _UrlMixin):
    _PLATFORM = settings.AZURE

    @property
    def api_key(self) -> str:
        key = settings.tabpfn_key(self.endpoint_url)
        if not key:
            raise EndpointError(
                f"no key for {self._endpoint().label}: give it with "
                f"`autofit configure` or {settings.KEY_VARIABLE}",
                "key",
            )
        return key

    @api_key.setter
    def api_key(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""


class _SageMakerMixin(_ModelFieldsMixin, _EndpointMixin):
    """A SageMaker endpoint, real-time or async, as the settings say at each request.

    Async inference is the client's own (`use_async`, `s3_bucket`, `s3_prefix`);
    its timeouts and poll interval stay the estimator's parameters.
    """

    _PLATFORM = settings.SAGEMAKER
    _ADDRESS = ("endpoint_name", "use_async", "s3_bucket")

    @property
    def endpoint_name(self) -> str:
        return str(self._endpoint().name)

    @property
    def use_async(self) -> bool:
        return self._endpoint().use_async

    @property
    def s3_bucket(self) -> str | None:
        return self._endpoint().s3_bucket

    @property
    def s3_prefix(self) -> str:
        return self._endpoint().s3_prefix or "async-io"

    @endpoint_name.setter
    def endpoint_name(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""

    @use_async.setter
    def use_async(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""

    @s3_bucket.setter
    def s3_bucket(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""

    @s3_prefix.setter
    def s3_prefix(self, value: object) -> None:
        """Ignored: the client sets it; the settings say."""

    def _runtime_client(self) -> object:
        if getattr(self, "_cached_client", None) is None:
            self._cached_client = _aws_client(
                self._endpoint(), "sagemaker-runtime", _SAGEMAKER_TIMEOUT_S
            )
        return self._cached_client

    def _s3_client(self) -> object:
        if getattr(self, "_cached_s3", None) is None:
            self._cached_s3 = _aws_client(self._endpoint(), "s3", _SAGEMAKER_TIMEOUT_S)
        return self._cached_s3

    def _invoke(self, X_test: ArrayLike, *args, **kwargs) -> dict:
        """The client's request, refused first when too large for real time."""
        rows = len(self.X_train_) + len(X_test)
        check_size(self._endpoint(), rows, np.shape(X_test)[1])
        return super()._invoke(X_test, *args, **kwargs)


_HOSTED_LEFT_OUT = ("endpoint_url", "api_key", "extra_headers")
_FOUNDRY_LEFT_OUT = ("endpoint_url", "api_key", "task")
_SAGEMAKER_LEFT_OUT = (
    "endpoint_name",
    "region_name",
    "boto_session",
    "use_async",
    "s3_bucket",
    "s3_prefix",
)


class _ContainerClassifier(
    _AutofitParamsMixin, _ProbaMixin, _ContainerMixin, hosted.TabPFNClassifier
):
    _PARAMS = param_names(
        hosted.TabPFNClassifier.__init__, "presets", left_out=_HOSTED_LEFT_OUT
    )


class _ContainerRegressor(
    _OutputTypeMixin, _AutofitParamsMixin, _ContainerMixin, hosted.TabPFNRegressor
):
    _PARAMS = param_names(
        hosted.TabPFNRegressor.__init__,
        "presets",
        "output_type",
        left_out=_HOSTED_LEFT_OUT,
    )


class _AzureClassifier(
    _AutofitParamsMixin, _ProbaMixin, _AzureMixin, foundry.TabPFNClassifier
):
    _PARAMS = param_names(
        foundry.estimator._FoundryBase.__init__, "presets", left_out=_FOUNDRY_LEFT_OUT
    )


class _AzureRegressor(
    _OutputTypeMixin, _AutofitParamsMixin, _AzureMixin, foundry.TabPFNRegressor
):
    _PARAMS = param_names(
        foundry.estimator._FoundryBase.__init__,
        "presets",
        "output_type",
        left_out=_FOUNDRY_LEFT_OUT,
    )


class _SageMakerClassifier(
    _AutofitParamsMixin, _ProbaMixin, _SageMakerMixin, sagemaker.TabPFNClassifier
):
    _PARAMS = param_names(
        sagemaker.TabPFNClassifier.__init__, "presets", left_out=_SAGEMAKER_LEFT_OUT
    )


class _SageMakerRegressor(
    _OutputTypeMixin, _AutofitParamsMixin, _SageMakerMixin, sagemaker.TabPFNRegressor
):
    _PARAMS = param_names(
        sagemaker.TabPFNRegressor.__init__,
        "presets",
        "output_type",
        left_out=_SAGEMAKER_LEFT_OUT,
    )


MODELS: dict[str, dict[str, type]] = {
    settings.CONTAINER: {
        "tabpfn": _ContainerClassifier,
        "tabpfn-regressor": _ContainerRegressor,
    },
    settings.AZURE: {"tabpfn": _AzureClassifier, "tabpfn-regressor": _AzureRegressor},
    settings.SAGEMAKER: {
        "tabpfn": _SageMakerClassifier,
        "tabpfn-regressor": _SageMakerRegressor,
    },
}


def model_classes() -> tuple[type, ...]:
    """Every endpoint estimator class."""
    return tuple(cls for by_name in MODELS.values() for cls in by_name.values())


def get_model(name: str, endpoint: settings.Endpoint, kwargs: dict) -> object:
    """`models.get_model`'s model `name` on `endpoint`, with its `kwargs`."""
    if endpoint.platform == settings.CONTAINER:
        # Parquet carries missing values exactly, and the model and its systems
        # are the client's own parameters here.
        kwargs["model_version"] = MODEL_VERSION
        kwargs["tabpfn_systems"] = []
        kwargs["payload_format"] = "parquet"
        kwargs.setdefault("timeout_s", _CONTAINER_TIMEOUT_S)
    elif endpoint.platform == settings.AZURE:
        kwargs.setdefault("timeout_s", _AZURE_TIMEOUT_S)
    return MODELS[endpoint.platform][name](**kwargs)


# --- checks ----------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """Whether Autofit can use an endpoint, why, and which setting is at fault.

    `concurrency`: the requests it takes at once, when its health says.
    """

    ok: bool
    detail: str
    field: str | None = None
    concurrency: int | None = None


def reachable(endpoint: settings.Endpoint, key: str | None = None) -> Check:
    """A quick check, for the doctor: the endpoint answers, without a prediction.

    A container's health, an Azure endpoint's scoring URL (a refused key shows),
    a SageMaker endpoint's status. With `key` in place of the saved one.
    """
    if endpoint.platform == settings.SAGEMAKER:
        return _sagemaker_status(endpoint)
    url = str(endpoint.url)
    key = settings.tabpfn_key(url) if key is None else key
    target = url
    if endpoint.platform == settings.CONTAINER:
        parts = urlsplit(url)
        head = parts.path.rpartition("/")[0]
        target = urlunsplit((parts.scheme, parts.netloc, f"{head}/health", "", ""))
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        response = httpx.get(target, headers=headers, timeout=_QUICK_TIMEOUT_S)
    except httpx.HTTPError as e:
        return Check(False, f"no answer from {url}: {e}", "address")
    where = endpoint.label.removeprefix("your ")
    if response.status_code in (401, 403):
        said = "has no key" if not key else "refused the key"
        return Check(False, f"{where} {said} (HTTP {response.status_code})", "key")
    if response.status_code >= 500:
        return Check(False, f"{where} answered HTTP {response.status_code}")
    if response.status_code in (404, 410) and endpoint.platform == settings.AZURE:
        # Nothing at the URL the user gave: a wrong path, or a deployment that
        # is gone. An Azure scoring URL that is there answers a GET with 405. A
        # container's `/health` is a path Autofit derives, which a gateway may
        # not pass on: its test prediction says.
        return Check(
            False,
            f"{where}: nothing at {target} (HTTP {response.status_code})",
            "address",
        )
    try:
        build = response.json()["build"]
        models_served = [str(m) for m in build["models"]]
    except (ValueError, KeyError, TypeError):
        return Check(True, f"{where} answers")
    if MODEL_VERSION not in models_served:
        return Check(
            False,
            f"{where} has no {MODEL_NAME} (it has {', '.join(models_served)})",
            "address",
        )
    limit = build.get("max_concurrent_requests")
    return Check(
        True,
        f"{where} serves {MODEL_NAME}",
        concurrency=limit if isinstance(limit, int) and limit > 0 else None,
    )


def _sagemaker_status(endpoint: settings.Endpoint) -> Check:
    """A SageMaker endpoint's status from `describe_endpoint`."""
    where = endpoint.label.removeprefix("your ")
    try:
        client = _aws_client(endpoint, "sagemaker", _QUICK_TIMEOUT_S)
        status = client.describe_endpoint(EndpointName=endpoint.name)
    except Exception as e:
        if not _is_endpoint_error(e):
            raise
        error = _endpoint_error(e, endpoint)
        if _aws_code(e) in ("AccessDeniedException", "AccessDenied"):
            # Allowed to invoke but not to describe: only a prediction tells.
            return Check(True, f"{where}: its status is not readable ({error})")
        return Check(False, str(error), error.field)
    state = status.get("EndpointStatus")
    if state != "InService":
        reason = status.get("FailureReason")
        return Check(False, f"{where} is {state}" + (f": {reason}" if reason else ""))
    return Check(True, f"{where} is InService")


def _check_timeouts(endpoint: settings.Endpoint) -> dict:
    """The check's own limits, shorter than an experiment's (`_CHECK_TIMEOUT_S`).

    A session's start waits for the check, and its caller waits only
    `control.REPLY_TIMEOUT_S` for the start: a check that outlasted it could start
    a session the caller was told had failed. A real-time SageMaker request ends
    at 60 s anyway.
    """
    if endpoint.platform == settings.SAGEMAKER:
        return {"async_timeout_s": _CHECK_TIMEOUT_S} if endpoint.use_async else {}
    return {"timeout_s": _CHECK_TIMEOUT_S}


def check(endpoint: settings.Endpoint, key: str | None = None) -> Check:
    """Whether Autofit can run on `endpoint`: it answers a test prediction.

    `reachable` first, then a fit and predict of a few rows through the same
    estimator every experiment uses, with `key` in place of the saved one. For
    setup and a session's start; the doctor only asks `reachable`.
    """
    began = time.monotonic()
    quick = reachable(endpoint, key)
    if not quick.ok:
        return quick
    X = pd.DataFrame(
        {"a": [float(i) for i in range(12)], "b": [i % 3 for i in range(12)]}
    )
    y = np.array([i % 2 for i in range(12)])
    where = endpoint.label.removeprefix("your ")
    started = time.monotonic()
    _retry_off.on = True
    try:
        with settings.using(endpoint, key):
            model = models.get_model("tabpfn", **_check_timeouts(endpoint))
            model.fit(X, y)
            proba = np.asarray(model.predict_proba(X.head(2)), dtype=float)
    except EndpointError as e:
        return Check(False, str(e), e.field)
    except (ValueError, KeyError, TypeError) as e:
        # An answer that is not a prediction (not JSON, or not the fields of one).
        return Check(False, f"{where} gave no usable prediction ({e})")
    finally:
        _retry_off.on = False
    if (
        proba.shape != (2, 2)
        or not np.isfinite(proba).all()
        or not np.allclose(proba.sum(axis=1), 1, atol=1e-3)
    ):
        return Check(
            False,
            f"{where} gave no usable prediction: probabilities of shape "
            f"{proba.shape} for 2 rows of 2 classes",
        )
    seconds = time.monotonic() - started
    if (took := time.monotonic() - began) > _CHECK_DEADLINE_S:
        # Each request has its own limits; together they can still outlast the
        # caller (a slow S3 upload, a slow connect and a slow answer).
        return Check(
            False,
            f"{where} answered a test prediction, but the check took {took:.0f} s: "
            f"more than the {_CHECK_DEADLINE_S:.0f} s a session's start waits",
        )
    return Check(
        True,
        f"{MODEL_NAME} on {where} answered a test prediction in {seconds:.1f} s",
        concurrency=quick.concurrency,
    )
