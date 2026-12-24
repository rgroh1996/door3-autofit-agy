"""A TabPFN server on localhost for tests: `/health` and `/predict`, over real HTTP.

It answers `/health` as a TabPFN container does (`build.models`), and each
`/predict` with the next of the answers the test queued, else a 200 of the
right shape: for a classifier the training labels' prior (or its most frequent
label), for a regressor their mean, unless the test sets `prediction`. Every
predict request is kept, its JSON part parsed (`requests`), so a test can check
what the client sent. With a `key`, it answers as Azure does: 403 without a
key, 401 with another.

`FakeSageMakerRuntime` stands in for boto3's `sagemaker-runtime` client: it
sends each `invoke_endpoint` to the fake server, as SageMaker sends it to the
container, and raises a container's error as SageMaker does (`ModelError`).
"""

from __future__ import annotations

import email.parser
import email.policy
import io
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd


@dataclass
class Answer:
    """One queued answer to a predict: a status, a JSON body and headers."""

    status: int
    body: dict | list | None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class FakeServer:
    url: str
    models: list[str]
    health_status: int = 200
    # Queued answers to predicts, first in first out; then `predict_answer`.
    answers: list[Answer] = field(default_factory=list)
    # What a predict gets once the queue is empty, one per test row; None: the
    # training labels' prior or mean (`_prediction`).
    prediction: object = None
    requests: list[dict] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    # The key it takes (as a Bearer token); None: no key.
    key: str | None = None
    # What its health says it takes at once; None: it does not say.
    max_concurrent_requests: int | None = None


def _parts(content_type: str, body: bytes) -> dict[str, bytes]:
    """A multipart body's parts by name."""
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body
    )
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(
            decode=True
        )
        for part in message.iter_parts()
    }


def _prediction(task_config: dict, labels: pd.Series) -> object:
    """One row's answer from the training labels alone, as the request asks it."""
    if task_config["task"] == "regression":
        return float(labels.mean())
    prior = labels.value_counts(normalize=True).sort_index()
    if task_config["predict_params"]["output_type"] == "probas":
        return [float(p) for p in prior]
    top = prior.idxmax()
    return top.item() if hasattr(top, "item") else top


def _handler(server: FakeServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # quiet
            pass

        def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _refused(self) -> bool:
            """Whether the key is missing or wrong: answered as Azure does."""
            if server.key is None:
                return False
            sent = self.headers.get("Authorization")
            if sent == f"Bearer {server.key}":
                return False
            status = 403 if sent is None else 401
            data = b"key_auth_bad_header_forbidden" if sent is None else b"denied"
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True

        def do_GET(self) -> None:
            if self._refused():
                return
            if self.path != "/health":
                # A health at another path is not there; the scoring path is,
                # for POST only (as Azure answers a GET on it).
                if self.path.endswith("/health"):
                    self._send(404, {"message": "not found"})
                else:
                    self._send(405, {"message": "method not allowed"})
                return
            self._send(
                server.health_status,
                {
                    "is_alive": True,
                    "build": {
                        "models": server.models,
                        "default_model": server.models[-1] if server.models else None,
                        "devices": ["cuda:0", "cuda:1"],
                        **(
                            {"max_concurrent_requests": server.max_concurrent_requests}
                            if server.max_concurrent_requests
                            else {}
                        ),
                    },
                },
            )

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self._refused():
                return
            content_type = self.headers.get("Content-Type", "")
            if content_type.startswith("multipart/"):
                parts = _parts(content_type, body)
                request = json.loads(parts["request"])
                rows = len(pd.read_parquet(io.BytesIO(parts["x_test"])))
                labels = (
                    pd.read_parquet(io.BytesIO(parts["y_train"])).iloc[:, 0]
                    if "y_train" in parts
                    else pd.Series([0.0])
                )
                request["_parts"] = sorted(parts)
            else:
                request = json.loads(body)
                # `hosted` and `sagemaker` send `X_test`, `foundry` `x_test`.
                rows = len(request.get("X_test") or request.get("x_test") or [])
                labels = pd.Series([r[0] for r in request.get("y_train") or [[0.0]]])
            server.requests.append(request)
            server.headers.append(dict(self.headers))
            if server.answers:
                answer = server.answers.pop(0)
                self._send(answer.status, answer.body, answer.headers)
                return
            one = server.prediction
            if one is None:
                one = _prediction(request["task_config"], labels)
            self._send(200, {"prediction": [one] * rows})

    return Handler


@contextmanager
def fake_tabpfn_server(models: list[str] | None = None) -> Iterator[FakeServer]:
    """A fake TabPFN server on a free port of localhost, for the `with` block."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    server = FakeServer(
        url=f"http://127.0.0.1:{httpd.server_address[1]}",
        models=["v3.5", "v4"] if models is None else models,
    )
    httpd.RequestHandlerClass = _handler(server)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        httpd.shutdown()
        httpd.server_close()


class FakeS3:
    """boto3's `s3` client, in memory: what async inference stages there."""

    class exceptions:  # noqa: N801 - boto3's own name
        class NoSuchKey(Exception):
            pass

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_: object) -> dict:
        self.objects[(Bucket, Key)] = Body
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


class FakeSageMakerRuntime:
    """boto3's `sagemaker-runtime` client for an endpoint that runs `server`.

    Async inference reads its input from `s3` and writes the answer there, as
    SageMaker does.
    """

    def __init__(self, server: FakeServer, region: str, s3: FakeS3 | None = None):
        self.server = server
        self.meta = type("Meta", (), {"region_name": region})()
        self.endpoints: list[str] = []
        self.s3 = s3 or FakeS3()
        self.async_calls: list[str] = []

    def invoke_endpoint_async(
        self, *, EndpointName: str, InputLocation: str, InferenceId: str, **_: object
    ) -> dict:
        self.async_calls.append(InputLocation)
        bucket, key = InputLocation.removeprefix("s3://").split("/", 1)
        body = self.s3.objects[(bucket, key)]
        answer = self.invoke_endpoint(EndpointName=EndpointName, Body=body)
        out = f"async-out/{InferenceId}.json"
        self.s3.objects[(bucket, out)] = answer["Body"].read()
        return {"OutputLocation": f"s3://{bucket}/{out}"}

    def invoke_endpoint(self, *, EndpointName: str, Body: bytes, **_: object) -> dict:
        from botocore.exceptions import ClientError

        self.endpoints.append(EndpointName)
        request = urllib.request.Request(
            f"{self.server.url}/invocations",
            data=Body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return {"Body": io.BytesIO(response.read())}
        except urllib.error.HTTPError as e:
            raise ClientError(
                {
                    "Error": {"Code": "ModelError", "Message": "the model failed"},
                    "OriginalStatusCode": e.code,
                    "OriginalMessage": e.read().decode(),
                },
                "InvokeEndpoint",
            ) from None
