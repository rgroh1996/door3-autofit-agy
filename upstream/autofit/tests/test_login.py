"""`autofit login`: the device sign-in against a fake API, and where the token goes."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import httpx
import pytest

from autofit import login, prerequisites
from autofit.prerequisites import api_url, tabpfn_token, variable_refused_text
from autofit.session.cli import main

GRANT = {
    "device_code": "dc-1",
    "user_code": "BCDF-GHJK",
    "verification_uri": "https://platform.example/device",
    "verification_uri_complete": "https://platform.example/device?user_code=BCDF-GHJK",
    "expires_in": 600,
    "interval": 5,
}


@pytest.fixture
def token_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "autofit" / "login_token"
    monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(path))
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    return path


Poll = tuple[int, dict] | httpx.Response | Exception


def _api(polls: list[Poll], grant: dict = GRANT) -> tuple[httpx.Client, list[dict]]:
    """A client whose API answers the code request, then each poll in turn."""
    seen: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        form = dict(httpx.QueryParams(request.content.decode()))
        seen.append({"path": request.url.path, **form})
        if request.url.path == "/auth/device/code":
            return httpx.Response(200, json=grant)
        match polls.pop(0):
            case Exception() as e:
                raise e
            case httpx.Response() as resp:
                return resp
            case (status, body):
                return httpx.Response(status, json=body)

    client = httpx.Client(
        base_url="https://api.example", transport=httpx.MockTransport(handle)
    )
    return client, seen


def test_login__saves_the_approved_token_for_the_user_alone(token_file: Path) -> None:
    client, seen = _api(
        [
            (400, {"error": "authorization_pending"}),
            (200, {"access_token": "tabpfn_sk_new", "token_type": "Bearer"}),
        ]
    )
    said: list[str] = []
    waits: list[float] = []

    out = login.login(
        open_browser=False, client=client, sleep=waits.append, say=said.append
    )

    assert out["token_file"] == str(token_file)
    assert tabpfn_token() == "tabpfn_sk_new"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert "https://platform.example/device" in said[0] and "BCDF-GHJK" in said[0]
    assert seen[0] == {"path": "/auth/device/code", "client_id": "autofit"}
    assert seen[1]["grant_type"] == "urn:ietf:params:oauth:grant-type:device_code"
    assert seen[1]["device_code"] == "dc-1"
    assert waits == [5, 5]
    # Neither the token nor the device code, which can collect it, is shown.
    shown = json.dumps(out) + "\n".join(said)
    assert "tabpfn_sk_new" not in shown and "dc-1" not in shown


def test_login__slow_down_adds_five_seconds(token_file: Path) -> None:
    client, _ = _api(
        [
            (400, {"error": "slow_down"}),
            (200, {"access_token": "tabpfn_sk_new"}),
        ]
    )
    waits: list[float] = []

    login.login(
        open_browser=False, client=client, sleep=waits.append, say=lambda _: None
    )

    assert waits == [5, 10]


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ("access_denied", "denied"),
        ("expired_token", "expired"),
        ("invalid_grant", "run autofit login again"),
        ("unsupported_grant_type", r"\(400\): unsupported_grant_type"),
    ],
)
def test_login__a_refusal_ends_it_without_a_token(
    token_file: Path, error: str, message: str
) -> None:
    client, _ = _api([(400, {"error": error})])

    with pytest.raises(login.LoginError, match=message):
        login.login(
            open_browser=False, client=client, sleep=lambda _: None, say=lambda _: None
        )

    assert not token_file.exists()


@pytest.mark.parametrize(
    ("accepted", "says"),
    [
        (False, "so Autofit uses your sign-in"),
        (True, "Autofit uses TABPFN_TOKEN instead, which is set and valid"),
        (None, "TABPFN_TOKEN is set and comes first while the TabPFN API accepts"),
    ],
)
def test_login__says_which_of_tabpfn_token_and_the_new_sign_in_is_used(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    accepted: bool | None,
    says: str,
) -> None:
    monkeypatch.setenv("TABPFN_TOKEN", "tabpfn_sk_env")
    monkeypatch.setattr(prerequisites, "token_accepted", lambda _: accepted)
    client, _ = _api([(200, {"access_token": "tabpfn_sk_new"})])

    out = login.login(
        open_browser=False, client=client, sleep=lambda _: None, say=lambda _: None
    )

    assert out["text"].startswith("Signed in.") and says in out["text"]
    # The mod says so under the prompt: the sign-in is not what Autofit uses.
    assert out["variable_first"] is (accepted is not False)


def test_login__nothing_else_comes_first__no_notice(token_file: Path) -> None:
    client, _ = _api([(200, {"access_token": "tabpfn_sk_new"})])

    out = login.login(
        open_browser=False, client=client, sleep=lambda _: None, say=lambda _: None
    )

    assert out["text"] == f"Signed in. The token is saved in {token_file}."
    assert tabpfn_token() == "tabpfn_sk_new"


def test_api_url__follows_the_tabpfn_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TABPFN_CLIENT_API_URL", raising=False)
    assert api_url() == "https://api.priorlabs.ai"

    monkeypatch.setenv("TABPFN_CLIENT_API_URL", "https://dev.example/")
    assert api_url() == "https://dev.example"


def test__main__login_failure__exit_code_1_and_json_error(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(**_: object) -> dict:
        raise login.LoginError("the sign-in was denied in the browser")

    monkeypatch.setattr(login, "login", refuse)

    assert main(["login", "--no-browser", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "error": "the sign-in was denied in the browser"
    }


def test_login__keeps_polling_through_server_and_network_errors(
    token_file: Path,
) -> None:
    client, _ = _api(
        [
            (503, {"detail": "unavailable"}),
            httpx.Response(502, text="<html>Bad gateway</html>"),
            httpx.ConnectError("connection reset"),
            httpx.DecodingError("truncated gzip body"),
            (400, ["not", "an", "object"]),
            (429, {"detail": "rate limited"}),
            (200, {"access_token": "tabpfn_sk_new"}),
        ]
    )

    login.login(
        open_browser=False, client=client, sleep=lambda _: None, say=lambda _: None
    )

    assert tabpfn_token() == "tabpfn_sk_new"


def test_login__backs_off_after_timeouts(token_file: Path) -> None:
    client, _ = _api(
        [httpx.ConnectTimeout("slow")] * 5
        + [(400, {"error": "authorization_pending"})]
        + [(200, {"access_token": "tabpfn_sk_new"})]
    )
    waits: list[float] = []

    login.login(
        open_browser=False, client=client, sleep=waits.append, say=lambda _: None
    )

    assert waits == [5, 10, 20, 40, 60, 60, 60]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx.ConnectError("refused"), "could not reach https://api.example"),
        (
            httpx.Response(400, json={"error": "invalid_client"}),
            r"\(400\): invalid_client",
        ),
        (httpx.Response(503, text="<html>down</html>"), r"\(503\)$"),
        (httpx.Response(200, json=["not", "a", "grant"]), r"\(200\)$"),
        (
            httpx.Response(
                200, json={k: v for k, v in GRANT.items() if k != "expires_in"}
            ),
            r"\(200\)$",
        ),
        (httpx.Response(200, json={**GRANT, "expires_in": None}), r"\(200\)$"),
    ],
)
def test_login__says_why_the_sign_in_did_not_start(
    token_file: Path, answer: httpx.Response | Exception, message: str
) -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = httpx.Client(
        base_url="https://api.example", transport=httpx.MockTransport(handle)
    )

    with pytest.raises(login.LoginError, match=message):
        login.login(
            open_browser=False, client=client, sleep=lambda _: None, say=lambda _: None
        )


def test_login__gives_up_when_the_code_expires_without_an_answer(
    token_file: Path,
) -> None:
    client, _ = _api([httpx.ConnectError("down")] * 200)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(login.LoginError, match="expired"):
        login.login(
            open_browser=False,
            client=client,
            sleep=sleep,
            clock=lambda: now[0],
            say=lambda _: None,
        )


def test_login__works_without_the_optional_grant_fields(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    optional = ("interval", "verification_uri_complete")
    grant = {k: v for k, v in GRANT.items() if k not in optional}
    client, _ = _api([(200, {"access_token": "tabpfn_sk_new"})], grant=grant)
    opened: list[str] = []
    waits: list[float] = []
    monkeypatch.setattr(login, "can_open_browser", lambda: True)
    monkeypatch.setattr(login.webbrowser, "open", opened.append)

    login.login(
        open_browser=True, client=client, sleep=waits.append, say=lambda _: None
    )

    assert opened == [GRANT["verification_uri"]]
    assert waits == [5]


def test_login__null_optional_grant_fields__the_defaults(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant = {**GRANT, "interval": None, "verification_uri_complete": None}
    client, _ = _api([(200, {"access_token": "tabpfn_sk_new"})], grant=grant)
    opened: list[str] = []
    waits: list[float] = []
    monkeypatch.setattr(login, "can_open_browser", lambda: True)
    monkeypatch.setattr(login.webbrowser, "open", opened.append)

    login.login(
        open_browser=True, client=client, sleep=waits.append, say=lambda _: None
    )

    assert opened == [GRANT["verification_uri"]]
    assert waits == [5]


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("darwin", {}, True),
        ("darwin", {"SSH_CONNECTION": "1.2.3.4 22 5.6.7.8 22"}, False),
        ("linux", {"SSH_TTY": "/dev/pts/0", "DISPLAY": ":0"}, False),
        ("linux", {}, False),
        ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, True),
    ],
)
def test_can_open_browser__not_over_ssh_or_without_a_display(
    monkeypatch: pytest.MonkeyPatch, platform: str, env: dict, expected: bool
) -> None:
    for name in ("SSH_CONNECTION", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(login.sys, "platform", platform)

    assert login.can_open_browser() is expected


def test_write_private__leaves_no_partial_file_when_it_fails(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(login.os, "replace", fail)

    with pytest.raises(OSError):
        login._write_private(token_file, "tabpfn_sk_new")

    assert list(token_file.parent.iterdir()) == []


def test_login__a_rate_limit_waits_longer(token_file: Path) -> None:
    client, _ = _api(
        [(429, {"detail": "rate limited"}), (200, {"access_token": "tabpfn_sk_new"})]
    )
    waits: list[float] = []

    login.login(open_browser=False, client=client, sleep=waits.append, say=print)

    assert waits == [5, 10]


@pytest.mark.parametrize("bad", ["", "   ", "tabpfn sk", "tabpfn_sk\nx"])
def test_login__a_malformed_token__refused_and_the_saved_one_kept(
    token_file: Path, bad: str
) -> None:
    token_file.parent.mkdir(parents=True)
    token_file.write_text("tabpfn_sk_working\n")
    client, _ = _api([(200, {"access_token": bad})])

    with pytest.raises(login.LoginError, match="not valid") as raised:
        login.login(open_browser=False, client=client, sleep=lambda _: None, say=print)

    assert tabpfn_token() == "tabpfn_sk_working"
    assert bad.strip() == "" or bad not in str(raised.value)


@pytest.mark.parametrize(
    ("accepted", "signs_in"), [(True, False), (False, True), (None, True)]
)
def test_login__a_valid_login_token__kept_unless_forced(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    accepted: bool | None,
    signs_in: bool,
) -> None:
    # Each sign-in makes a token, and the API drops the oldest past a few.
    token_file.parent.mkdir(parents=True)
    token_file.write_text("tabpfn_sk_old\n")
    monkeypatch.setattr(prerequisites, "token_accepted", lambda _: accepted)

    for force in (False, True):
        client, seen = _api([(200, {"access_token": f"tabpfn_sk_{force}"})])
        out = login.login(
            open_browser=False,
            force=force,
            client=client,
            sleep=lambda _: None,
            say=lambda _: None,
        )
        assert bool(seen) is (signs_in or force)
        if not seen:
            assert "Already signed in" in out["text"] and "--force" in out["text"]

    assert tabpfn_token() == "tabpfn_sk_True"


def test__main__login_success__json_on_stdout_and_the_link_on_stderr(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client, _ = _api([(200, {"access_token": "tabpfn_sk_new"})])
    real = login.login
    monkeypatch.setattr(
        login,
        "login",
        lambda **kw: real(**kw, client=client, sleep=lambda _: None),
    )

    assert main(["login", "--no-browser", "--json"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["token_file"] == str(token_file)
    assert "BCDF-GHJK" in err and "BCDF-GHJK" not in out
    assert "tabpfn_sk_new" not in out + err


def test_start_then_finish__the_link_and_code_first_then_the_token(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `/af login` and Claude show the code before they wait: two processes.
    opened: list[str] = []
    monkeypatch.setattr(login, "can_open_browser", lambda: True)
    monkeypatch.setattr(
        login.webbrowser, "open", lambda url: opened.append(url) or True
    )
    started = login.start(open_browser=True, client=_api([])[0], now=lambda: 1000.0)

    pending = login.pending_file()
    assert started["user_code"] == "BCDF-GHJK" and started["browser_opened"] is True
    assert started["verification_uri"] == "https://platform.example/device"
    assert opened == [GRANT["verification_uri_complete"]]
    assert stat.S_IMODE(pending.stat().st_mode) == 0o600
    assert not token_file.exists()
    # The device code collects the token: it stays in the pending file alone.
    assert "dc-1" not in json.dumps(started)

    client, seen = _api(
        [(400, {"error": "authorization_pending"}), (200, {"access_token": "tok_new"})]
    )
    waits: list[float] = []
    out = login.finish(client=client, sleep=waits.append, now=lambda: 1010.0)

    assert tabpfn_token() == "tok_new"
    assert not pending.exists()
    assert seen[-1]["device_code"] == "dc-1"
    assert waits == [5, 5]
    assert out["text"] == f"Signed in. The token is saved in {token_file}."


def test_finish__nothing_started__says_how_to_start(token_file: Path) -> None:
    with pytest.raises(login.LoginError, match="autofit login --start"):
        login.finish(client=_api([])[0])


def test_finish__the_code_expired__refused_and_the_pending_code_gone(
    token_file: Path,
) -> None:
    login.start(open_browser=False, client=_api([])[0], now=lambda: 1000.0)
    client, _ = _api([(400, {"error": "authorization_pending"})])

    with pytest.raises(login.LoginError, match="expired"):
        login.finish(client=client, sleep=lambda _: None, now=lambda: 1000.0 + 601)

    assert not login.pending_file().exists() and not token_file.exists()


def test_start__already_signed_in__starts_nothing(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_file.parent.mkdir(parents=True)
    token_file.write_text("tok_old\n")
    monkeypatch.setattr(prerequisites, "token_accepted", lambda _: True)
    client, seen = _api([])

    out = login.start(open_browser=False, client=client)

    assert out["already"] is True and "Already signed in" in out["text"]
    assert seen == [] and not login.pending_file().exists()


@pytest.mark.parametrize(
    ("shell", "saved", "source"),
    [("", None, None), ("", "s3cr3t", "login"), ("env-s3cr3t", "s3cr3t", "variable")],
)
def test_status__where_the_token_comes_from_without_the_api(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    shell: str,
    saved: str | None,
    source: str | None,
) -> None:
    monkeypatch.setenv("TABPFN_TOKEN", shell)
    monkeypatch.setattr(
        prerequisites, "token_accepted", lambda _: pytest.fail("asked the API")
    )
    if saved:
        token_file.parent.mkdir(parents=True)
        token_file.write_text(saved)

    out = login.status()

    assert (out["signed_in"], out["source"]) == (source is not None, source)
    assert "s3cr3t" not in out["text"]


def test__main__login_start_and_finish__json(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clients = iter([_api([])[0], _api([(200, {"access_token": "tok_new"})])[0]])
    monkeypatch.setattr(login, "_client", lambda _: next(clients))
    monkeypatch.setattr(login.time, "sleep", lambda _: None)

    assert main(["login", "--start", "--no-browser", "--json"]) == 0
    started = json.loads(capsys.readouterr().out)
    assert main(["login", "--finish", "--json"]) == 0
    finished = json.loads(capsys.readouterr().out)
    assert main(["login", "--status", "--json"]) == 0
    status = json.loads(capsys.readouterr().out)

    assert started["user_code"] == "BCDF-GHJK" and started["browser_opened"] is False
    assert finished["token_file"] == str(token_file)
    assert status["signed_in"] is True and status["source"] == "login"


@pytest.mark.parametrize("plugin", [True, False])
@pytest.mark.parametrize("variable", ["refused", "valid", None])
def test_start__a_valid_sign_in_kept__says_what_tabpfn_token_does(
    token_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    plugin: bool,
    variable: str | None,
) -> None:
    # Whatever TABPFN_TOKEN does, a valid sign-in is kept: no new token is made
    # (each counts toward the server's cap).
    if plugin:
        monkeypatch.setenv("AUTOFIT_VIA_PLUGIN", "1")
    if variable:
        monkeypatch.setenv("TABPFN_TOKEN", f"env-{variable}")
    token_file.parent.mkdir(parents=True)
    token_file.write_text("tok_old\n")
    monkeypatch.setattr(prerequisites, "token_accepted", lambda t: t != "env-refused")
    client, seen = _api([])

    out = login.start(open_browser=False, client=client)

    assert out["already"] is True and seen == []
    text = out["text"]
    assert text.startswith(f"Already signed in: the token in {token_file} is valid.")
    force = "/af login --force" if plugin else "`autofit login --force`"
    if variable == "refused":
        # The sign-in is fine and in use; the variable is what to remove, and
        # signing in again would change nothing.
        assert text.endswith(variable_refused_text(plugin, "valid"))
        assert "login --force" not in text
    elif variable == "valid":
        assert "Autofit uses TABPFN_TOKEN instead" in text
        assert text.endswith(f"To sign in again: {force}.")
    else:
        assert "TABPFN_TOKEN" not in text
        assert text.endswith(f"To sign in again, for another account: {force}.")


def test_status__the_stamp_changes_with_a_new_sign_in(token_file: Path) -> None:
    assert login.status()["stamp"] is None
    login._write_private(token_file, "tok_1")
    first = login.status()["stamp"]
    os.utime(token_file, ns=(1, 1))
    login._write_private(token_file, "tok_2")

    assert first and first.startswith("login:")
    assert login.status()["stamp"] not in (None, first)


@pytest.mark.parametrize("bad_uri", ["file:///etc/passwd", "javascript:alert(1)"])
def test_open__non_http_uri__does_not_open_browser(
    monkeypatch: pytest.MonkeyPatch, bad_uri: str
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(login, "can_open_browser", lambda: True)
    monkeypatch.setattr(
        login.webbrowser, "open", lambda url: opened.append(url) or True
    )

    assert not login._open({"verification_uri": bad_uri}, open_browser=True)
    assert opened == []


def test_write_private__default_folder__made_private_even_if_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("AUTOFIT_LOGIN_TOKEN_FILE", raising=False)
    folder = tmp_path / ".autofit"
    folder.mkdir(mode=0o755)
    folder.chmod(0o755)

    login._write_private(folder / "login_token", "tabpfn_sk_x")

    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


def test_write_private__a_folder_the_user_named__keeps_its_mode(
    token_file: Path,
) -> None:
    token_file.parent.mkdir(mode=0o755)
    token_file.parent.chmod(0o755)

    login._write_private(token_file, "tabpfn_sk_x")

    assert stat.S_IMODE(token_file.parent.stat().st_mode) == 0o755
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
