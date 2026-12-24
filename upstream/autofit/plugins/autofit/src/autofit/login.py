"""`autofit login`: sign in to the TabPFN API in a browser, from any machine.

It prints a link and a short code. The user opens the link on any device, signs
in, checks the code and approves. Meanwhile this polls the API and saves the
token it gets where `prerequisites.tabpfn_token` reads it. Nothing has to reach
this machine, so it also works over SSH and in containers (OAuth 2.0 device
authorization grant, RFC 8628).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx

from autofit.prerequisites import (
    LOGIN_TOKEN_FILE,
    Verdict,
    api_url,
    login_token_file,
    private_dir,
    sign_in_verdict,
    token_source,
    token_well_formed,
    variable_refused_text,
    variable_verdict,
    via_plugin,
)

CLIENT_ID = "autofit"
_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"
# RFC 8628 3.2 and 3.5: poll every 5 seconds unless told otherwise, and add 5
# seconds on each slow_down.
_DEFAULT_INTERVAL_S = 5
_SLOW_DOWN_STEP_S = 5
# RFC 8628 3.5 asks for backoff after a timeout. The cap keeps the wait after an
# approval short when the API comes back.
_MAX_INTERVAL_S = 60


class LoginError(Exception):
    """The sign-in did not give a token."""


def can_open_browser() -> bool:
    """False where a browser would open on another machine or in the terminal itself."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    # On Linux without a display, webbrowser picks a console browser such as
    # lynx, which takes over the terminal and blocks the login.
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def login(
    *,
    open_browser: bool,
    say: Callable[[str], None],
    force: bool = False,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Sign in through the browser and save the token, in one process.

    A login token the API still accepts is kept unless `force`: each sign-in makes
    a new token, and the API keeps a few per user, dropping the oldest, which can
    be the user's sign-in on the platform. On the user's own TabPFN endpoint
    there is nothing to sign in to (`_on_endpoint`).
    """
    if on_endpoint := _on_endpoint():
        return on_endpoint
    if not force and (already := _already_signed_in()):
        return already
    with client or _client(api_url()) as http:
        grant = _start(http)
        say(_open_text(grant))
        _open(grant, open_browser)
        say("Waiting for you to approve the code in the browser...")
        token = _poll(http, grant, sleep=sleep, clock=clock)
    return _saved(token)


def start(
    *,
    open_browser: bool,
    force: bool = False,
    client: httpx.Client | None = None,
    now: Callable[[], float] = time.time,
) -> dict:
    """The sign-in's first half: a code, the browser opened, and the link and code.

    For a caller that shows the link and code before it waits, as `/af login` and
    Claude do: `finish` then waits for the approval. The code waits in
    `pending_file`, readable by the user alone, until `finish` takes it.
    """
    if on_endpoint := _on_endpoint():
        return on_endpoint
    if not force and (already := _already_signed_in()):
        return {**already, "already": True}
    with client or _client(api_url()) as http:
        grant = _start(http)
        base = str(http.base_url).rstrip("/")
    pending = {
        "api_url": base,
        "device_code": grant["device_code"],
        "interval": grant.get("interval"),
        "expires_at": now() + grant["expires_in"],
    }
    _write_private(pending_file(), json.dumps(pending))
    opened = _open(grant, open_browser)
    return {
        "already": False,
        "browser_opened": opened,
        "verification_uri": grant["verification_uri"],
        "verification_uri_complete": grant.get("verification_uri_complete")
        or grant["verification_uri"],
        "user_code": grant["user_code"],
        "expires_in": grant["expires_in"],
        "text": _open_text(grant),
    }


def finish(
    *,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], float] = time.time,
) -> dict:
    """The sign-in's second half: wait for the approval, then save the token."""
    path = pending_file()
    try:
        pending = json.loads(path.read_text())
        grant = {
            "device_code": pending["device_code"],
            "interval": pending.get("interval"),
            "expires_in": pending["expires_at"] - now(),
        }
        base = pending["api_url"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise LoginError(
            "no sign-in is waiting: start one with `autofit login --start`"
        ) from e
    try:
        with client or _client(base) as http:
            token = _poll(http, grant, sleep=sleep, clock=clock)
    finally:
        # Whatever the answer, the code is spent: the next sign-in starts anew.
        path.unlink(missing_ok=True)
    return _saved(token)


def pending_file() -> Path:
    """Where `start` keeps the code for `finish`: next to the login's token."""
    token = login_token_file()
    return token.with_name(f"{token.name}.pending")


def _on_endpoint() -> dict | None:
    """The answer when Autofit runs on the user's endpoint, which has no sign-in."""
    from autofit import settings

    endpoint = settings.endpoint()
    if endpoint is None:
        return None
    return {
        "already": True,
        "text": f"Autofit uses {endpoint.label}; there is nothing to sign in to. "
        "`autofit configure --tabpfn-api` switches to the Prior Labs TabPFN API.",
    }


def _client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=30)


def _already_signed_in() -> dict | None:
    """The answer when the saved login token still works, else None.

    The saved token, not `tabpfn_token`: with `TABPFN_TOKEN` set, a valid sign-in
    is still kept rather than replaced. When the variable is refused, the answer
    leads with that: signing in again would not change anything.
    """
    if sign_in_verdict() != "valid":
        return None
    path = login_token_file()
    plugin = via_plugin()
    variable = variable_verdict()
    text = f"Already signed in: the token in {path} is valid. "
    if variable == "refused":
        text += variable_refused_text(plugin, "valid")
    else:
        again = "/af login --force" if plugin else "`autofit login --force`"
        note = _variable_note(variable)
        text += (
            f"{note} To sign in again: {again}."
            if note
            else f"To sign in again, for another account: {again}."
        )
    return {"token_file": str(path), "text": text}


def _variable_note(variable: Verdict) -> str:
    """`TABPFN_TOKEN` next to a sign-in, when it is set and not refused.

    It comes first then; a refused one gives way to the sign-in
    (`prerequisites.token_source`), which `variable_refused_text` says.
    """
    if variable == "valid":
        return (
            "Autofit uses TABPFN_TOKEN instead, which is set and valid; remove it "
            "to use the sign-in."
        )
    if variable == "unknown":
        return "TABPFN_TOKEN is set and comes first while the TabPFN API accepts it."
    return ""


def _open_text(grant: dict) -> str:
    return (
        f"To sign in, open {grant['verification_uri']} on any device and enter "
        f"the code {grant['user_code']}."
    )


def _open(grant: dict, open_browser: bool) -> bool:
    """Open the link, code filled in, where a browser opens here; whether it did."""
    if not (open_browser and can_open_browser()):
        return False
    link = grant.get("verification_uri_complete") or grant["verification_uri"]
    if urlparse(link).scheme not in ("http", "https"):
        return False
    return bool(webbrowser.open(link))


def status() -> dict:
    """Whether a token is there, and where from; no call to the API, so it is cheap.

    `stamp` changes when the token does (a new sign-in replaces the file), so a
    caller that polls can tell a new token from the one it already knows. It
    carries the file's time whatever the source: a sign-in next to a refused
    `TABPFN_TOKEN` takes its place, and the mod looks for that change.
    """
    _, source = token_source()
    try:
        saved = login_token_file().stat().st_mtime_ns
    except OSError:
        saved = 0
    where = {
        "variable": "TABPFN_TOKEN is set",
        "login": f"signed in ({login_token_file()})",
    }
    return {
        "signed_in": source is not None,
        "source": source,
        "stamp": f"{source}:{saved}" if source else None,
        "text": where.get(source, "not signed in: run `autofit login`"),
    }


def _saved(token: str) -> dict:
    """Save the token; where, and whether Autofit will use it."""
    path = _write_private(login_token_file(), token)
    text = f"Signed in. The token is saved in {path}."
    variable = variable_verdict()
    if variable == "refused":
        text += f" {variable_refused_text(via_plugin(), 'valid')}"
    elif note := _variable_note(variable):
        text += f" {note}"
    # The mod says so under the prompt: Autofit does not use the new sign-in.
    return {
        "token_file": str(path),
        "text": text,
        "variable_first": variable in ("valid", "unknown"),
    }


def _start(http: httpx.Client) -> dict:
    try:
        resp = http.post("/auth/device/code", data={"client_id": CLIENT_ID})
    except httpx.RequestError as e:
        raise LoginError(f"could not reach {http.base_url}: {e}") from e
    try:
        body = resp.json()
    except ValueError:
        body = None
    match resp.status_code, body:
        case 200, {
            "device_code": str(),
            "user_code": str(),
            "verification_uri": str(),
            "expires_in": int() | float(),
        }:
            return body
        case status, {"error": str(error)}:
            raise LoginError(f"the API refused to start a sign-in ({status}): {error}")
        case status, _:
            raise LoginError(f"the API refused to start a sign-in ({status})")


def _poll(
    http: httpx.Client,
    grant: dict,
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> str:
    interval = grant.get("interval")
    if not isinstance(interval, int | float) or interval <= 0:
        interval = _DEFAULT_INTERVAL_S
    deadline = clock() + grant["expires_in"]
    poll = {
        "grant_type": _GRANT_TYPE,
        "device_code": grant["device_code"],
        "client_id": CLIENT_ID,
    }
    while clock() < deadline:
        sleep(interval)
        try:
            resp = http.post("/auth/device/token", data=poll)
            body = resp.json()
        except httpx.TimeoutException:
            interval = min(interval * 2, _MAX_INTERVAL_S)
            continue
        except (httpx.RequestError, ValueError):
            # A dropped connection or a proxy's error page: the code is still
            # valid on the server, so keep waiting until it expires.
            continue
        if resp.status_code >= 500:
            continue
        match resp.status_code, body:
            case 200, {"access_token": str(token)} if token_well_formed(token):
                return token
            case 200, {"access_token": _}:
                # Never saved: it would replace a working token with a broken one.
                raise LoginError(
                    "the API sent a token that is not valid; run autofit login again"
                )
            case 429, _:
                # A rate limit in front of the API: wait longer, as on slow_down.
                interval = min(interval + _SLOW_DOWN_STEP_S, _MAX_INTERVAL_S)
            case _, {"error": "authorization_pending"}:
                pass
            case _, {"error": "slow_down"}:
                interval += _SLOW_DOWN_STEP_S
            case _, {"error": "access_denied"}:
                raise LoginError("the sign-in was denied in the browser")
            case _, {"error": "expired_token"}:
                break
            case _, {"error": "invalid_grant"}:
                raise LoginError(
                    "the API no longer knows this code; run autofit login again"
                )
            case status, {"error": str(error)}:
                raise LoginError(f"the sign-in failed ({status}): {error}")
            case status, dict():
                raise LoginError(f"the sign-in failed ({status})")
            case _:
                pass  # Not an OAuth answer, like a proxy's page: keep waiting.
    raise LoginError("the code expired before it was approved; run autofit login again")


def _write_private(path: Path, text: str) -> Path:
    """Write `text` readable by the user alone, replacing the file at once."""
    if path.parent == Path(LOGIN_TOKEN_FILE).expanduser().parent:
        private_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates the file new, with mode 0600, so no other user can open
    # it first or read it while it is written.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return path
