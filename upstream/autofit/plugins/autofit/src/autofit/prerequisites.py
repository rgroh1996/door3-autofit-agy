"""What Autofit needs to run: a TabPFN token, and uv to install it.

The agent's own program (Claude Code, Codex) is checked by its agent
(`autofit.agents`).

Standard library only: `autofit doctor` reads these on every Claude Code session
start and on `/af doctor`, without paying for pandas, scikit-learn and the TabPFN
client that `autofit.core` loads.
"""

from __future__ import annotations

import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

# Where to get a token, for the messages that ask for one.
TOKEN_URL = "https://platform.priorlabs.ai/account/api-keys"

# The TabPFN API, unless `TABPFN_CLIENT_API_URL` points the TabPFN client elsewhere.
API_URL = "https://api.priorlabs.ai"

# A token is one word of visible ASCII. Anything else, such as a pasted sentence or
# a line break, cannot go into the HTTP header that carries it.
_TOKEN_SHAPE = re.compile(r"[!-~]+")

# A token from `autofit login` lasts 30 days, and the API can sign it out sooner.
# A process that gets a 401 reads the token again (`core.models`), so a new sign-in
# reaches the processes that run. `TABPFN_TOKEN` is read from the environment a
# process started with: a new one takes a restart.
TOKEN_NOT_VALID = (
    "the TabPFN API token is not valid: sign in again with `autofit login` (in "
    "Claude Code: /af login), which also takes the place of a TABPFN_TOKEN the "
    f"API refuses; or set TABPFN_TOKEN to a valid API key from {TOKEN_URL}"
)
NO_TOKEN = (
    "no TabPFN API token: Autofit fits TabPFN through the API and needs a token. "
    "Sign in with `autofit login` (in Claude Code: /af login), or export "
    f"TABPFN_TOKEN=<an API key from {TOKEN_URL}>"
)

# Where TABPFN_TOKEN is usually set, for a message that asks to remove it.
_WHERE_SET = "a shell profile such as ~/.zshrc or ~/.bash_profile, typically"

# The oldest uv that installs Autofit: pyproject.toml's `required-version`, which
# hooks/session_start.sh checks too.
MIN_UV = (0, 11)


# The token `autofit login` saved, readable by the user alone.
# `AUTOFIT_LOGIN_TOKEN_FILE` moves it (the tests point it at nothing).
LOGIN_TOKEN_FILE = "~/.autofit/login_token"


def private_dir(path: Path) -> Path:
    """`path` as a folder only the user can open, made private if it exists.

    For Autofit's own folders only: a folder the user named keeps its mode.
    """
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def tabpfn_token() -> str | None:
    """The TabPFN API token: `TABPFN_TOKEN`, else the one `autofit login` saved."""
    return token_source()[0]


# The `TABPFN_TOKEN` the API refused in this process (`variable_refused`).
_refused_variable: str | None = None


def token_source() -> tuple[str | None, str | None]:
    """The token `tabpfn_token` returns, and where it came from.

    The source is "variable" (`TABPFN_TOKEN`, an API key the user set), "login"
    (`LOGIN_TOKEN_FILE`), or None with no token. The variable comes first, so
    that a key set on purpose wins over an older sign-in, unless it cannot work
    (malformed, or the API refused it in this process: `variable_refused`) and
    there is a sign-in to use instead.
    """
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if token and token != _refused_variable and token_well_formed(token):
        return token, "variable"
    saved = saved_login_token()
    if saved:
        return saved, "login"
    return (token, "variable") if token else (None, None)


def saved_login_token() -> str | None:
    """The token `autofit login` saved; None when there is none."""
    try:
        return login_token_file().read_text().strip() or None
    except OSError:
        return None


def via_plugin() -> bool:
    """Whether the Claude Code plugin started this process, where `/af` is the way.

    Its MCP server, its `autofit` runs and Claude's shell set `AUTOFIT_VIA_PLUGIN`.
    """
    return os.environ.get("AUTOFIT_VIA_PLUGIN") == "1"


# What the TabPFN API says of a token: none there, valid, refused, or it could
# not tell (no answer, or an error of its own: `token_accepted`).
Verdict = Literal["none", "valid", "refused", "unknown"]


def variable_verdict() -> Verdict:
    """The API's verdict on `TABPFN_TOKEN`; one request when it is set.

    A refused one gives way to the sign-in in this process too
    (`variable_refused`), as a 401 on it does: the doctor's own questions to
    the API then ask with the sign-in.
    """
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        return "none"
    verdict = _verdict(token)
    if verdict == "refused":
        variable_refused(token)
    return verdict


def sign_in_verdict() -> Verdict:
    """The API's verdict on the token `autofit login` saved; one request if any."""
    saved = saved_login_token()
    return _verdict(saved) if saved else "none"


def _verdict(token: str) -> Verdict:
    accepted = token_accepted(token)
    return "unknown" if accepted is None else "valid" if accepted else "refused"


def variable_refused(token: str) -> None:
    """The API refused `token`: when it is `TABPFN_TOKEN`, use the sign-in instead.

    For the rest of the process: a refused key cannot work, so the sign-in
    overrides no choice that did.
    """
    global _refused_variable
    if token == os.environ.get("TABPFN_TOKEN", "").strip():
        _refused_variable = token


def remove_variable(plugin: bool) -> str:
    """How to remove `TABPFN_TOKEN`, which a process reads only when it starts."""
    if plugin:
        return (
            f"remove TABPFN_TOKEN where it is set ({_WHERE_SET}), then restart "
            "Claude Code from a new terminal"
        )
    return (
        f"remove TABPFN_TOKEN where it is set ({_WHERE_SET}), then open a new "
        "terminal, or run `unset TABPFN_TOKEN` in this one"
    )


def variable_refused_text(plugin: bool, sign_in: Verdict) -> str:
    """What to do about a refused `TABPFN_TOKEN`, by the sign-in's verdict.

    With a sign-in that is valid, or that the API could not tell about, Autofit
    uses it instead; a refused (expired) one or none is fixed by signing in. The
    doctor's fix or tip and `autofit login`'s answer say it in these same words.
    """
    if sign_in in ("valid", "unknown"):
        valid = (
            ", which is valid"
            if sign_in == "valid"
            else "; the TabPFN API could not tell whether it is valid"
        )
        return (
            "TABPFN_TOKEN is refused by the TabPFN API, so Autofit uses your "
            f"sign-in{valid}. To stop this message, {remove_variable(plugin)}."
        )
    again = " again" if sign_in == "refused" else ""
    expired = ", and the TabPFN sign-in expired" if again else ""
    how = (
        f"Sign in{again} with /af login, or ask Claude to sign you in"
        if plugin
        else f"Sign in{again} with `autofit login`"
    )
    return (
        f"TABPFN_TOKEN is refused by the TabPFN API{expired}. {how}: Autofit then "
        "uses your sign-in in its place, with no restart. When you can, "
        f"{remove_variable(plugin)}; or set a valid API key from {TOKEN_URL} there."
    )


def token_fix(plugin: bool, expired: bool) -> str:
    """How to get a TabPFN token, by where it runs: none yet, or the sign-in expired.

    In Claude Code (`plugin`) the user signs in with `/af login`, or Claude
    starts it. A process reads the token again after a 401, so a new sign-in
    needs no restart. A refused `TABPFN_TOKEN` has its own words
    (`variable_refused_text`).
    """
    again = "expired or was signed out: sign in again" if expired else ""
    if plugin:
        if again:
            return (
                f"The TabPFN sign-in {again} with /af login, or ask Claude to sign "
                "you in; no restart needed."
            )
        return (
            "Sign in to TabPFN with /af login, or ask Claude to sign you in; it opens "
            "the browser and needs no restart. With an API key from "
            f"{TOKEN_URL}, set TABPFN_TOKEN in the shell you start Claude Code from "
            "instead."
        )
    lead = f"The TabPFN sign-in {again}: run" if again else "Run"
    return (
        f"{lead} `autofit login`, or export TABPFN_TOKEN=<an API key from {TOKEN_URL}>."
    )


def api_url() -> str:
    """The TabPFN API: `TABPFN_CLIENT_API_URL`, as the TabPFN client reads it."""
    return (os.environ.get("TABPFN_CLIENT_API_URL") or API_URL).rstrip("/")


def login_token_file() -> Path:
    """The login's token file: `AUTOFIT_LOGIN_TOKEN_FILE`, else `LOGIN_TOKEN_FILE`."""
    return Path(
        os.environ.get("AUTOFIT_LOGIN_TOKEN_FILE") or LOGIN_TOKEN_FILE
    ).expanduser()


def token_well_formed(token: str) -> bool:
    """Whether `token` has the characters a TabPFN API token can have."""
    return _TOKEN_SHAPE.fullmatch(token) is not None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect: urllib would send the token on to wherever it points."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def token_accepted(token: str) -> bool | None:
    """Whether the TabPFN API accepts `token`; None when it could not tell.

    It cannot tell when it does not answer, or answers with an error of its own.
    One authenticated GET of the API's cheapest route, `/protected/`.
    """
    if not token_well_formed(token):
        return False
    request = urllib.request.Request(
        api_url() + "/protected/",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with _OPENER.open(request, timeout=5):
            return True
    except urllib.error.HTTPError as e:
        # A 403 is also an account whose email is not verified: no verdict on the token.
        return False if e.code == 401 else None
    except OSError:
        return None


def program_version(exe: str) -> tuple[int, ...] | None:
    """`exe --version` as numbers.

    `2.1.354 (Claude Code)` → (2, 1, 354); `uv 0.13.5 (46776a95d …)` → (0, 13, 5).

    None when it does not answer or answers something else.
    """
    try:
        out = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"\d+(?:\.\d+)+", out)
    return tuple(int(p) for p in match.group().split(".")) if match else None
