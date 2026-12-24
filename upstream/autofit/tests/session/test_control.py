"""Session commands end to end: real host processes, fake Claude Code and TabPFN.

Each command runs in this process and returns; the host it started works on in
its own process, as it does under the CLI and the MCP server.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from session_helpers import (
    CALL_COST,
    CONFIG,
    churn_csv,
    fake_env,
    hold_host_lock,
    orders_csv,
    read_events,
    yes_no,
)

from autofit.core import usage
from autofit.core.usage import TokensLeft
from autofit.prerequisites import variable_refused_text
from autofit.session import control, sessions
from autofit.session.sessions import pid_alive, read_meta
from tests.plugin_install import fake_uv


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The fake Claude Code and TabPFN, for the hosts the tests start."""
    env = fake_env(tmp_path)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return env


def _until(check: object, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while not check():  # type: ignore[operator]
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met")
        time.sleep(0.2)


def _start(tmp_path: Path, env: dict[str, str], **config: object) -> dict:
    """Start a session whose host runs with `env` over this environment."""
    with mock.patch.dict(os.environ, env):
        return control.start(
            churn_csv(tmp_path / "churn.csv"),
            target="churn",
            config={**CONFIG, **config},
            session_root=tmp_path / "sessions",
        )


def test__start__fit_outlives_the_caller_and_steering_clients(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    started = _start(tmp_path, {**env, "FAKE_CLAUDE_HANG": "1"}, max_iterations=10)
    sid = started["session_id"]
    _until(
        lambda: any(
            r["name"] == "fake_exp_1"
            for r in control.status(sid, session_root=root)["recent"]
        )
    )
    pid = read_meta(started["session_dir"])["pid"]
    socket_mode = Path(read_meta(started["session_dir"])["socket"]).stat().st_mode
    steered = control.steer(sid, "try a tenure ratio", session_root=root)
    time.sleep(1)  # a host that exits on the steering client's leave would by now
    during = control.status(sid, session_root=root)
    host_alive = pid_alive(pid)
    stopped = control.stop(sid, session_root=root)
    finished = control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    out = control.results(sid, session_root=root)

    assert started["state"] == "fitting" and started["rows"] == 1200
    assert socket_mode & 0o777 == 0o600  # owner-only from the moment it exists
    assert started["config"]["model"] == "claude-opus-5-6"
    assert steered["delivered"] == "steer"
    assert during["state"] == "fitting" and during["running"] and host_alive
    assert stopped["text"].startswith("Stopped: no experiment was running")
    assert finished["finished"] and finished["state"] == "fitted"
    assert out["best"] is not None and out["baseline_score"] is not None
    project = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve()
    report = project / f"autofit-report-{sid}.html"
    assert out["report"] == str(report) and report.is_file()
    # Moved away: the session folder's own copy.
    report.unlink()
    kept = control.results(sid, session_root=root)["report"]
    assert kept.endswith("report.html") and Path(kept).is_file()
    assert out["model_path"] and "cloudpickle.load" in out["load_model"]
    _until(lambda: not pid_alive(pid))  # nothing runs and no client is left


def test__steer__fitted_session_without_host__note_for_the_next_round(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    started = _start(tmp_path, env)
    sid = started["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    _until(lambda: read_meta(started["session_dir"])["pid"] is None)

    steered = control.steer(sid, "try a tenure ratio", session_root=root)
    status = control.status(sid, session_root=root)
    more = control.continue_fit(sid, 1, session_root=root)
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    _until(lambda: read_meta(started["session_dir"])["pid"] is None)
    context = (Path(started["session_dir"]) / "work" / "context.md").read_text()
    rates = churn_csv(tmp_path / "rates.csv", n=50)
    own = Path(started["session_dir"]) / "work" / "train.py"
    pointed = control.steer(
        sid,
        f"learn from {rates}, and from {own}; the data is {tmp_path / 'churn.csv'}",
        session_root=root,
    )

    assert steered["delivered"] == "note" and steered["warnings"] == []
    assert status["notes_for_next_round"] == ["try a tenure ratio"]
    assert more["round"] == 2 and more["notes"] == ["try a tenure ratio"]
    assert more["warnings"] == []
    assert "try a tenure ratio" in context
    assert pointed["warnings"] == [
        f"The agent cannot read {rates.resolve()}: it reads only files in its "
        "session folder. To use it, a session takes lookup tables only when it "
        "starts: start a new session with it as a lookup table (`tables`: "
        f'{{"rates": "{rates.resolve()}"}}, CLI `--table rates={rates.resolve()}`), '
        "with the column it joins on in `table_keys` if it joins to the rows."
    ]
    assert pointed["text"].endswith(pointed["warnings"][0])
    # The saved steer reaches the agent with the next round: warned again.
    again = control.continue_fit(sid, 1, session_root=root)
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    assert again["warnings"] == pointed["warnings"]


def test__path_warnings__home_relative_quoted_paths_and_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "project"))
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "train.csv").write_text("a\n1\n")
    (tmp_path / "project" / "data").mkdir(parents=True)
    (tmp_path / "project" / "data" / "list.csv").write_text("a\n1\n")
    session = tmp_path / "sessions" / "abc123"
    (session / "work").mkdir(parents=True)
    (session / "host.log").write_text("")

    warnings = control._path_warnings(
        [
            "rows in ~/refs/train.csv.",
            "all of '~/refs' and (~/refs/train.csv)",
            f"{session / 'work'} and/or km/h",
            "more in ./data/list.csv and `data/list.csv`",
            f"see {session / 'host.log'}",
        ],
        session,
        given=[],
        phase="later",
    )

    folder, table = (tmp_path / "refs").resolve(), (tmp_path / "refs" / "train.csv")
    listed = (tmp_path / "project" / "data" / "list.csv").resolve()
    log = (session / "host.log").resolve()
    assert len(warnings) == 4
    assert f"cannot read {table.resolve()}:" in warnings[0]
    # Names a start accepts: not the main table's, nor a builtin's.
    assert '"train_table":' in warnings[0]
    assert f"cannot read {listed}:" in warnings[2] and '"list_table":' in warnings[2]
    assert f"cannot read {log}:" in warnings[3]  # the agent reads only work/
    assert warnings[1] == (
        f"The agent cannot read {folder}: it reads only files in its session "
        "folder. To use it, a session takes lookup tables only when it starts: "
        "start a new session with the CSVs in it the agent needs as lookup tables "
        "(`tables`, CLI `--table NAME=PATH`)."
    )


def test__path_warnings__bare_names_missing_paths_and_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "project"))
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "notes.md").write_text("what the columns mean")
    (tmp_path / "project" / "train.py").write_text("")
    session = tmp_path / "sessions" / "abc123"
    (session / "work").mkdir(parents=True)
    (session / "work" / "train.py").write_text("")  # the agent's own
    missing = tmp_path / "gone" / "orig.csv"
    (tmp_path / "John's data").mkdir()
    (tmp_path / "John's data" / "ref.md").write_text("")
    quoted = (tmp_path / "John's data" / "ref.md").resolve()

    warnings = control._path_warnings(
        [
            "see notes.md, `notes.md` and train.py; e.g. sklearn.base or 3.5",
            f"the original is {missing}, not /gone, /af or https://example.com/x.csv",
            "-" * 100_000,  # no match starts inside a run of dashes
            f'and "{tmp_path}/John\'s data/ref.md", and no {tmp_path}/gone/.env',
        ],
        session,
        given=[],
        phase="later",
    )

    notes = (tmp_path / "project" / "notes.md").resolve()
    assert warnings == [
        f"The agent cannot read {notes}: it reads only files in its session folder. "
        "To use it, put what the agent needs from it in a steer.",
        f"{missing.resolve()} does not exist, and the agent reads only files in its "
        "session folder: check the path.",
        f"The agent cannot read {quoted}: it reads only files in its session folder. "
        "To use it, put what the agent needs from it in a steer.",
        f"{(tmp_path / 'gone' / '.env').resolve()} does not exist, and the agent "
        "reads only files in its session folder: check the path.",
    ]


def test__session_path_warnings__files_the_session_copied__not_warned(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from autofit.session import sessions

    metric = tmp_path / "metric.py"
    metric.write_text("")
    other = tmp_path / "other.py"
    other.write_text("")
    session = tmp_path / "sessions" / "abc123"
    (session / "work").mkdir(parents=True)
    sessions.write_meta(session, {"data": {"copied": [str(metric)]}})
    info = SimpleNamespace(session_id="abc123", session_dir=str(session))

    warnings = control._session_path_warnings([f"see {metric} and {other}"], info)

    assert len(warnings) == 1 and f"cannot read {other.resolve()}:" in warnings[0]


def test__decide__edit_naming_a_file_the_agent_cannot_read__warned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from autofit.session import sessions

    notes = tmp_path / "notes.md"
    notes.write_text("")
    session = tmp_path / "sessions" / "abc123"
    (session / "work").mkdir(parents=True)
    info = SimpleNamespace(session_id="abc123", session_dir=str(session))
    monkeypatch.setattr(sessions, "find_target", lambda ref, root: info)
    monkeypatch.setattr(control, "_command", lambda *a, **kw: {"experiment": "002_x"})

    out = control.decide(None, "edit", f"use the bins in {notes}")

    assert len(out["warnings"]) == 1
    assert f"cannot read {notes.resolve()}:" in out["warnings"][0]
    assert out["text"] == (
        f"Sent 002_x back to the agent with your changes. {out['warnings'][0]}"
    )


def test__stop__session_not_fitting__error(tmp_path: Path, env: dict[str, str]) -> None:
    root = tmp_path / "sessions"
    started = _start(tmp_path, env)
    control.wait(
        started["session_id"], timeout_s=120, poll_s=0.2, every=0, session_root=root
    )

    with pytest.raises(control.ControlError, match="not fitting"):
        control.stop(started["session_id"], session_root=root)


def test__check_setup__fake_claude_with_and_without_a_token__ready_or_the_fix(
    tmp_path: Path, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    ready = control.check_setup(tmp_path / "sessions")
    monkeypatch.setenv("FAKE_CLAUDE_VERSION", "2.0.9 (Claude Code)")
    old = control.check_setup(tmp_path / "sessions")
    monkeypatch.delenv("FAKE_CLAUDE_VERSION")
    monkeypatch.delenv("TABPFN_TOKEN")
    missing = control.check_setup(tmp_path / "sessions")

    assert ready["ok"] and ready["text"] == "Autofit is ready."
    assert [c["name"] for c in ready["checks"]] == [
        "tabpfn_token",
        "claude",
        "claude_version",
        "claude_login",
        # Codex and Antigravity are there, not signed in: shown, and optional.
        "codex",
        "codex_login",
        "antigravity",
        "antigravity_version",
        "antigravity_login",
        "uv",
        "session_root",
    ]
    codex_login = next(c for c in ready["checks"] if c["name"] == "codex_login")
    assert codex_login["optional"] and not codex_login["ok"]
    assert "`codex login`" in codex_login["fix"]
    assert ready["agents"]["codex"]["ready"] is False
    assert ready["agents"]["claude"]["ready"] is True
    version = next(c for c in ready["checks"] if c["name"] == "claude_version")
    assert version["detail"] == "Claude Code 2.1.354"
    assert not old["ok"]
    outdated = next(c for c in old["checks"] if c["name"] == "claude_version")
    assert outdated["detail"] == "Claude Code 2.0.9"
    assert "`claude update`" in outdated["fix"] and "default model" in outdated["fix"]
    assert not missing["ok"]
    token = next(c for c in missing["checks"] if c["name"] == "tabpfn_token")
    assert "platform.priorlabs.ai/account/api-keys" in token["fix"]


@pytest.fixture
def tabpfn_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict]:
    """A local TabPFN API: `/protected/` answers `status`; `headers` lists requests.

    `tokens` answers some tokens otherwise, by token. A 3xx points to
    `/elsewhere`, which answers 200.
    """
    api: dict = {"status": 200, "headers": [], "tokens": {}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers["Authorization"]
            api["headers"].append((self.path, auth))
            token = auth.removeprefix("Bearer ")
            status = (
                api["tokens"].get(token, api["status"])
                if self.path == "/protected/"
                else 200
            )
            self.send_response(status)
            if 300 <= status < 400:
                self.send_header("Location", "/elsewhere")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(
        "TABPFN_CLIENT_API_URL", f"http://127.0.0.1:{server.server_port}"
    )
    yield api
    server.shutdown()
    server.server_close()


NOT_CHECKED = "TabPFN API token set, not checked: the TabPFN API could not tell"


@pytest.mark.parametrize(
    ("token", "status", "ok", "detail"),
    [
        ("tok-good", 200, True, "TabPFN API token valid (TABPFN_TOKEN)"),
        ("tok-revoked", 401, False, "TABPFN_TOKEN refused"),
        ("tok-unverified", 403, True, NOT_CHECKED),
        ("tok-any", 503, True, NOT_CHECKED),
        ("tok-redirected", 302, True, NOT_CHECKED),
        ("Here is my token, I think", 200, False, "TABPFN_TOKEN refused"),
    ],
)
def test__check_setup__token_checked_against_the_api__never_shown(
    tabpfn_api: dict,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    token: str,
    status: int,
    ok: bool,
    detail: str,
) -> None:
    tabpfn_api["status"] = status
    monkeypatch.setenv("TABPFN_TOKEN", token)
    monkeypatch.setenv("AUTOFIT_VIA_PLUGIN", "1")

    out = control.check_setup(tmp_path / "sessions")

    check = next(c for c in out["checks"] if c["name"] == "tabpfn_token")
    assert (check["ok"], check["detail"]) == (ok, detail)
    assert check["fix"] is None if ok else "restart Claude Code" in check["fix"]
    assert token not in json.dumps(out)
    if " " in token:
        assert tabpfn_api["headers"] == []
    else:
        assert tabpfn_api["headers"] == [("/protected/", f"Bearer {token}")]


@pytest.mark.parametrize("plugin", [True, False])
@pytest.mark.parametrize(
    ("where", "status"), [(None, 200), ("variable", 401), ("login", 401)]
)
def test__check_setup__token_fix__the_route_for_where_it_runs(
    tabpfn_api: dict,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plugin: bool,
    where: str | None,
    status: int,
) -> None:
    # In Claude Code /af login (Claude can start it too); in a shell `autofit
    # login`. A sign-in takes the place of a refused TABPFN_TOKEN.
    tabpfn_api["status"] = status
    if plugin:
        monkeypatch.setenv("AUTOFIT_VIA_PLUGIN", "1")
    if where == "variable":
        monkeypatch.setenv("TABPFN_TOKEN", "tok-revoked")
    elif where == "login":
        (tmp_path / "login").write_text("tok-expired\n")
        monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login"))

    out = control.check_setup(tmp_path / "sessions")

    check = next(c for c in out["checks"] if c["name"] == "tabpfn_token")
    assert not check["ok"]
    fix = check["fix"]
    assert "Configure options" not in fix and "in a terminal" not in fix
    assert ("/af login" in fix) is plugin
    assert ("autofit login" in fix) is not plugin
    assert ("ask Claude" in fix) is plugin
    # Only TABPFN_TOKEN is read at start: a sign-in reaches running processes.
    assert ("restart Claude Code" in fix) is (plugin and where == "variable")
    assert ("expired" in fix) is (where == "login")
    assert (
        check["detail"]
        == {
            None: "no TabPFN API token",
            "variable": "TABPFN_TOKEN refused",
            "login": "TabPFN sign-in expired",
        }[where]
    )
    # An API key is the other route, except to renew a sign-in in Claude Code.
    has_key_route = not (plugin and where == "login")
    assert ("platform.priorlabs.ai/account/api-keys" in fix) is has_key_route


@pytest.mark.parametrize("plugin", [True, False])
@pytest.mark.parametrize(
    ("variable", "saved", "ok", "detail", "mark"),
    [
        # TABPFN_TOKEN refused, a valid sign-in: Autofit uses the sign-in.
        (401, 200, True, "TABPFN_TOKEN refused: Autofit uses your sign-in", "tip"),
        # The API could not tell about the sign-in: used, and not said valid.
        (
            401,
            503,
            True,
            "TABPFN_TOKEN refused: Autofit uses your sign-in, not checked: the "
            "TabPFN API could not tell",
            "tip",
        ),
        # TABPFN_TOKEN refused, the sign-in expired or none: a sign-in fixes it.
        (401, 401, False, "TABPFN_TOKEN refused", "fix"),
        (401, None, False, "TABPFN_TOKEN refused", "fix"),
        # TABPFN_TOKEN valid: it comes first, whatever the sign-in.
        (200, 200, True, "TabPFN API token valid (TABPFN_TOKEN)", None),
        (200, None, True, "TabPFN API token valid (TABPFN_TOKEN)", None),
        # No TABPFN_TOKEN, a valid sign-in.
        (None, 200, True, "TabPFN API token valid (signed in)", None),
    ],
)
def test__check_setup__tabpfn_token_next_to_a_sign_in(
    tabpfn_api: dict,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plugin: bool,
    variable: int | None,
    saved: int | None,
    ok: bool,
    detail: str,
    mark: str | None,
) -> None:
    if plugin:
        monkeypatch.setenv("AUTOFIT_VIA_PLUGIN", "1")
    if variable is not None:
        monkeypatch.setenv("TABPFN_TOKEN", "tok-variable")
        tabpfn_api["tokens"]["tok-variable"] = variable
    if saved is not None:
        (tmp_path / "login").write_text("tok-saved\n")
        monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login"))
        tabpfn_api["tokens"]["tok-saved"] = saved

    out = control.check_setup(tmp_path / "sessions")

    check = next(c for c in out["checks"] if c["name"] == "tabpfn_token")
    assert (check["ok"], check["detail"]) == (ok, detail)
    said = check["fix"] if mark == "fix" else check.get("tip")
    assert (said is not None) is (mark is not None)
    if mark is None:
        return
    # The same words as `autofit login`'s answer (`variable_refused_text`).
    verdict = {200: "valid", 401: "refused", 503: "unknown", None: "none"}[saved]
    assert said == variable_refused_text(plugin, verdict)
    assert ("which is valid" in said) is (saved == 200)
    # A sign-in fixes the failed check: the mod reads why it failed.
    assert check.get("cause") == (None if ok else "variable_refused")
    # The variable is read at start: removing it takes a new terminal.
    assert "remove TABPFN_TOKEN where it is set" in said
    assert ("restart Claude Code from a new terminal" in said) is plugin
    assert ("unset TABPFN_TOKEN" in said) is not plugin
    # A sign-in fixes it at once; once there, signing in again changes nothing.
    assert ("/af login" in said) is (plugin and not ok)
    assert ("autofit login" in said) is (not plugin and not ok)
    assert ("expired" in said) is (saved == 401)


def test__check_setup__malformed_tabpfn_token__the_sign_in_used_without_asking(
    tabpfn_api: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A pasted sentence cannot be a key: never sent, and the sign-in is used.
    monkeypatch.setenv("TABPFN_TOKEN", "my token is\nsk 123")
    (tmp_path / "login").write_text("tok-saved\n")
    monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login"))

    out = control.check_setup(tmp_path / "sessions")

    check = next(c for c in out["checks"] if c["name"] == "tabpfn_token")
    assert check["ok"]
    assert check["detail"] == "TABPFN_TOKEN refused: Autofit uses your sign-in"
    assert tabpfn_api["headers"] == [("/protected/", "Bearer tok-saved")]


@pytest.mark.parametrize(
    ("version", "ok", "detail"),
    [
        ("0.10.12", False, "uv 0.10.12"),
        ("0.11.0", True, "uv 0.11.0"),
        ("1.0.0", True, "uv 1.0.0"),
        ("", True, "uv version unknown"),
        (None, True, "uv not found (only installs need it)"),
    ],
)
def test__check_setup__uv_version__older_than_the_minimum_fails_with_the_fix(
    tmp_path: Path,
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    version: str | None,
    ok: bool,
    detail: str,
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    if version is not None:
        uv = fake_uv(tmp_path / "uvbin", tmp_path / "uv.log", version=version)
        monkeypatch.setenv("PATH", f"{uv}:{os.environ['PATH']}")
    else:
        which = shutil.which
        monkeypatch.setattr(
            shutil, "which", lambda name: None if name == "uv" else which(name)
        )

    out = control.check_setup(tmp_path / "sessions")

    uv_check = next(c for c in out["checks"] if c["name"] == "uv")
    assert (uv_check["ok"], uv_check["detail"], out["ok"]) == (ok, detail, ok)
    if not ok:
        assert "0.11 or newer" in uv_check["fix"]
        assert "`uv self update`" in uv_check["fix"]


@pytest.mark.parametrize(
    ("auth", "account"),
    [
        (
            {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"},
            "plan",
        ),
        (
            {"loggedIn": True, "authMethod": "api_key", "apiProvider": "firstParty"},
            "api_key",
        ),
        (
            {"loggedIn": True, "authMethod": "third_party", "apiProvider": "bedrock"},
            "cloud",
        ),
        # A plan's token or a gateway's: it cannot tell who pays.
        (
            {
                "loggedIn": True,
                "authMethod": "oauth_token",
                "apiProvider": "firstParty",
            },
            None,
        ),
        ({"loggedIn": False, "authMethod": "none"}, None),
    ],
)
def test__check_setup__claude_login__who_pays_for_the_agent(
    tmp_path: Path,
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    auth: dict,
    account: str | None,
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", json.dumps(auth))

    out = control.check_setup(tmp_path / "sessions")

    assert out["agents"]["claude"]["account"] == account
    # No dollars to quote on a plan: they would be the use at API prices.
    usd = out["agents"]["claude"].get("usd_range")
    assert usd is None if account == "plan" else usd["claude-opus-5-6"] == [0.03, 0.10]
    assert "tabpfn_tokens_left" not in out  # asked only for the budget question


@pytest.mark.parametrize(
    ("left", "expected"),
    [
        (
            TokensLeft(2_400_000, "daily", "2026-11-28 00:00:00 UTC", 5_000_000),
            {
                "left": 2_400_000,
                "period": "daily",
                "resets": "2026-11-28 00:00:00 UTC",
                "after_reset": 5_000_000,
            },
        ),
        (
            TokensLeft(None, None, None),
            {"left": None, "period": None, "resets": None, "after_reset": None},
        ),
        (None, None),  # the API could not tell
    ],
)
def test__check_setup__tabpfn_tokens__what_the_account_has_left(
    tmp_path: Path,
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    left: TokensLeft | None,
    expected: dict | None,
) -> None:
    monkeypatch.setattr(usage, "tokens_left", lambda: left)

    out = control.check_setup(tmp_path / "sessions", tabpfn_tokens=True)

    assert out["tabpfn_tokens_left"] == expected


@pytest.mark.parametrize(
    ("token", "message"),
    [(None, "no TabPFN API token"), ("my token is\nsk 123", "token is not valid")],
)
def test__start__no_or_malformed_tabpfn_token__refused_with_where_to_get_one(
    tmp_path: Path,
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    token: str | None,
    message: str,
) -> None:
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    env = {k: v for k, v in env.items() if k != "TABPFN_TOKEN"}
    if token is not None:
        env["TABPFN_TOKEN"] = token

    with pytest.raises(control.ControlError, match=message) as refused:
        _start(tmp_path, env)
    assert "platform.priorlabs.ai/account/api-keys" in str(refused.value)
    assert "sk 123" not in str(refused.value)
    assert not list((tmp_path / "sessions").glob("*/session.json"))


def test__start__missing_csv__error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no such file"):
        control.start(
            tmp_path / "nope.csv", target="y", session_root=tmp_path / "sessions"
        )


def test__start__lookup_tables__named_with_their_rows_bad_ones_leave_no_session(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    csv = churn_csv(tmp_path / "churn.csv", ids=True)
    orders = orders_csv(tmp_path / "orders.csv")
    original = churn_csv(tmp_path / "original.csv", n=300)

    def start(tables: dict, keys: dict | None = None) -> dict:
        with mock.patch.dict(os.environ, env):
            return control.start(
                csv,
                target="churn",
                config=CONFIG,
                tables=tables,
                table_keys=keys,
                session_root=root,
            )

    with pytest.raises(FileNotFoundError, match="no such file"):
        start({"orders": tmp_path / "nope.csv"})
    with pytest.raises(control.ControlError, match="table name 'train'"):
        start({"train": orders})
    with pytest.raises(control.ControlError, match="join key 'client'"):
        start({"orders": orders}, {"orders": "client"})
    with pytest.raises(control.ControlError, match="'shipments', which is not"):
        start({"orders": orders}, {"shipments": "customer_id"})
    assert list(root.iterdir()) == []
    started = start({"orders": orders, "original": original}, {"orders": "customer_id"})

    n = len(pd.read_csv(orders))
    assert started["tables"] == {"orders": n, "original": 300}
    assert started["table_keys"] == {"orders": "customer_id"}
    assert (
        f"4 features, with orders ({n} rows, joined on customer_id), original "
        "(300 rows, reference rows used whole: no join key);"
    ) in started["text"]
    setup = control.status(started["session_id"], session_root=root)["setup"]
    assert setup["tables"] == {
        "orders": {"file": "orders.csv", "rows": n, "key": "customer_id"},
        "original": {"file": "original.csv", "rows": 300, "key": None},
    }
    control.wait(
        started["session_id"], timeout_s=120, poll_s=0.2, every=0, session_root=root
    )
    train_py = (Path(started["session_dir"]) / "work" / "train.py").read_text()
    assert 'join_keys = {"orders": "customer_id"}' in train_py


def test__start__context_names_files_the_agent_cannot_read__warnings(
    tmp_path: Path, env: dict[str, str]
) -> None:
    csv = churn_csv(tmp_path / "churn.csv")
    (tmp_path / "data").mkdir()
    reference = churn_csv(tmp_path / "data" / "Original Rows.csv", n=50)
    (tmp_path / "data" / "notes.md").write_text("what the columns mean")
    context = (
        f"One row per customer, from {csv}. The original rows are in "
        f"`{tmp_path}/data/Original Rows.csv`, and/or {reference}; see "
        f"{tmp_path / 'data' / 'notes.md'}. Spend is in km/h, not in "
        f"{tmp_path / 'missing.csv'}."
    )

    with mock.patch.dict(os.environ, env):
        started = control.start(
            csv,
            target="churn",
            config=CONFIG,
            context=context,
            session_root=tmp_path / "sessions",
        )

    assert started["warnings"] == [
        f"The agent cannot read {reference.resolve()}: it reads only files in its "
        "session folder. To use it, stop this session and start one with it as a "
        f'lookup table (`tables`: {{"original_rows": "{reference.resolve()}"}}, '
        f"CLI `--table original_rows={reference.resolve()}`), with the column it "
        "joins on in `table_keys` if it joins to the rows.",
        f"The agent cannot read {(tmp_path / 'data' / 'notes.md').resolve()}: it "
        "reads only files in its session folder. To use it, put what the agent "
        "needs from it in the context or a steer.",
        f"{(tmp_path / 'missing.csv').resolve()} does not exist, and the agent "
        "reads only files in its session folder: check the path.",
    ]
    assert started["live"] in started["text"].splitlines()
    assert started["text"].endswith(" ".join(started["warnings"]))


def test__list_sessions__two_sessions__newest_first_as_json(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    ids = []
    for _ in range(2):
        sid = _start(tmp_path, env)["session_id"]
        control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
        ids.append(sid)

    listed = control.list_sessions(root)

    assert [s["session_id"] for s in listed] == ids[::-1]
    assert json.loads(json.dumps(listed)) == listed


def test__list_sessions__data_of_a_fold_copy__the_sessions_on_that_table(
    tmp_path: Path, env: dict[str, str]
) -> None:
    import pandas as pd

    root = tmp_path / "sessions"
    first = _start(tmp_path, env)["session_id"]
    other = _start(tmp_path, env, metric="log_loss")["session_id"]
    for sid in (first, other):
        control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    df = pd.read_csv(tmp_path / "churn.csv")
    copy = tmp_path / "elsewhere" / "churn_folds.csv"
    copy.parent.mkdir()
    df.assign(fold=range(len(df))).to_csv(copy, index=False)
    changed = tmp_path / "changed.csv"
    df.assign(tenure=df["tenure"] + 1).to_csv(changed, index=False)

    on_copy = control.list_sessions(root, data=copy)
    on_changed = control.list_sessions(root, data=changed)
    siblings = control.status(first, session_root=root)["siblings"]

    # The two hosts run at once, so either can write last: no order to check.
    listed = {s["session_id"]: s for s in on_copy}
    assert listed.keys() == {first, other}
    assert listed[other]["dataset_name"] == "churn"
    assert listed[other]["created"] <= listed[other]["updated"]
    assert control.status(first, session_root=root)["created"] > 0
    assert listed[other]["setup"].startswith("log_loss · 4 folds")
    assert on_changed == []
    assert [(s["session_id"], s["compares"]) for s in siblings] == [(other, False)]


def test__archive__finished_or_running_session__hidden_named_or_refused_level_kept(
    tmp_path: Path,
) -> None:
    from autofit.session import sessions

    root = tmp_path / "sessions"
    running = _live_session(tmp_path, audience="beginner")
    done = root / "ef34gh"
    done.mkdir()
    sessions.write_meta(done, {"session_id": "ef34gh", "state": "fitted"})
    (done / "events.jsonl").touch()

    control.set_name("ef34gh", "  first   try ", session_root=root)
    control.archive("ef34gh", session_root=root)
    shown = control.list_sessions(root)
    every = control.list_sessions(root, archived=True)
    with pytest.raises(control.ControlError, match="running"):
        control.archive(running.name, session_root=root)

    assert [s["session_id"] for s in shown] == ["ab12cd"]
    assert shown[0]["audience"] == "beginner"
    archived = next(s for s in every if s["session_id"] == "ef34gh")
    assert archived["archived"] is True and archived["name"] == "first try"


def test__wait__experiment_waits_for_a_decision__returns_at_once(
    tmp_path: Path,
) -> None:
    import os

    from autofit import steering
    from autofit.session import sessions

    d = tmp_path / "sessions" / "ab12cd"
    socket_file = d / "host.sock"
    socket_file.parent.mkdir(parents=True)
    socket_file.touch()
    hold_host_lock(d)
    sessions.write_meta(
        d,
        {
            "session_id": "ab12cd",
            "state": "fitting",
            "pid": os.getpid(),
            "socket": str(socket_file),
        },
    )
    (d / "events.jsonl").touch()
    pending = d / "work" / steering.PENDING_DIR
    pending.mkdir(parents=True)
    (pending / "006_idea.json").write_text(
        json.dumps(
            {
                "experiment": "006_idea",
                "description": "an idea",
                "ts": 1,
                "pid": os.getpid(),
            }
        )
    )
    steering.write_control(d / "work", approval=True)

    started = time.monotonic()
    out = control.wait("ab12cd", timeout_s=30, session_root=tmp_path / "sessions")

    assert time.monotonic() - started < 5
    assert not out["finished"] and out["pending"][0]["experiment"] == "006_idea"
    assert out["next"].startswith("An experiment waits for your decision")


def _live_session(tmp_path: Path, **meta: object) -> Path:
    """A session whose host looks alive (this process, a socket file, its lock)."""
    from autofit.session import sessions

    d = tmp_path / "sessions" / "ab12cd"
    socket_file = d / "host.sock"
    socket_file.parent.mkdir(parents=True)
    socket_file.touch()
    hold_host_lock(d)
    sessions.write_meta(
        d,
        {
            "session_id": "ab12cd",
            "state": "fitting",
            "phase": "agent",
            "pid": os.getpid(),
            "socket": str(socket_file),
            "data": {"csv": "x.csv", "target": "y"},
            **meta,
        },
    )
    (d / "events.jsonl").touch()
    (d / "work").mkdir()
    return d


def _mark(folder: Path, name: str, **entry: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {"experiment": name, "ts": time.time(), "pid": os.getpid(), **entry}
    (folder / f"{name}.json").write_text(json.dumps(record))


def test__status__experiment_running__listed_with_its_time(tmp_path: Path) -> None:
    d = _live_session(tmp_path)
    _mark(
        d / "work" / "_running", "009_idea", description="an idea", ts=time.time() - 5
    )

    status = control.status("ab12cd", session_root=tmp_path / "sessions")

    (running,) = status["running_experiments"]
    assert running["experiment"] == "009_idea" and running["running_s"] >= 5


def test__status__host_gone__nothing_waits_or_runs_and_next_says_so(
    tmp_path: Path,
) -> None:
    d = _live_session(tmp_path)
    _mark(d / "work" / "_running", "009_idea")
    _mark(d / "work" / "_pending", "010_other")
    (d / "host.sock").unlink()  # the host died: its socket is gone
    (d / "train.pkl").touch()
    (d / "work" / "experiments_x").mkdir()
    (d / "work" / "experiments_x" / "experiments.jsonl").write_text("{}\n")

    status = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert status["state"] == "interrupted" and not status["running"]
    assert status["pending"] == [] and status["running_experiments"] == []
    assert status["phase"] == "idle" and status["stop_reason"] == "error"
    assert status["last_error"] and status["next"].startswith("Interrupted")


def test__status__all_experiments__every_one_listed_by_its_dir(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    started = _start(tmp_path, env)
    sid = started["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)

    brief = control.status(sid, session_root=root)
    full = control.status(sid, all_experiments=True, session_root=root)

    assert "experiments" not in brief
    assert len(full["experiments"]) == full["experiments_done"] > 0
    assert all(
        e["experiment"].startswith(f"{e['number']:03d}_") for e in full["experiments"]
    )


def test__trim_status__status_rows__defaults_recent_and_fixed_fields_left_out() -> None:
    row = {
        "number": 2,
        "name": "ratios",
        "experiment": "002_ratios",
        "status": "success",
        "score": 0.8518479604449938,
        "new_best": False,
        "beats_baseline": True,
        "setup": False,
        "requested_by_user": False,
        "description": "ratios idea",
        "error": None,
        "runtime_s": 5.8,
        "ensemble_weight": None,
    }
    baseline = {**row, "number": 1, "setup": True, "ensemble_weight": 0.4}
    status = {
        "session_id": "abc123",
        "session_dir": "/s/abc123",
        "data": "/d.csv",
        "dataset": {"columns": ["a"]},
        "setup": {"context": "..."},
        "created": 1.0,
        "report": None,
        "best": baseline,
        "recent": [baseline, row],
        "experiments": [baseline, row],
    }

    view = control.trim_status(status)
    running = {k: v for k, v in status.items() if k != "experiments"}
    waited = control.trim_status(running, fixed=False)

    assert "recent" not in view
    assert view["experiments"][1] == {
        "number": 2,
        "name": "ratios",
        "experiment": "002_ratios",
        "status": "success",
        "score": 0.8518479604449938,
        "beats_baseline": True,
        "description": "ratios idea",
        "runtime_s": 5.8,
    }
    assert view["best"]["setup"] is True and view["best"]["ensemble_weight"] == 0.4
    assert view["setup"] == status["setup"] and view["report"] is None
    assert len(waited["recent"]) == 2
    assert not {"session_dir", "data", "dataset", "setup", "created"} & waited.keys()
    assert status["recent"][1]["error"] is None  # the full status is untouched


def _script(steps: str, name: str, based_on: str | None = None) -> str:
    return (
        "from sklearn.pipeline import Pipeline\n\n"
        f"pipeline = Pipeline([\n{steps}])\n\n"
        "evaluate(\n"
        "    pipeline,\n"
        f'    experiment_name="{name}",\n'
        f'    description="{name} idea",\n'
        + (f'    based_on="{based_on}",\n' if based_on else "")
        + '    experiment_dir="/somewhere",\n'
        ")\n"
    )


def _ran(exps: Path, *names: str) -> None:
    """Records for these experiments: they ran."""
    exps.mkdir(parents=True, exist_ok=True)
    with (exps / "experiments.jsonl").open("a") as f:
        for name in names:
            record = {"name": name[4:], "status": "success", "dir": str(exps / name)}
            f.write(json.dumps(record) + "\n")


def test__changes__earlier_experiments__diff_against_the_closest(
    tmp_path: Path,
) -> None:
    model = '    ("model", get_model("tabpfn")),\n'
    ratio = '    ("ratio", Ratio()),\n'
    (tmp_path / "train.py").write_text(_script(model, "baseline"))
    exps = tmp_path / "experiments_x"
    for name, steps in [
        ("002_ratio", ratio + model),
        ("003_other", '    ("drop", Drop()),\n    ("scale", Scale()),\n' + model),
        ("004_charges", ratio + '    ("charges", Charges()),\n' + model),
    ]:
        (exps / name).mkdir(parents=True)
        (exps / name / "train.py").write_text(_script(steps, name))
    _ran(exps, "002_ratio", "003_other")

    out = control.changes(exps / "004_charges" / "train.py")

    assert out["against"] == "002_ratio" and not out["more"]
    assert '+    ("charges", Charges()),' in out["diff"].splitlines()
    assert "experiment_name" not in out["diff"]
    assert "description" not in out["diff"]


def test__changes__names_its_base__diff_against_it_not_the_closest(
    tmp_path: Path,
) -> None:
    model = '    ("model", get_model("tabpfn")),\n'
    ratio = '    ("ratio", Ratio()),\n'
    charges = '    ("charges", Charges()),\n'
    (tmp_path / "train.py").write_text(_script(model, "baseline"))
    exps = tmp_path / "experiments_x"
    for name, steps, base in [
        ("002_ratio", ratio + model, "baseline"),
        ("003_ratio_charges", ratio + charges + model, "002_ratio"),
        (
            "004_charges",
            ratio + charges + '    ("bins", Bins()),\n' + model,
            "baseline",
        ),
    ]:
        (exps / name).mkdir(parents=True)
        (exps / name / "train.py").write_text(_script(steps, name, base))
    _ran(exps, "002_ratio", "003_ratio_charges")

    out = control.changes(exps / "004_charges" / "train.py")

    assert out["against"] == "baseline"
    assert '+    ("ratio", Ratio()),' in out["diff"].splitlines()
    assert "based_on" not in out["diff"]


def test__changes__named_base_unreadable__diff_against_the_closest(
    tmp_path: Path,
) -> None:
    model = '    ("model", get_model("tabpfn")),\n'
    ratio = '    ("ratio", Ratio()),\n'
    (tmp_path / "train.py").write_text(_script(model, "baseline"))
    exps = tmp_path / "experiments_x"
    for name in ("002_ratio", "003_gone"):
        (exps / name).mkdir(parents=True)
    (exps / "002_ratio" / "train.py").write_text(_script(ratio + model, "002_ratio"))
    (exps / "004_bins").mkdir()
    (exps / "004_bins" / "train.py").write_text(
        _script(ratio + '    ("bins", Bins()),\n' + model, "004_bins", "003_gone")
    )
    _ran(exps, "002_ratio", "003_gone")

    out = control.changes(exps / "004_bins" / "train.py")

    assert out["against"] == "002_ratio"
    assert '+    ("bins", Bins()),' in out["diff"].splitlines()


def test__changes__no_base_named__a_tie_goes_to_the_oldest(tmp_path: Path) -> None:
    # Two experiments that each change one line of 002 differ from 002 by as much
    # as from each other: the later one is compared with 002, its common start.
    (tmp_path / "train.py").write_text(_script("", "baseline"))
    exps = tmp_path / "experiments_x"
    for name, model in [
        ("002_best", 'get_model("tabpfn")'),
        ("003_temp", 'get_model("tabpfn", softmax_temperature=0.9)'),
        ("004_poly", 'get_model("tabpfn", polynomial_features=30)'),
    ]:
        steps = '    ("ratio", Ratio()),\n    ("bins", Bins()),\n'
        (exps / name).mkdir(parents=True)
        (exps / name / "train.py").write_text(
            _script(f'{steps}    ("model", {model}),\n', name)
        )
    _ran(exps, "002_best", "003_temp")

    out = control.changes(exps / "004_poly" / "train.py")

    assert out["against"] == "002_best"
    assert '-    ("model", get_model("tabpfn")),' in out["diff"].splitlines()


def test__changes__first_experiment__diff_against_the_template(
    tmp_path: Path,
) -> None:
    model = '    ("model", get_model("tabpfn")),\n'
    (tmp_path / "train.py").write_text(_script(model, "baseline"))
    train_py = tmp_path / "experiments_x" / "002_same" / "train.py"
    train_py.parent.mkdir(parents=True)
    train_py.write_text(_script(model, "same"))

    out = control.changes(train_py)

    assert out == {"against": "baseline", "diff": "", "more": False}


def test__changes__symlinks_or_paths_outside_the_work_dir__never_read(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    secret = tmp_path / "secret.txt"
    secret.write_text("TOKEN=abc\n")
    model = '    ("model", get_model("tabpfn")),\n'
    (work / "experiments_x" / "002_ok").mkdir(parents=True)
    (work / "train.py").write_text(_script(model, "baseline"))
    linked = work / "experiments_x" / "003_link" / "train.py"
    linked.parent.mkdir()
    linked.symlink_to(secret)
    (work / "experiments_x" / "004_dir").symlink_to(tmp_path, target_is_directory=True)

    assert control.changes(linked, root=work) is None
    assert control.changes(secret, root=work) is None
    assert control.changes(work / "experiments_x" / "004_dir" / "train.py") is None


def test__diff__number_or_name__that_experiment_or_an_error(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    sid = _start(tmp_path, env)["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    last = control.status(sid, all_experiments=True, session_root=root)["experiments"][
        -1
    ]

    work = Path(control.status(sid, session_root=root)["session_dir"]) / "work"
    script = next(work.glob(f"experiments*/{last['experiment']}")) / "train.py"
    script.write_text(_script('    ("model", get_model("tabpfn")),\n', "x"))
    secret = tmp_path / "secret.txt"
    secret.write_text("TOKEN=abc\n")
    linked = script.parent.with_name("099_link") / "train.py"
    linked.parent.mkdir()
    linked.symlink_to(secret)

    by_number = control.diff(sid, last["number"], session_root=root)
    by_name = control.diff(sid, last["experiment"], session_root=root)

    assert by_number["experiment"] == by_name["experiment"] == last["experiment"]
    assert by_number["train_py"] == str(script.resolve())
    assert control.diff(sid, 1, session_root=root)["train_py"] is None
    assert control.diff(sid, "099_link", session_root=root)["train_py"] is None
    with pytest.raises(control.ControlError, match="no experiment 'nope'"):
        control.diff(sid, "nope", session_root=root)


def test__start__earlier_scripts__copied_into_the_session_and_named_to_the_agent(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    script = tmp_path / "old" / "010_flags" / "train.py"
    script.parent.mkdir(parents=True)
    script.write_text("pipeline = 'from the earlier session'\n")

    sid = control.start(
        churn_csv(tmp_path / "churn.csv"),
        target="churn",
        config={**CONFIG, "max_iterations": 2},
        scripts=[str(script)],
        session_root=root,
    )["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)

    copied = root / sid / "work" / "earlier" / "010_flags.py"
    assert copied.read_text() == script.read_text()
    prompts = (tmp_path / "claude_commands.jsonl").read_text()
    assert "`earlier/010_flags.py`" in prompts


@pytest.mark.parametrize("name", ["notes.py", "missing/train.py"])
def test__start__a_script_not_an_experiments_train_py__refused_and_no_session(
    tmp_path: Path, env: dict[str, str], name: str
) -> None:
    root = tmp_path / "sessions"
    (tmp_path / "notes.py").write_text("x = 1\n")

    with pytest.raises(control.ControlError, match="not an experiment's train.py"):
        control.start(
            churn_csv(tmp_path / "churn.csv"),
            target="churn",
            config=CONFIG,
            scripts=[str(tmp_path / name)],
            session_root=root,
        )
    assert not root.exists() or not any(root.iterdir())


def test__steer__many_clients_on_a_finished_session__every_one_reaches_a_host(
    tmp_path: Path, env: dict[str, str]
) -> None:
    import threading

    root = tmp_path / "sessions"
    sid = _start(tmp_path, env)["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)
    errors: list[Exception] = []

    def steer(i: int) -> None:
        try:
            control.steer(sid, f"idea {i}", session_root=root)
        except Exception as e:  # noqa: BLE001 - collected for the assert
            errors.append(e)

    # Each command restores the finished session in a host that exits once the
    # command is done: the next command meets a host that is exiting.
    threads = [threading.Thread(target=steer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    for t in threads:
        t.join()

    assert errors == []
    notes = control.status(sid, session_root=root)["notes_for_next_round"]
    assert sorted(notes) == [f"idea {i}" for i in range(8)]


def test__start__settings_the_host_refuses__error_and_no_session_left(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"

    with pytest.raises(control.ControlError, match="unknown metric 'auc'"):
        _start(tmp_path, env, metric="auc")
    with pytest.raises(control.ControlError, match="max_iterations must be at least 1"):
        _start(tmp_path, env, max_iterations=0)

    assert list(root.iterdir()) == []


def test__wait__session_paused__returns_at_once(tmp_path: Path) -> None:
    from autofit import steering

    d = _live_session(tmp_path)
    steering.write_control(d / "work", paused=True)

    started = time.monotonic()
    out = control.wait("ab12cd", timeout_s=30, session_root=tmp_path / "sessions")

    assert time.monotonic() - started < 5 and not out["finished"]
    assert out["next"].startswith("Paused")


def test__status__retrain_phase__next_says_steering_becomes_notes(
    tmp_path: Path,
) -> None:
    _live_session(tmp_path, phase="retrain", stopping=False)

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert out["phase"] == "retrain"
    assert out["next"].startswith("Building the final model")


def test__status__contract__every_key_and_row_key_present(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    sid = _start(tmp_path, env)["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)

    out = control.status(sid, all_experiments=True, session_root=root)

    assert {
        "phase",
        "stopping",
        "stop_reason",
        "last_error",
        "pending",
        "decisions",
        "control_changes",
        "approval_rule",
        "notes_for_next_round",
        "messages",
        "last_said",
        "budget",
    } <= set(out)
    assert out["phase"] == "done" and out["stop_reason"] == "budget"
    assert set(out["budget"]) == {
        "max_iterations",
        "done",
        "left",
        "skipped_by_user",
        "skipped_by_budget",
        "skipped_by_stop",
    }
    assert out["resumable"] is False
    assert out["budget"]["left"] == 0
    for row in out["experiments"]:
        assert set(row) == {
            "number",
            "name",
            "experiment",
            "status",
            "score",
            "score_raw",
            "new_best",
            "beats_baseline",
            "setup",
            "requested_by_user",
            "description",
            "error",
            "runtime_s",
            "ensemble_weight",
        }


def test__continue_fit__no_experiments__error_before_the_host(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="iterations must be at least 1"):
        control.continue_fit("x", 0, session_root=tmp_path)


def test__changes__only_scripts_that_ran__never_against_a_skipped_one(
    tmp_path: Path,
) -> None:
    model = '    ("model", get_model("tabpfn")),\n'
    ratio = '    ("ratio", Ratio()),\n'
    (tmp_path / "train.py").write_text(_script(model, "baseline"))
    exps = tmp_path / "experiments_x"
    for name, steps in [("002_skipped", ratio + model), ("003_again", ratio + model)]:
        (exps / name).mkdir(parents=True)
        (exps / name / "train.py").write_text(_script(steps, name))

    out = control.changes(exps / "003_again" / "train.py")

    assert out["against"] == "baseline"
    assert '+    ("ratio", Ratio()),' in out["diff"].splitlines()


def test__changes__hunk_longer_than_shown__cut_with_a_valid_header(
    tmp_path: Path,
) -> None:
    model = '    ("model", get_model("tabpfn")),\n'
    steps = "".join(f'    ("step{i}", Step{i}()),\n' for i in range(200))
    (tmp_path / "train.py").write_text(_script(model, "baseline"))
    train_py = tmp_path / "experiments_x" / "002_many" / "train.py"
    train_py.parent.mkdir(parents=True)
    train_py.write_text(_script(steps + model, "many"))
    cache = tmp_path / "cache"

    out = control.changes(train_py, cache_dir=cache)
    again = control.changes(train_py, cache_dir=cache)

    lines = out["diff"].splitlines()
    assert out["more"] and len(lines) <= control._CHANGE_LINES
    header = next(line for line in lines if line.startswith("@@"))
    body = lines[lines.index(header) + 1 :]
    old = sum(1 for line in body if not line.startswith("+"))
    new = sum(1 for line in body if not line.startswith("-"))
    assert header.endswith(f",{old} +{header.split('+')[1].split(',')[0]},{new} @@")
    assert '+    ("step0", Step0()),' in lines
    assert again == out and (cache / "002_many.json").exists()


def test__recap__what_the_user_said_and_decided__in_brief(tmp_path: Path) -> None:
    from autofit.session import sessions

    d = _live_session(
        tmp_path,
        context="Telco churn",
        messages=[
            {"kind": "steer", "text": "tenure is in months", "state": "answered"},
            {"kind": "steer", "text": "tenure buckets", "state": "note"},
        ],
        decisions=[
            {"experiment": "004_x", "action": "skip", "text": "", "via": "card"}
        ],
        approval_rule="add only",
    )
    sessions.write_meta(d, {**sessions.read_meta(d), "state": "fitted"})

    out = control.recap("ab12cd", session_root=tmp_path / "sessions")

    assert out["context"] == "Telco churn"
    assert out["steers"] == ["tenure is in months", "tenure buckets"]
    assert out["notes_for_next_round"] == ["tenure buckets"]
    assert out["decisions"] == [
        {"experiment": "004_x", "action": "skip", "text": "", "via": "card"}
    ]
    assert out["approval_rule"] == "add only" and out["phase"] == "done"


def test__status__controls__every_key_and_no_pause_once_the_fit_ended(
    tmp_path: Path,
) -> None:
    from autofit import steering
    from autofit.session import sessions

    d = _live_session(tmp_path)
    steering.write_control(d / "work", paused=True, approval=True, owner=1)
    root = tmp_path / "sessions"
    paused = control.status("ab12cd", session_root=root)
    during = paused["control"]
    sessions.write_meta(d, {**sessions.read_meta(d), "state": "fitted"})

    ended = control.status("ab12cd", session_root=root)
    after = ended["control"]

    # Said at the top too: the session is still fitting and its host runs.
    assert paused["paused"] is True and paused["state"] == "fitting"
    assert ended["paused"] is False
    assert during == {
        "paused": True,
        "approval": True,
        "ensemble": {"pin": [], "exclude": [], "single": False},
        "data_issue": None,
        "question": None,
        "question_paused": False,
        "limit": None,
    }
    assert after["paused"] is False and after["approval"] is True


@pytest.mark.parametrize(
    ("phase", "stopping", "start"),
    [
        ("retrain", True, "Building the final model"),
        ("agent", True, "Stopping: the fit builds"),
        ("setup", True, "Stopping once the baseline is scored"),
    ],
)
def test__status__stopping__next_true_to_the_phase(
    tmp_path: Path, phase: str, stopping: bool, start: str
) -> None:
    _live_session(tmp_path, phase=phase, stopping=stopping, dropped=["004_lags"])

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert out["next"].startswith(start)
    assert out["dropped"] == ["004_lags"]


def test__status__failed_baseline__says_what_failed_not_continue(
    tmp_path: Path,
) -> None:
    from autofit.session import sessions

    d = _live_session(tmp_path, last_error="the baseline failed: the API is down.")
    (d / "host.sock").unlink()
    sessions.write_meta(d, {**sessions.read_meta(d), "state": "failed"})

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert out["state"] == "failed"
    assert out["next"].startswith("Failed: the baseline failed: the API is down. ")
    assert ".." not in out["next"] and "`continue`" not in out["next"]


@pytest.mark.parametrize(
    ("config", "kwargs", "message"),
    [
        ({"metric": "rmse"}, {}, "metric 'rmse' scores regression"),
        ({"task": "ranking"}, {}, "unknown task 'ranking'"),
        ({}, {"max_cost_usd": 0}, "max_cost_usd must be above 0"),
    ],
)
def test__start__metric_task_or_cost_it_cannot_use__error_and_no_session(
    tmp_path: Path, env: dict[str, str], config: dict, kwargs: dict, message: str
) -> None:
    root = tmp_path / "sessions"

    with pytest.raises((control.ControlError, ValueError), match=message):
        control.start(
            churn_csv(tmp_path / "churn.csv"),
            target="churn",
            config={**CONFIG, **config},
            session_root=root,
            **kwargs,
        )

    assert not root.exists() or list(root.iterdir()) == []


def _budget_of(d: Path, max_iterations: int, records: int) -> None:
    exps = d / "work" / "experiments_x"
    exps.mkdir(parents=True, exist_ok=True)
    (exps / "_budget.json").write_text(
        json.dumps({"max_iterations": max_iterations, "metric": "roc_auc"})
    )
    with (exps / "experiments.jsonl").open("w") as f:
        for i in range(1, records + 1):
            record = {
                "name": "baseline" if i == 1 else f"idea_{i}",
                "status": "success",
                "metrics": {"score": 0.8},
                "dir": str(exps / f"{i:03d}_x"),
            }
            f.write(json.dumps(record) + "\n")


def test__status__held_this_round__split_by_who_skipped(tmp_path: Path) -> None:
    d = _live_session(tmp_path, round_started=100.0)
    lines = [
        {"experiment": "002_a", "ts": 50.0},  # an earlier round
        {"experiment": "003_b", "ts": 150.0},
        {"experiment": "004_c", "ts": 160.0, "by": "budget"},
        {"experiment": "005_d", "ts": 170.0, "by": "stop"},
    ]
    (d / "work" / "_held.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in lines)
    )

    budget = control.status("ab12cd", session_root=tmp_path / "sessions")["budget"]

    assert (
        budget["skipped_by_user"],
        budget["skipped_by_budget"],
        budget["skipped_by_stop"],
    ) == (
        1,
        1,
        1,
    )


def test__status__round_ended_on_an_error_with_budget_left__resumable(
    tmp_path: Path,
) -> None:
    from autofit.session import sessions

    d = _live_session(tmp_path, stop_reason="error", last_error="Claude Code exited.")
    sessions.write_meta(d, {**sessions.read_meta(d), "state": "fitted"})
    (d / "model.pkl").touch()
    _budget_of(d, 8, 5)

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert out["resumable"] and out["budget"]["left"] == 3
    assert out["next"].startswith("Ended on an error: Claude Code exited. ")
    assert "resumes the 3 experiments left" in out["next"]


@pytest.mark.parametrize(
    ("stop_reason", "mode"), [("error", "rebuild"), ("agent_limit", "more")]
)
def test__status__ended_early_after_the_whole_budget__continue_rebuilds_after_an_error(
    tmp_path: Path, stop_reason: str, mode: str
) -> None:
    from autofit.session import sessions

    d = _live_session(tmp_path, stop_reason=stop_reason, last_error="it broke off")
    sessions.write_meta(d, {**sessions.read_meta(d), "state": "fitted"})
    _budget_of(d, 8, 8)

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert out["continue"]["mode"] == mode and not out["resumable"]
    if mode == "rebuild":
        assert out["continue"]["iterations"] == 0
        assert "builds it again from the experiments already scored" in out["next"]


def test__status__agent_at_the_end_of_its_budget__next_says_the_model_comes(
    tmp_path: Path,
) -> None:
    from autofit import steering

    d = _live_session(tmp_path)
    steering.write_control(d / "work", approval=True)
    _budget_of(d, 3, 3)

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert not out["resumable"]
    assert out["next"].startswith("The budget is used up")


def test__status__setup__task_metric_cv_and_data(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    sid = _start(tmp_path, env)["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)

    setup = control.status(sid, session_root=root)["setup"]

    assert (setup["target"], setup["task"], setup["metric"]) == (
        "churn",
        "classification",
        "roc_auc",
    )
    assert setup["cv"]["kind"] == "stratified k-fold" and setup["cv"]["n_splits"] >= 2
    assert setup["rows"] > 0 and setup["features"] == 3
    assert setup["classes"] == 2 and 0 < setup["smallest_class_share"] <= 0.5


def test__status__setup_with_a_metric_file__custom_direction_and_description(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    metric = tmp_path / "churn_metric.py"
    metric.write_text(CALL_COST)
    with mock.patch.dict(os.environ, env):
        sid = control.start(
            yes_no(churn_csv(tmp_path / "churn.csv")),
            target="churn",
            config={**CONFIG, "metric": None, "metric_file": str(metric)},
            session_root=root,
        )["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)

    setup = control.status(sid, session_root=root)["setup"]

    assert (setup["metric"], setup["greater_is_better"]) == ("call_cost", False)
    assert setup["metric_description"].startswith("A missed churner costs 5")


def test__status__metric_file_before_the_budget_file__its_direction(
    tmp_path: Path,
) -> None:
    custom = {"greater_is_better": False, "description": "Cost per call."}
    _live_session(tmp_path, metric="call_cost", custom_metric=custom)

    out = control.status("ab12cd", session_root=tmp_path / "sessions")

    assert out["greater_is_better"] is False
    assert out["setup"]["metric_description"] == "Cost per call."


def test__status__setup_with_auto_repeats__their_count_for_the_rows(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    sid = _start(tmp_path, env, n_repeats="auto")["session_id"]
    control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)

    cv = control.status(sid, session_root=root)["setup"]["cv"]

    assert cv["repeats_auto"] is True and cv["n_repeats"] == 5  # under 2,500 rows
    assert cv["single_fold"] is False


def test__pending__rationale__the_agents_last_reason_before_it(tmp_path: Path) -> None:
    write = "write: /w/experiments_1/004_drop_id/train.py"
    said = [
        {"text": "Try ratios.", "ts": 10.0, "tool": write},
        {"text": "Drop the id.", "ts": 20.0, "tool": write},
        # Text before a call on something else is not the experiment's reason.
        {"text": "I'll look at the leaderboard.", "ts": 25.0, "tool": "read: /w/lb"},
        {"text": "Later idea.", "ts": 40.0, "tool": write},
    ]
    entry = {"experiment": "004_drop_id", "ts": 30.0}

    out = control._pending(entry, tmp_path, [], said, 0.0, [])
    first = control._pending(
        {"experiment": "002_x", "ts": 5.0}, tmp_path, [], said, 0.0, []
    )

    assert out["rationale"] == "Drop the id."
    assert first["rationale"] is None


@pytest.mark.parametrize(
    ("round_started", "logged"),
    [(25.0, []), (0.0, [22.0])],  # a new round; an experiment logged since
)
def test__pending__rationale__text_from_before_the_last_experiment__not_its_reason(
    tmp_path: Path, round_started: float, logged: list[float]
) -> None:
    said = [
        {"text": "Summary of the last round.", "ts": 20.0, "tool": "bash: 007_next"}
    ]
    entry = {"experiment": "007_next", "ts": 30.0}

    out = control._pending(entry, tmp_path, [], said, round_started, logged)

    assert out["rationale"] is None


@pytest.mark.parametrize("action", ["skip", "edit"])
def test__pending__rationale__text_from_before_a_decided_one__not_its_reason(
    tmp_path: Path, action: str
) -> None:
    # A skipped or edited experiment is never logged: the decision ends its step.
    said = [
        {
            "text": "The cd carried over; I'll use absolute paths.",
            "ts": 20.0,
            "tool": "bash: python 004_next/train.py",
        }
    ]
    decisions = [{"experiment": "003_x", "action": action, "ts": 25.0}]
    entry = {"experiment": "004_next", "ts": 30.0}

    out = control._pending(entry, tmp_path, decisions, said, 0.0, [])

    assert out["rationale"] is None


def test__connect__host_of_another_version__refused_with_what_to_do(
    tmp_path: Path,
) -> None:
    import socket
    import threading

    from autofit.session import sessions
    from autofit.session.host import socket_path

    path = socket_path(tmp_path)
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    server.listen()

    def old_host() -> None:
        conn, _ = server.accept()
        conn.sendall(b'{"type": "hello", "protocol_version": 1}\n')
        conn.recv(1)  # until the client hangs up
        conn.close()

    threading.Thread(target=old_host, daemon=True).start()
    info = sessions.SessionInfo(
        session_id="abc123",
        session_dir=str(tmp_path),
        data=None,
        target=None,
        state="fitting",
        running=True,
        socket=str(path),
        metric=None,
        best_name=None,
        best_score=None,
        n_experiments=0,
        round=1,
        updated=0.0,
    )

    with pytest.raises(control.ControlError, match="another version of Autofit"):
        control._connect(info)
    server.close()
    path.unlink()


@pytest.mark.parametrize(
    ("paused", "said"), [(False, "it runs now."), (True, "it runs once you resume.")]
)
def test__decide__approve_while_paused__says_it_waits_for_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paused: bool, said: str
) -> None:
    from types import SimpleNamespace

    from autofit import steering
    from autofit.session import sessions

    session = tmp_path / "abc123"
    steering.write_control(session / "work", paused=paused)
    info = SimpleNamespace(session_id="abc123", session_dir=str(session))
    monkeypatch.setattr(sessions, "find_target", lambda ref, root: info)
    monkeypatch.setattr(control, "_command", lambda *a, **kw: {"experiment": "002_x"})

    out = control.decide(None, "approve")

    assert out["text"] == f"Approved 002_x: {said}"


def test__status__agent_asks__question_shown_and_next_step_says_so(
    tmp_path: Path,
) -> None:
    from autofit import steering

    d = _live_session(tmp_path)
    question = "Question for the user: the metric scores the wrong class."
    root = tmp_path / "sessions"
    steering.write_control(
        d / "work", paused=True, question=question, question_paused=True, owner=1
    )
    by_question = control.status("ab12cd", session_root=root)
    steering.write_control(d / "work", question_paused=None)
    held_before = control.status("ab12cd", session_root=root)

    assert by_question["control"]["question"] == question
    assert "the agent asks you something" in by_question["next"]
    assert "resumes the session" in by_question["next"]
    # Paused before it asked (a data issue, the user): an answer does not resume.
    assert "stays paused until it is resumed" in held_before["next"]


def test__status__messages_and_log__states_replies_and_order(tmp_path: Path) -> None:
    from autofit.session.host import AGENT_LOG

    d = _live_session(
        tmp_path,
        messages=[
            {"id": 1, "text": "enrich my data", "state": "answered", "reply": "No."},
            {"id": 2, "text": "monthly is dollars", "state": "sent", "prompt": "p"},
        ],
        said=[{"text": "Ratios may help.", "ts": 20.0}],
    )
    log = [
        {"ts": 10.0, "who": "user", "id": 1, "text": "enrich my data"},
        {"ts": 20.0, "who": "agent", "text": "Ratios may help."},
        {"ts": 30.0, "who": "user", "id": 2, "text": "monthly is dollars"},
    ]
    (d / AGENT_LOG).write_text("".join(json.dumps(e) + "\n" for e in log))
    root = tmp_path / "sessions"

    out = control.status("ab12cd", session_root=root)
    logged = control.log("ab12cd", session_root=root)["log"]

    first, second = out["messages"]
    assert (first["state"], first["reply"]) == ("answered", "No.")
    assert second["state"] == "sent" and "prompt" not in second
    assert out["last_said"]["text"] == "Ratios may help."
    assert [(e["who"], e.get("state")) for e in logged] == [
        ("user", "answered"),
        ("agent", None),
        ("user", "sent"),
    ]


def test__wait__agent_answers_a_message__returns_it_once(tmp_path: Path) -> None:
    import threading

    from autofit.session import sessions

    old = {"id": 1, "text": "old", "state": "answered", "reply": "Done."}
    asked = {"id": 2, "text": "kaggle?", "state": "read"}
    d = _live_session(tmp_path, messages=[old, asked])
    root = tmp_path / "sessions"
    # A wait before this one returned the old answer.
    (d / "work" / control.REPORTED).write_text(json.dumps({"answers": [1], "runs": 0}))

    def answer() -> None:  # as the host does once the agent speaks after reading
        meta = sessions.read_meta(d)
        meta["messages"][1] |= {"state": "answered", "reply": "Not from here."}
        sessions.write_meta(d, meta)

    threading.Timer(0.5, answer).start()
    started = time.monotonic()
    out = control.wait("ab12cd", timeout_s=30, poll_s=0.1, session_root=root)
    again = control.wait("ab12cd", timeout_s=0.3, poll_s=0.1, session_root=root)

    assert time.monotonic() - started < 5
    assert out["answers"] == [{"text": "kaggle?", "reply": "Not from here."}]
    assert again["answers"] == []


def test__wait__answer_came_before_the_wait__returned_at_once(tmp_path: Path) -> None:
    # The agent answered between two waits: the next one returns it right away.
    message = {"id": 1, "text": "kaggle?", "state": "answered", "reply": "No."}
    _live_session(tmp_path, messages=[message])

    started = time.monotonic()
    out = control.wait("ab12cd", timeout_s=30, session_root=tmp_path / "sessions")

    assert time.monotonic() - started < 5
    assert out["answers"] == [{"text": "kaggle?", "reply": "No."}]


def test__wait__first_wait_of_a_session__answers_from_before_its_round_not_news(
    tmp_path: Path,
) -> None:
    old = {"id": 1, "text": "a", "state": "answered", "reply": "Old.", "read_ts": 10.0}
    new = {"id": 2, "text": "b", "state": "answered", "reply": "New.", "read_ts": 90.0}
    _live_session(tmp_path, messages=[old, new], round_started=50.0)

    out = control.wait("ab12cd", timeout_s=0.3, session_root=tmp_path / "sessions")

    assert out["answers"] == [{"text": "b", "reply": "New."}]


def test__wait__answered_with_its_question__not_an_answer(tmp_path: Path) -> None:
    question = "Question for the user: which way?"
    message = {"id": 1, "text": "kaggle?", "state": "asked", "reply": question}
    _live_session(tmp_path, messages=[message])

    out = control.wait("ab12cd", timeout_s=0.3, session_root=tmp_path / "sessions")

    assert out["answers"] == []


def test__wait__experiment_the_user_asked_for_runs__returns_with_it(
    tmp_path: Path,
) -> None:
    import threading

    d = _live_session(tmp_path)
    log = d / "work" / "experiments_abc" / "experiments.jsonl"
    log.parent.mkdir(parents=True)
    row = {"name": "ratio", "status": "success", "metrics": {"score": 0.91}, "dir": "x"}
    log.write_text(json.dumps(row) + "\n")

    def logged() -> None:  # the agent ran what the user asked for
        asked = {
            "name": "user_drop_v27",
            "status": "success",
            "metrics": {"score": 0.9159},
            "description": "User request: drop V27",
            "dir": "y",
        }
        with log.open("a") as f:
            f.write(json.dumps(asked) + "\n")

    threading.Timer(0.5, logged).start()
    started = time.monotonic()
    out = control.wait(
        "ab12cd", timeout_s=30, poll_s=0.1, session_root=tmp_path / "sessions"
    )

    assert time.monotonic() - started < 5
    assert out["user_experiments"] == [
        {
            "name": "user_drop_v27",
            "status": "success",
            "score": 0.9159,
            "description": "User request: drop V27",
        }
    ]
    assert out["answers"] == []


def _log(session: Path, name: str, score: float | None) -> None:
    d = session / name
    d.mkdir(parents=True, exist_ok=True)
    record = (
        {"name": name, "status": "success", "metrics": {"score": score}}
        if score is not None
        else {"name": name, "status": "error", "metrics": {"error": "boom"}}
    )
    with (session / "experiments.jsonl").open("a") as f:
        f.write(json.dumps({**record, "description": f"did {name}", "dir": str(d)}))
        f.write("\n")


def _wait_session(tmp_path: Path) -> Path:
    d = _live_session(tmp_path)
    session = d / "work" / "experiments_x"
    session.mkdir()
    (session / "_budget.json").write_text(
        json.dumps(
            {"metric": "roc_auc", "greater_is_better": True, "max_iterations": 9}
        )
    )
    _log(session, "001_baseline", 0.80)
    _log(session, "002_best", 0.82)
    return session


def test__status_results_recap__the_best_change_as_the_report_writes_it(
    tmp_path: Path,
) -> None:
    _wait_session(tmp_path)
    root = tmp_path / "sessions"

    status = control.status("ab12cd", session_root=root)
    results = control.results("ab12cd", session_root=root)
    recap = control.recap("ab12cd", session_root=root)

    for out in (status, results, recap):
        assert out["best"]["change"] == "+0.0200 (2.5% better)"
        assert "ensemble_change" in out


def test__wait__three_more_experiments__returns_with_what_finished(
    tmp_path: Path,
) -> None:
    import threading

    session = _wait_session(tmp_path)

    def later() -> None:
        time.sleep(0.3)
        _log(session, "003_a", 0.81)
        _log(session, "004_b", None)
        _log(session, "005_c", 0.79)

    threading.Thread(target=later).start()
    out = control.wait(
        "ab12cd", timeout_s=20, poll_s=0.1, session_root=tmp_path / "sessions"
    )

    assert out["woke"] == "progress" and not out["finished"]
    assert [r["name"] for r in out["since"]] == ["a", "b", "c"]
    assert [r["change"] for r in out["since"]] == [
        "+0.0100 (1.3% better)",
        None,
        "-0.0100 (1.3% worse)",
    ]


def test__wait__a_new_best__returns_at_once(tmp_path: Path) -> None:
    import threading

    session = _wait_session(tmp_path)
    threading.Timer(0.3, _log, (session, "003_better", 0.85)).start()

    out = control.wait(
        "ab12cd", timeout_s=20, poll_s=0.1, session_root=tmp_path / "sessions"
    )

    assert out["woke"] == "new_best"
    assert out["since"][0]["name"] == "better" and out["since"][0]["new_best"]


def test__wait__every_0__a_new_best_does_not_end_it(tmp_path: Path) -> None:
    import threading

    session = _wait_session(tmp_path)
    threading.Timer(0.2, _log, (session, "003_better", 0.90)).start()

    out = control.wait(
        "ab12cd", timeout_s=1, poll_s=0.1, every=0, session_root=tmp_path / "sessions"
    )

    assert out["woke"] == "timeout" and out["since"][0]["new_best"]


def test__wait__started_before_the_baseline__a_new_best_still_ends_it(
    tmp_path: Path,
) -> None:
    import threading

    d = _live_session(tmp_path)
    session = d / "work" / "experiments_x"
    session.mkdir()

    def later() -> None:
        time.sleep(0.2)
        _log(session, "001_baseline", 0.80)
        time.sleep(0.2)
        _log(session, "002_better", 0.82)

    threading.Thread(target=later).start()
    out = control.wait(
        "ab12cd", timeout_s=20, poll_s=0.05, session_root=tmp_path / "sessions"
    )

    assert out["woke"] == "new_best" and [r["name"] for r in out["since"]] == [
        "baseline",
        "better",
    ]


def test__wait__lower_is_better_metric_during_setup__a_worse_score_is_no_new_best(
    tmp_path: Path,
) -> None:
    import threading

    # Setup: no `_budget.json` yet, so only the session's metric gives the direction.
    d = _live_session(tmp_path, metric="mae")
    session = d / "work" / "experiments_x"
    session.mkdir()
    _log(session, "001_baseline", 1103.5)

    def later() -> None:
        time.sleep(0.2)
        _log(session, "002_portfolio_preprocess", 1103.7)

    threading.Thread(target=later).start()
    out = control.wait(
        "ab12cd", timeout_s=1, poll_s=0.05, session_root=tmp_path / "sessions"
    )

    worse = out["since"][-1]
    assert worse["name"] == "portfolio_preprocess"
    assert not worse.get("new_best") and not worse.get("beats_baseline")
    assert out["woke"] != "new_best"


def test__wait__negative_every__treated_as_0(tmp_path: Path) -> None:
    _wait_session(tmp_path)

    out = control.wait(
        "ab12cd",
        timeout_s=0.3,
        poll_s=0.1,
        every=-1,
        session_root=tmp_path / "sessions",
    )

    assert out["woke"] == "timeout"


def test__status__setup__the_context_whole(tmp_path: Path) -> None:
    context = "Each row is one passenger. " * 40
    _live_session(tmp_path, context=context)

    setup = control.status("ab12cd", session_root=tmp_path / "sessions")["setup"]

    assert setup["context"] == context


def _wait(sid: str, root: Path) -> dict:
    return control.wait(sid, timeout_s=120, poll_s=0.2, every=0, session_root=root)


def _fitted(sid: str, root: Path) -> dict:
    """The status once the fit has ended: a wait returns at once while paused."""
    _until(lambda: control.status(sid, session_root=root)["state"] == "fitted")
    return control.status(sid, session_root=root)


def test__claude_usage_limit__pauses__resume_goes_on_in_the_same_conversation(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    started = _start(tmp_path, {**env, "FAKE_CLAUDE_LIMIT": "1"})
    sid = started["session_id"]
    paused = _wait(sid, root)
    held = control.status(sid, session_root=root)
    control.resume(sid, session_root=root)  # the limit has reset
    finished = _wait(sid, root)
    after = control.status(sid, session_root=root)
    lines = (tmp_path / "claude_commands.jsonl").read_text().splitlines()
    log = [json.loads(line) for line in lines]

    assert paused["woke"] == "paused" and held["state"] == "fitting"
    assert held["control"]["limit"] == {
        "kind": "agent",
        "reason": "Claude's usage limit is reached: You've hit your limit · resets "
        "3pm (UTC)",
    }
    assert held["next"] == (
        "Paused at a limit: Claude's usage limit is reached: You've hit your limit · "
        "resets 3pm (UTC). Nothing runs or is spent while paused. Resume "
        "once the limit has reset, or stop to finish with the best model so far."
    )
    assert finished["finished"] and after["stop_reason"] == "budget"
    assert after["control"]["limit"] is None
    # One Claude Code all along, told why it stopped.
    assert sum(e["type"] == "started" for e in log) == 1
    assert any(
        "usage limit cut your last turn short" in json.dumps(e)
        for e in log
        if e["type"] == "user"
    )


def test__claude_code_quits_at_the_limit__model_from_the_best_so_far__resumable(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    started = _start(
        tmp_path, {**env, "FAKE_CLAUDE_LIMIT": "1", "FAKE_CLAUDE_LIMIT_EXIT": "1"}
    )
    ended = _fitted(started["session_id"], root)

    assert ended["stop_reason"] == "agent_limit"
    assert ended["model_path"] and Path(ended["model_path"]).is_file()
    assert ended["resumable"] and ended["budget"]["left"] == 1
    assert ended["next"] == (
        "Ended early: Claude's usage limit is reached: You've hit your limit · "
        "resets 3pm (UTC). The final model is built from the best so far. "
        "Once the limit resets, `continue` runs the 1 experiment left of the budget."
    )


def test__tabpfn_tokens_run_short__said_at_the_start__pauses__stop_keeps_a_model(
    tmp_path: Path, env: dict[str, str]
) -> None:
    # An experiment takes 100 tokens and 250 are left: two fit.
    root = tmp_path / "sessions"
    started = _start(
        tmp_path, {**env, "FAKE_TABPFN_TOKENS": "100,250"}, max_iterations=20
    )
    sid = started["session_id"]
    paused = _wait(sid, root)
    held = control.status(sid, session_root=root)
    control.stop(sid, session_root=root)
    ended = _fitted(sid, root)

    assert started["tabpfn"] == {
        "budget": 20,
        "tokens_per_experiment": 100,
        "tokens_for_budget": 2000,
        "tokens_left": 250,
        "after_reset": None,
        "period": "daily",
        "resets": "2026-11-28 00:00:00 UTC",
        "experiments_that_fit": 2,
    }
    assert (
        "TabPFN: an experiment takes about 100 tokens, the budget of 20 about "
        "2,000; the account has 250 left of its daily limit, resets 2026-11-28 "
        "00:00:00 UTC. Only about 2 experiments fit: a budget of 2 stays inside "
        "it; otherwise the run pauses once the tokens run out."
    ) in started["text"]
    assert "Claude use typically costs $0.03 to $0.10 an experiment" in started["text"]
    assert paused["woke"] == "paused" and held["state"] == "fitting"
    assert held["control"]["limit"] == {
        "kind": "tabpfn",
        "reason": "the TabPFN API has 50 tokens left of its daily limit and an "
        "experiment takes about 100; the limit resets at 2026-11-28 00:00:00 UTC",
    }
    # What the sidebar shows while it is held: the tokens left, and the time. An
    # experiment already running when the pause came still ends and asks again,
    # and the fake answers each question with an experiment's tokens fewer: 50
    # or 0, either too few for the next experiment.
    assert held["tabpfn_left"]["left"] < 100
    assert held["pace"]["seconds_left"] is not None and held["budget"]["left"] > 0
    assert ended["stop_reason"] == "stop" and Path(ended["model_path"]).is_file()


def test__claude_plan_with_tabpfn_tokens__no_dollars__status_has_what_is_left(
    tmp_path: Path, env: dict[str, str]
) -> None:
    root = tmp_path / "sessions"
    plan = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
    started = _start(
        tmp_path,
        {
            **env,
            "FAKE_CLAUDE_AUTH": json.dumps(plan),
            "FAKE_TABPFN_TOKENS": "100,100000",
        },
        max_iterations=4,
    )
    sid = started["session_id"]
    ended = _fitted(sid, root)
    agent = [e for e in ended["recent"] if not e["setup"]]

    assert (
        "The agent's Claude use counts toward your Claude plan's usage limits (or "
        "your organization's), like your own Claude Code work."
    ) in started["text"]
    assert "Claude use typically costs" not in started["text"]
    assert ended["agent_account"] == "plan"
    # Asked at the start and again after experiments: each answer is one
    # experiment's tokens fewer than the one before (`install_fake_usage`).
    left = ended["tabpfn_left"]
    assert left["left"] < 100000 and left["left"] % 100 == 0
    assert (left["period"], left["resets"]) == ("daily", "2026-11-28 00:00:00 UTC")
    pace = ended["pace"]
    assert pace["experiments"] == len(agent) == 3
    assert pace["seconds_left"] is None  # the round is over


@pytest.mark.parametrize(
    ("account", "line"),
    [
        ("api_key", "billed to your API key: typically $0.03 to $0.10 an experiment."),
        ("cloud", "by your cloud provider: typically $0.03 to $0.10 an experiment at "),
        (None, "typically costs $0.03 to $0.10 an experiment; on a Claude plan"),
    ],
)
def test__agent_line__who_pays__the_dollars_said_their_way(
    account: str | None, line: str
) -> None:
    text = control._agent_line(account, "claude-opus-5-6")

    assert line in text
    assert text.endswith("A limit reached pauses the run until you resume it.")


def test__tabpfn_tokens_short_after_the_baseline__pauses_in_the_setup(
    tmp_path: Path, env: dict[str, str]
) -> None:
    # One experiment fits: the check after the baseline pauses the fit before the
    # agent starts, though the setup has not written its budget yet.
    root = tmp_path / "sessions"
    started = _start(
        tmp_path,
        # Each setup run outlasts the host's look at the files several times.
        {**env, "FAKE_TABPFN_TOKENS": "100,150", "FAKE_TABPFN_DELAY": "2"},
        max_iterations=8,
        use_portfolio=True,
    )
    sid = started["session_id"]
    paused = _wait(sid, root)
    # The host writes the pause to the control file, which `wait` reads, before it
    # logs the `limit` event.
    _until(
        lambda: any(
            e["type"] == "limit" for e in read_events(Path(started["session_dir"]))
        )
    )
    events = [
        (e["type"], e.get("phase")) for e in read_events(Path(started["session_dir"]))
    ]
    # The setup ends while paused; the agent does not start, so nothing is spent.
    _until(lambda: control.status(sid, session_root=root)["phase"] == "agent")
    time.sleep(1.5)
    held = [e["type"] for e in read_events(Path(started["session_dir"]))]
    control.stop(sid, session_root=root)
    ended = _fitted(sid, root)

    assert paused["woke"] == "paused"
    assert ("limit", None) in events
    assert ("fit.phase", "agent") not in events[: events.index(("limit", None))]
    assert "agent.started" not in held
    assert ended["stop_reason"] == "stop" and Path(ended["model_path"]).is_file()


def test__tabpfn_refuses_an_experiment__pauses__a_later_round_runs_again(
    tmp_path: Path, env: dict[str, str]
) -> None:
    # The baseline's 4 folds are the last predictions the account allows: the
    # setup's next run is refused, the session pauses, and the setup's other run
    # (a code column gets one of its own) is skipped.
    root = tmp_path / "sessions"
    csv = churn_csv(tmp_path / "churn.csv")
    frame = pd.read_csv(csv)
    frame.insert(0, "region", [i % 5 + 1 for i in range(len(frame))])
    frame.to_csv(csv, index=False)
    refuse = f"4,{tmp_path / 'predictions'}"
    with mock.patch.dict(
        os.environ,
        {
            **env,
            "FAKE_TABPFN_REFUSE_AFTER": refuse,
            "FAKE_TABPFN_DELAY": "1",
            # Too many tokens for the host to pause before the API refuses.
            "FAKE_TABPFN_TOKENS": "1,1000",
        },
    ):
        started = control.start(
            csv,
            target="churn",
            config={**CONFIG, "max_iterations": 8, "use_portfolio": True},
            session_root=root,
        )
    sid = started["session_id"]
    _wait(sid, root)
    # The setup ends while paused, and the agent's first turn waits.
    _until(lambda: control.status(sid, session_root=root)["phase"] == "agent")
    held = control.status(sid, session_root=root, all_experiments=True)
    control.stop(sid, session_root=root)
    _fitted(sid, root)
    _until(lambda: read_meta(started["session_dir"])["pid"] is None)
    # A new host, once the limit has reset: the refusal of the last round is past.
    control.continue_fit(sid, 8, session_root=root)
    finished = _wait(sid, root)

    assert held["control"]["limit"] == {
        "kind": "tabpfn",
        "reason": "the TabPFN API's token limit is used up: Daily usage limit "
        "reached. Your daily limit is 5000000 tokens. Resets at 2026-11-28 00:00:00 "
        "UTC",
    }
    assert [e["name"] for e in held["experiments"]] == [
        "baseline",
        "portfolio_preprocess",
    ]
    # Asked at the start, after the baseline, and again at the refusal.
    assert held["tabpfn_left"]["left"] == 998
    assert finished["finished"] and finished["stop_reason"] == "budget"


@pytest.mark.parametrize(
    ("event", "said"),
    [
        ({"dropped": ["004_lags"]}, "Stopped: 004_lags is dropped, unscored"),
        ({"dropped": []}, "Stopped: no experiment was running"),
        ({"baseline": True}, "Stopping once the baseline is scored"),
        ({"already": True}, "Already stopping"),
        ({"finishing": True}, "The agent has finished"),
    ],
)
def test__stop__what_the_host_saw__said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: dict, said: str
) -> None:
    from types import SimpleNamespace

    from autofit.session import sessions

    info = SimpleNamespace(session_id="abc123", running=True, state="fitting")
    monkeypatch.setattr(sessions, "find_target", lambda ref, root: info)
    monkeypatch.setattr(control, "_command", lambda *a, **kw: event)

    out = control.stop(None)

    assert out["text"].startswith(said)


def test__continue_fit__host_rebuilds__says_no_new_experiment_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from autofit.session import sessions

    monkeypatch.setattr(
        sessions, "find_target", lambda ref, root: SimpleNamespace(session_id="ab12cd")
    )
    monkeypatch.setattr(
        control,
        "_command",
        lambda info, cmd: {"round": 2, "iterations": 0, "rebuild": True, "notes": []},
    )

    out = control.continue_fit("ab12cd")

    assert out["rebuild"] and out["iterations"] == 0
    assert "rebuilds the final model" in out["text"]
    assert "no new experiment" in out["text"]


def test__status__finished_then_single_on__continue_rebuilds_and_results_name_the_model(
    tmp_path: Path,
) -> None:
    from autofit import steering
    from autofit.session import sessions

    d = _live_session(tmp_path, stop_reason="budget")
    sessions.write_meta(d, {**sessions.read_meta(d), "state": "fitted"})
    _budget_of(d, 3, 3)
    built = {"best": "002_x", "weights": {"001_x": 1, "002_x": 2}, "score": 0.9}
    exps = d / "work" / "experiments_x"
    (exps / "final_model.json").write_text(
        json.dumps({**built, "controls": steering.model_controls(exps)})
    )
    root = tmp_path / "sessions"
    before = control.status("ab12cd", session_root=root)
    steering.write_control(d / "work", ensemble={"single": True})

    after = control.status("ab12cd", session_root=root)
    results = control.results("ab12cd", session_root=root)

    assert before["continue"]["mode"] == "more"
    assert after["continue"] == {"mode": "rebuild", "iterations": 0}
    assert "builds it again with them, with no new experiment" in after["next"]
    # What was built, not what the controls ask for now.
    assert results["final_model"]["kind"] == "ensemble"
    assert results["final_model"]["best"] == "002_x"


def test__ensemble__single_on_a_finished_session__says_continue_rebuilds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from autofit.session import sessions

    (tmp_path / "work" / "experiments_x").mkdir(parents=True)
    (tmp_path / "work" / "experiments_x" / "final_model.json").write_text(
        json.dumps({"best": "002_x", "weights": {"002_x": 1}})
    )
    (tmp_path / "work" / "_control.json").write_text(
        json.dumps({"ensemble": {"pin": ["001_x"], "exclude": [], "single": True}})
    )
    monkeypatch.setattr(
        sessions,
        "find_target",
        lambda ref, root: SimpleNamespace(
            session_id="ab12cd", session_dir=str(tmp_path)
        ),
    )
    sent: list[dict] = []

    def command(info: object, cmd: dict) -> dict:
        sent.append(cmd)
        return {
            "state": "fitted",
            "ensemble": {"pin": ["001_x"], "exclude": [], "single": True},
        }

    monkeypatch.setattr(control, "_command", command)

    out = control.ensemble("ab12cd", single=True)

    assert sent[0]["single"] is True
    assert out["text"].startswith("Final model: the best experiment alone")
    assert "pins count only in the ensemble" in out["text"]
    assert "`autofit continue` does that, with no new experiment" in out["text"]


# --- the user's own TabPFN endpoint ---------------------------------------------


def test__check_setup__on_an_endpoint__its_row_no_prediction_no_token_no_tokens_left(
    tmp_path: Path, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings
    from tests.fake_tabpfn_server import fake_tabpfn_server

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TABPFN_TOKEN")
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    from autofit.core import usage

    def asked() -> None:
        raise AssertionError("the TabPFN API was asked for tokens")

    monkeypatch.setattr(usage, "tokens_left", asked)
    with fake_tabpfn_server() as server:
        settings.save(settings.parse(server.url))
        out = control.check_setup(tmp_path / "sessions", tabpfn_tokens=True)

        assert server.requests == []  # the doctor runs no (billed) prediction
    names = [c["name"] for c in out["checks"]]
    assert "tabpfn_endpoint" in names and "tabpfn_token" not in names
    row = next(c for c in out["checks"] if c["name"] == "tabpfn_endpoint")
    assert row["ok"] and "serves TabPFN-4" in row["detail"]
    assert "tabpfn_tokens_left" not in out


def test__check_setup__a_settings_file_not_readable__fails_closed(
    tmp_path: Path, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config = tmp_path / "config.json"
    config.write_text("{broken")
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(config))

    out = control.check_setup(tmp_path / "sessions")

    row = next(c for c in out["checks"] if c["name"] == "tabpfn_endpoint")
    assert not out["ok"] and not row["ok"] and "cannot be read" in row["detail"]


def test__use__runs_on_the_sessions_endpoint_not_todays_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from autofit import settings

    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    session = tmp_path / "s1"
    session.mkdir()
    kept = settings.parse("sagemaker://us-east-1/tabpfn", aws_profile="prod")
    sessions.write_meta(session, {"session_id": "s1", "tabpfn": kept.to_dict()})
    settings.save(settings.parse("http://gpu:8080"))  # changed since
    info = types.SimpleNamespace(session_dir=str(session))

    out = control._use(
        info, "predict", "x.csv", lambda: {"on": settings.endpoint()}, keep=()
    )

    assert out["on"] == kept
    assert settings.endpoint() == settings.parse("http://gpu:8080")


def _fake_quote(
    monkeypatch: pytest.MonkeyPatch, per_row: int | None, left: TokensLeft | None
) -> list[tuple]:
    """The API faked: `per_row` tokens per predicted row, and what is left.

    Returns the folds quoted, as (rows, columns, held-out rows).
    """
    asked: list[tuple] = []

    def quote(rows: int, columns: int, held_out: int) -> int | None:
        asked.append((rows, columns, held_out))
        return None if per_row is None else per_row * held_out

    monkeypatch.setattr(usage, "_fold_quote", quote)
    monkeypatch.setattr(usage, "tokens_left", lambda: left)
    return asked


_LEFT = TokensLeft(100_000, "daily", "2026-11-28 00:00:00 UTC", 200_000)


def test__quote_tokens__rows_and_columns_as_the_session_counts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _fake_quote(monkeypatch, 10, _LEFT)
    csv = tmp_path / "churn.csv"
    pd.DataFrame(
        {"id": range(40), "a": 1.0, "note": "x\ny", "churn": [0, 1] * 20}
    ).to_csv(csv, index=False)

    out = control.quote_tokens(csv, target="churn", drop_columns=["id"], cv_folds=5)

    # The quoted line breaks are no rows; the target and `id` are no columns.
    assert (out["rows"], out["columns"], out["folds"], out["repeats"]) == (40, 2, 5, 1)
    assert asked == [(40, 2, 8)]  # five folds of 8 rows: one quote
    assert out["tabpfn"]["all_folds"]["tokens_per_experiment"] == 400
    assert out["tabpfn"]["one_fold"]["tokens_per_experiment"] == 80
    assert "A budget of 20 fits on all folds." in out["text"]


def test__quote_tokens__on_an_endpoint__no_tokens_and_the_api_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings

    asked = _fake_quote(monkeypatch, 10, _LEFT)
    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    settings.save(settings.parse("http://gpu:8080"))
    csv = tmp_path / "churn.csv"
    pd.DataFrame({"a": range(40), "churn": [0, 1] * 20}).to_csv(csv, index=False)

    out = control.quote_tokens(csv, target="churn")

    assert asked == [] and out["tabpfn"] is None
    assert "counts no TabPFN tokens" in out["text"]


def test__quote_tokens__a_fold_column__its_folds_by_their_own_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _fake_quote(monkeypatch, 10, _LEFT)
    csv = tmp_path / "churn_folds.csv"
    folds = [-1] * 10 + [2] * 5 + [0] * 20 + [1] * 15
    pd.DataFrame({"a": range(50), "Fold": folds, "churn": 0}).to_csv(csv, index=False)

    out = control.quote_tokens(csv, target="churn", cv_folds=8)

    assert (out["rows"], out["columns"], out["folds"]) == (50, 1, 3)
    assert out["fold_column"] == "Fold"
    assert sorted(asked) == [(50, 1, 5), (50, 1, 15), (50, 1, 20)]
    assert out["tabpfn"]["all_folds"]["tokens_per_experiment"] == 400
    # The one fold is fold 0, the lowest value, as a single fold runs it.
    assert out["tabpfn"]["one_fold"]["tokens_per_experiment"] == 200


def test__quote_tokens__repeats__the_folds_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_quote(monkeypatch, 10, _LEFT)
    csv = tmp_path / "t.csv"
    pd.DataFrame({"a": range(800), "y": 0}).to_csv(csv, index=False)

    twice = control.quote_tokens(csv, target="y", cv_repeats=2)
    auto = control.quote_tokens(csv, target="y", cv_repeats="auto")

    assert twice["tabpfn"]["all_folds"]["tokens_per_experiment"] == 16_000
    assert twice["tabpfn"]["one_fold"]["tokens_per_experiment"] == 1_000
    assert "on 8 folds, 2 times" in twice["text"]
    assert auto["repeats"] == 5  # under 2,500 rows


@pytest.mark.parametrize(
    ("folds", "left", "budget", "advised", "said"),
    [
        (  # 8,000 an experiment: 12 fit, 100 on one fold
            8,
            _LEFT,
            20,
            True,
            "One fold is recommended: a budget of 20 fits on it in what is left.",
        ),
        (  # 2,000 left: 2 fit on one fold, none on all
            8,
            TokensLeft(2_000, "daily", "2026-11-28 00:00:00 UTC", 2_000),
            20,
            True,
            "One fold is recommended: about 2 experiments fit on it in what is left.",
        ),
        (8, _LEFT, 10, False, "A budget of 10 fits on all folds."),
        (  # nothing left now, and after the reset the budget fits on one fold
            8,
            TokensLeft(500, "monthly", "2026-12-01 00:00:00 UTC", 100_000),
            20,
            True,
            "The next experiment can run once the limit resets. One fold is "
            "recommended: a budget of 20 fits on it once it resets.",
        ),
        (  # after the reset, 3 fit on one fold, none on all
            8,
            TokensLeft(500, "monthly", "2026-12-01 00:00:00 UTC", 3_000),
            20,
            True,
            "The next experiment can run once the limit resets. One fold is "
            "recommended: about 3 experiments fit on it once it resets.",
        ),
        (  # nothing left now, but the budget fits after the reset
            8,
            TokensLeft(500, "daily", "2026-11-28 00:00:00 UTC", 200_000),
            20,
            False,
            "The next experiment can run once the limit resets. A budget of 20 "
            "fits on all folds once it resets.",
        ),
        (  # not even one fold fits after the reset
            8,
            TokensLeft(500, "daily", "2026-11-28 00:00:00 UTC", 500),
            20,
            False,
            "One experiment takes more than the 500 tokens the account has once "
            "the limit resets.",
        ),
        (8, TokensLeft(None, None, None), 20, False, "the account has no token limit."),
        (  # a time holdout: one fold already, and the budget does not fit
            1,
            TokensLeft(3_000, "daily", "2026-11-28 00:00:00 UTC", 200_000),
            20,
            False,
            "About 3 of the 20 experiments fit in what is left.",
        ),
    ],
)
def test__quote_tokens__budget_against_the_tokens_left__advice_said(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    folds: int,
    left: TokensLeft,
    budget: int,
    advised: bool,
    said: str,
) -> None:
    _fake_quote(monkeypatch, 10, left)
    csv = tmp_path / "t.csv"
    if folds == 1:  # fold 0 the latest 100 rows, the 700 before it train
        frame = {"a": range(800), "fold": [-1] * 700 + [0] * 100, "y": 0}
    else:
        frame = {"a": range(800), "y": 0}
    pd.DataFrame(frame).to_csv(csv, index=False)

    out = control.quote_tokens(csv, target="y", budget=budget)

    assert out["tabpfn"]["one_fold_advised"] is advised
    assert said in out["text"]
    if advised:
        assert "fits on all folds" not in out["text"]


@pytest.mark.parametrize(("per_row", "left"), [(None, _LEFT), (10, None)])
def test__quote_tokens__the_api_cannot_tell__no_quote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    per_row: int | None,
    left: TokensLeft | None,
) -> None:
    _fake_quote(monkeypatch, per_row, left)
    csv = tmp_path / "t.csv"
    pd.DataFrame({"a": range(16), "y": 0}).to_csv(csv, index=False)

    out = control.quote_tokens(csv, target="y")

    assert out["tabpfn"] is None
    assert out["text"] == "The TabPFN API could not quote this table's tokens."


@pytest.mark.parametrize(
    ("frame", "kwargs", "message"),
    [
        ({"a": [1], "y": [0]}, {"target": "z"}, "no column 'z'"),
        ({"a": [1], "y": [0]}, {"target": "y", "drop_columns": ["b"]}, "no column 'b'"),
        ({"a": [1], "y": [0]}, {"target": "y", "drop_columns": ["a"]}, "no feature"),
        ({"a": [1], "y": [0]}, {"target": "y", "cv_repeats": 0}, "at least 1"),
        ({"a": [1], "fold": [0], "y": [0]}, {"target": "y"}, "no fold with rows"),
        (
            {"a": [1, 2], "fold": [0, 1], "y": [0, 1]},
            {"target": "y", "cv_repeats": 2},
            "leave out cv_repeats",
        ),
        ({"a": [], "y": []}, {"target": "y"}, "has no rows"),
        ({"a": range(15), "y": 0}, {"target": "y"}, "needs at least 16"),
        ({"a": range(16), "y": 0}, {"target": "y", "cv_folds": 0}, "at least 2"),
        ({"a": range(16), "y": 0}, {"target": "y", "budget": 0}, "budget must be"),
    ],
)
def test__quote_tokens__data_start_would_refuse__refused_alike(
    tmp_path: Path, frame: dict, kwargs: dict, message: str
) -> None:
    csv = tmp_path / "t.csv"
    pd.DataFrame(frame).to_csv(csv, index=False)

    with pytest.raises(control.ControlError, match=message):
        control.quote_tokens(csv, **kwargs)


def test__quote_tokens__target_called_fold__no_fold_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_quote(monkeypatch, 10, _LEFT)
    csv = tmp_path / "t.csv"
    pd.DataFrame({"a": range(16), "Fold": [0, 1] * 8}).to_csv(csv, index=False)

    out = control.quote_tokens(csv, target="Fold")

    assert (out["rows"], out["columns"], out["folds"]) == (16, 1, 8)
    assert out["fold_column"] is None


def test__quote_tokens__no_such_file__refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        control.quote_tokens(tmp_path / "missing.csv", target="y")


@pytest.mark.parametrize(
    ("folds", "config"),
    [
        ([-1] * 10 + [1] * 12 + [0] * 18, {}),
        ([-1] * 10 + [1] * 12 + [0] * 18, {"single_fold": True}),
        (None, {"n_splits": 5}),
        (None, {"n_splits": 7}),  # uneven: the first 5 folds a row more
        (None, {"n_splits": 5, "single_fold": True}),
        (None, {"n_splits": 4, "n_repeats": 2}),
    ],
)
def test__quote_tokens__the_same_folds_and_columns_the_session_quotes_at_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    folds: list | None,
    config: dict,
) -> None:
    from autofit.session.host import Host, data_profile, load_data

    asked = _fake_quote(monkeypatch, 10, _LEFT)
    csv = tmp_path / "t.csv"
    frame = {"a": range(40), "b": 1, "y": 0}
    if folds:
        frame["fold"] = folds
    pd.DataFrame(frame).to_csv(csv, index=False)
    X, y = load_data({"csv": str(csv), "target": "y"})
    host = Host.__new__(Host)
    host.config, host.profile = config, data_profile(X, y, "regression")

    out = control.quote_tokens(
        csv,
        target="y",
        cv_folds=config.get("n_splits"),
        cv_repeats=config.get("n_repeats"),
    )
    quoted = [n for _, _, n in asked]
    session = host._held_out()

    assert (out["rows"], out["columns"]) == (
        host.profile["rows"],
        host.profile["features"],
    )
    key = "one_fold" if config.get("single_fold") else "all_folds"
    assert out["tabpfn"][key]["tokens_per_experiment"] == 10 * sum(session)
    assert set(session) <= set(quoted)


def test__use__session_json_not_readable__fails_not_the_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from autofit import settings

    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    session = tmp_path / "s1"
    session.mkdir()
    (session / sessions.META).write_text("{not json")
    info = types.SimpleNamespace(session_dir=str(session))
    ran = []

    with pytest.raises(settings.SettingsError, match="cannot be read"):
        control._use(info, "predict", "x.csv", lambda: ran.append(1) or {}, keep=())

    assert ran == []


@pytest.mark.parametrize("plugin", [True, False])
def test__check_tabpfn_endpoint__key_refused__how_to_give_it_where_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin: bool
) -> None:
    from autofit import settings
    from autofit.core import endpoints

    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    settings.save(settings.parse("http://gpu:8080"))
    monkeypatch.setattr(
        endpoints, "reachable", lambda _: endpoints.Check(False, "refused", "key")
    )
    rows = []

    control._check_tabpfn_endpoint(lambda *row: rows.append(row), plugin)

    [(_, ok, _, fix)] = rows
    assert not ok and "autofit configure" in fix
    assert ("/af configure key" in fix) is plugin


def test__command__session_json_not_readable__said_no_host_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings

    session = tmp_path / "s1"
    session.mkdir()
    (session / sessions.META).write_text("[1, 2]")

    def spawn(*_: object, **__: object) -> None:
        raise AssertionError("a host was started")

    monkeypatch.setattr(control, "_spawn", spawn)

    with pytest.raises(settings.SettingsError, match="cannot be read"):
        control._command(sessions.info(session), {"type": "status"})
