"""`autofit feedback`: the zip of both conversations and the Claude Code settings."""

from __future__ import annotations

import base64
import json
import os
import re
import string
import zipfile
from pathlib import Path

import pytest

from autofit.session import feedback
from autofit.session.cli import main

# Fake credentials for the scrubber tests, built at runtime so that secret
# scanners find no credential-shaped literal in the source.
_FAKE_BASIC = "Basic " + base64.b64encode(b"user:password").decode()
_FAKE_BEARER = string.ascii_lowercase[:16] + "1234"
_FAKE_SK = "sk-ant-api03-" + string.ascii_lowercase + "0123"
_FAKE_AKIA = "AKIA" + string.ascii_uppercase[:16]
_PRIVATE_KEY = "PRIVATE" + " KEY"

TOKEN = "tabpfn-token-0123456789"
LOGIN_TOKEN = "login-token-5555544444"
ENV_SECRET = "shell-secret-abcdefgh"
SETTINGS_SECRET = "settings-secret-ijklmnop"
SHORT_SECRET = "s3cr3t"
QUOTED_SECRET = 'pa"ss\\wörd-42'
HOOK_SECRET = "hook-only-secret-qrstuvwx"
CONVERSATION = "00000000-0000-4000-8000-000000000001"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home with Claude Code's folder; no Claude Code conversation in the env."""
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    for name in (
        "CLAUDE_CODE_SESSION_ID",
        "AUTOFIT_CONVERSATION_FILE",
        "CLAUDE_PROJECT_DIR",
        "TABPFN_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    return home


def _session(root: Path, session_id: str, log: object | None) -> Path:
    d = root / session_id
    (d / "work").mkdir(parents=True)
    (d / "session.json").write_text(
        json.dumps({"session_id": session_id, "state": "fitted", "metric": "roc_auc"})
    )
    (d / "work" / "train.csv").write_text("tenure,churn\n1,DATA-ROW-SENTINEL\n")
    if log is not None:
        (d / "work" / "conversation_log.json").write_text(json.dumps(log))
    return d


def _transcript(home: Path, project: Path, conversation: str, text: str) -> Path:
    folder = feedback.project_folder(project)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{conversation}.jsonl"
    record = {
        "type": "user",
        "version": "2.1.326",
        "message": {"role": "user", "content": text},
    }
    path.write_text(json.dumps(record) + "\n")
    return path


def _read(path: str) -> dict[str, str]:
    with zipfile.ZipFile(path) as z:
        return {name: z.read(name).decode() for name in z.namelist()}


def test__collect__secrets_anywhere__taken_out_and_home_written_tilde(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, project = tmp_path / "sessions", tmp_path / "project"
    monkeypatch.setenv("TABPFN_TOKEN", TOKEN)
    # The one `autofit login` saved: another token than the shell's.
    monkeypatch.setenv("AUTOFIT_LOGIN_TOKEN_FILE", str(tmp_path / "login-token"))
    (tmp_path / "login-token").write_text(f"{LOGIN_TOKEN}\n")
    monkeypatch.setenv("MY_SERVICE_API_KEY", ENV_SECRET)
    monkeypatch.setenv("DB_PASSWORD", SHORT_SECRET)
    monkeypatch.setenv("QUOTED_SECRET", QUOTED_SECRET)
    monkeypatch.setenv("USE_KEYCHAIN", "true")  # a flag, not a secret
    (home / ".claude" / "settings.json").write_text(
        json.dumps(
            {
                "model": "opus",
                "env": {"OTHER_TOKEN": SETTINGS_SECRET, "PLAIN": "kept-out-too"},
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": f'"{home}/hooks/check.sh" --key x',
                                },
                                {"command": f"API_KEY={HOOK_SECRET} env -i notify.sh"},
                            ],
                        }
                    ]
                },
                "statusLine": {"type": "command", "command": "status --secret y"},
                "autoMode": {"environment": ["private notes about my setup"]},
                "attribution": {"commit": "Written by Jane Doe <jane@example.com>"},
                "extraKnownMarketplaces": {"private": {"source": "github:me/private"}},
            }
        )
    )
    (project / ".claude").mkdir(parents=True)
    (project / ".claude" / "settings.local.json").write_text('{"model": "sonnet"}')
    _session(
        root,
        "abc123",
        [{"role": "user", "content": f"token {TOKEN}, password {QUOTED_SECRET}"}],
    )
    _transcript(
        home,
        project,
        CONVERSATION,
        f"{TOKEN} {LOGIN_TOKEN} {ENV_SECRET} {SETTINGS_SECRET} "
        f"{SHORT_SECRET} {QUOTED_SECRET} keychain true, in {home}/data/churn.csv",
    )

    out = feedback.collect(
        None,
        message="the sidebar froze",
        conversation=CONVERSATION,
        project=project,
        session_root=root,
        out_dir=tmp_path / "out",
    )
    files = _read(out["path"])
    everything = "\n".join(files.values())

    assert sorted(files) == [
        "agent_conversation.json",
        "claude_conversation.jsonl",
        "claude_settings.json",
        "summary.md",
    ]
    for secret in (
        TOKEN,
        LOGIN_TOKEN,
        ENV_SECRET,
        SETTINGS_SECRET,
        SHORT_SECRET,
        HOOK_SECRET,
        "kept-out-too",
        str(home),
    ):
        assert secret not in everything
    # JSON writes a quote as \" and beyond ASCII as \u...: those forms too.
    for ascii_only in (True, False):
        assert (
            json.dumps(QUOTED_SECRET, ensure_ascii=ascii_only)[1:-1] not in everything
        )
    for unneeded in ("private notes", "jane@example.com", "github:me", "--key x"):
        assert unneeded not in everything
    assert "keychain true" in files["claude_conversation.jsonl"]  # not a secret
    assert "DATA-ROW-SENTINEL" not in everything  # the data file is no part of it
    assert "~/data/churn.csv" in files["claude_conversation.jsonl"]
    assert json.loads(files["claude_settings.json"]) == {
        "user": {
            "model": "opus",
            "hooks": {
                "PreToolUse": [
                    {"matcher": "Bash", "programs": ["check.sh", "notify.sh"]}
                ]
            },
            "env_names": ["OTHER_TOKEN", "PLAIN"],
            "status_line": True,
        },
        "project.local": {"model": "sonnet"},
    }
    assert "the sidebar froze" in files["summary.md"]
    assert "abc123: fitted" in files["summary.md"]
    assert "Claude Code 2.1.326" in files["summary.md"]  # from the transcript
    assert f"{CONVERSATION}, found by its id" in files["summary.md"]
    assert out["session_id"] == "abc123" and out["missing"] == []
    assert out["conversation"] == CONVERSATION
    assert Path(out["path"]).stat().st_mode & 0o777 == 0o600


def test__conversation_messages__transcript__messages_only(home: Path) -> None:
    # The kinds of records a Claude Code transcript holds besides its messages.
    reminder = (
        "<system-reminder>\nThe user's email is jane@example.com\n</system-reminder>"
    )
    records = [
        {"type": "session-owner", "accountUuid": "acct-1", "organizationUuid": "org-1"},
        {
            "type": "attachment",
            "attachment": {"type": "instructions", "text": "MY CLAUDE.md"},
        },
        {"type": "api-request-shape", "shape": {"system": "MY CLAUDE.md", "tools": []}},
        {
            "type": "user",
            "isMeta": True,
            "message": {"role": "user", "content": "Base directory for this skill"},
        },
        {
            "type": "user",
            "timestamp": "t1",
            "cwd": "/Users/jane/secret-project",
            "gitBranch": "jane/plan",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Run Autofit on churn.csv\n{reminder}"},
                    {"type": "image", "source": {"data": "aGVsbG8="}},
                ],
            },
        },
        {
            "type": "assistant",
            "timestamp": "t2",
            "version": "2.1.326",
            "requestId": "req-1",
            "message": {
                "role": "assistant",
                "model": "claude-opus-5-5",
                "usage": {"input_tokens": 9},
                "content": [
                    {"type": "thinking", "thinking": "Start it.", "signature": "SIG"},
                    {
                        "type": "tool_use",
                        "id": "tu1",
                        "name": "mcp__autofit__start_session",
                        "input": {"data_path": "churn.csv"},
                    },
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "t3",
            "toolUseResult": {"stdout": "DUPLICATE OF THE RESULT"},
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu1",
                        "content": [{"type": "text", "text": f"started{reminder}"}],
                    }
                ],
            },
        },
    ]
    transcript = "\n".join(json.dumps(r) for r in records) + "\nnot json\n"

    out, version = feedback.conversation_messages(transcript.splitlines())
    messages = [json.loads(line) for line in out.splitlines()]

    assert version == "2.1.326"
    assert messages == [
        {
            "timestamp": "t1",
            "role": "user",
            "content": [
                {"type": "text", "text": "Run Autofit on churn.csv\n"},
                {"type": "text", "text": "[image removed]"},
            ],
        },
        {
            "timestamp": "t2",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "Start it."},
                {
                    "type": "tool_use",
                    "id": "tu1",
                    "name": "mcp__autofit__start_session",
                    "input": {"data_path": "churn.csv"},
                },
            ],
        },
        {
            "timestamp": "t3",
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu1",
                    "is_error": False,
                    "content": [{"type": "text", "text": "started"}],
                }
            ],
        },
    ]
    for gone in (
        "acct-1",
        "org-1",
        "MY CLAUDE.md",
        "jane",
        "SIG",
        "req-1",
        "DUPLICATE",
    ):
        assert gone not in out


def test__collect__no_conversation_id__newest_transcript_of_the_project(
    home: Path, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    new = _transcript(home, project, "22222222-new", "new")
    old = _transcript(home, project, "11111111-old", "old")
    os.utime(old, (1, 1))

    no_id = feedback.find_transcript(None, project)
    from_env = feedback.find_transcript("99999999-gone", project)
    named = feedback.find_transcript("99999999-gone", project, strict=True)

    assert no_id == (new, f"as the newest in {project}")
    assert from_env == no_id  # an id from the environment may be stale
    assert named == (None, "Claude Code conversation 99999999-gone: not found")


def test__collect__no_session_no_agent_log__says_what_is_missing(
    home: Path, tmp_path: Path
) -> None:
    root, project = tmp_path / "sessions", tmp_path / "project"
    _transcript(home, project, CONVERSATION, "hello")

    none = feedback.collect(
        conversation=CONVERSATION, project=project, session_root=root,
        out_dir=tmp_path / "out",
    )  # fmt: skip
    _session(root, "def456", None)
    running = feedback.collect(
        conversation=CONVERSATION, project=project, session_root=root,
        out_dir=tmp_path / "out",
    )  # fmt: skip
    _session(root, "fff999", [{"role": "assistant", "content": "OTHER SESSION"}])
    unfollowed = feedback.collect(
        conversation=CONVERSATION, no_session=True, project=project,
        session_root=root, out_dir=tmp_path / "out",
    )  # fmt: skip

    assert sorted(_read(none["path"])) == ["claude_conversation.jsonl", "summary.md"]
    assert none["missing"][0] == "Autofit agent conversation: no Autofit session"
    assert "Claude Code settings: no settings files" in none["missing"]
    assert "session def456 has none yet" in running["missing"][0]
    # Nothing followed: not the newest session of some other table.
    assert unfollowed["session_id"] is None
    assert "OTHER SESSION" not in "".join(_read(unfollowed["path"]).values())
    assert unfollowed["missing"][0] == (
        "Autofit agent conversation: no Autofit session followed"
    )
    assert unfollowed["brief"].endswith(
        "It holds the Claude Code conversation, known secrets and key-shaped text "
        "taken out. The "
        "conversations hold what they saw, rows of your data among them."
    )


def test__collect__after_clear__the_conversation_now_not_the_servers_first(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The MCP server's $CLAUDE_CODE_SESSION_ID is the conversation it started in;
    # the session-start hook keeps the one Claude Code is in now.
    project = tmp_path / "project"
    _transcript(home, project, "aaaaaaaa-before-clear", "THE OLD CONVERSATION")
    _transcript(home, project, "bbbbbbbb-after-clear", "THE CONVERSATION NOW")
    now = tmp_path / "conversations" / "4242"
    now.parent.mkdir()
    now.write_text("bbbbbbbb-after-clear\n")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "aaaaaaaa-before-clear")
    monkeypatch.setenv("AUTOFIT_CONVERSATION_FILE", str(now))

    out = feedback.collect(no_session=True, project=project, out_dir=tmp_path / "out")
    files = _read(out["path"])

    assert out["conversation"] == "bbbbbbbb-after-clear"
    assert "THE CONVERSATION NOW" in files["claude_conversation.jsonl"]
    assert "THE OLD CONVERSATION" not in "".join(files.values())


def test__collect__a_named_conversation_not_found__said_not_another(
    home: Path, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    _transcript(home, project, "22222222-other", "SOMEONE ELSE'S CONVERSATION")

    out = feedback.collect(
        conversation="99999999-gone", no_session=True, project=project,
        out_dir=tmp_path / "out",
    )  # fmt: skip

    assert out["conversation"] is None
    assert "SOMEONE ELSE" not in "".join(_read(out["path"]).values())
    assert "Claude Code conversation 99999999-gone: not found" in out["missing"]
    assert "It holds only summary.md." in out["text"]


def test__collect__twice_in_one_second__two_zips(home: Path, tmp_path: Path) -> None:
    project = tmp_path / "project"
    _transcript(home, project, CONVERSATION, "hello")
    args = {"conversation": CONVERSATION, "no_session": True, "project": project}

    first = feedback.collect(message="first", out_dir=tmp_path / "out", **args)
    second = feedback.collect(message="second", out_dir=tmp_path / "out", **args)

    assert first["path"] != second["path"]
    assert "first" in _read(first["path"])["summary.md"]
    assert "second" in _read(second["path"])["summary.md"]


def test__collect__conversation_id_with_a_path__refused(
    home: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="not a Claude Code conversation id"):
        feedback.find_transcript("../../etc/passwd", tmp_path)


def test__main__feedback__json_path_and_text(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    root, project = tmp_path / "sessions", tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    _session(root, "abc123", [{"role": "assistant", "content": "done"}])
    _transcript(home, project, CONVERSATION, "hello")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CONVERSATION)

    code = main(["feedback", "--json", "-m", "it hung", "--session-root", str(root)])
    out = json.loads(capsys.readouterr().out)

    assert code == 0
    assert Path(out["path"]).parent == home / ".autofit" / "feedback"
    assert "claude_conversation.jsonl" in out["included"]
    assert "agent_conversation.json" in out["included"]
    assert out["text"].startswith("Saved ~/.autofit/feedback/autofit-feedback-")
    assert out["shown"] == "~/.autofit/feedback/" + Path(out["path"]).name


@pytest.mark.parametrize("layout", [None, "classic"])
def test__collect__layout_in_effect__beside_what_the_files_say(
    home: Path, tmp_path: Path, layout: str | None
) -> None:
    # The user's file says fullscreen; a session started without it
    # (`--setting-sources project,local`) draws classic, as the mod sees.
    project = tmp_path / "project"
    _transcript(home, project, CONVERSATION, "hello")
    (home / ".claude" / "settings.json").write_text(json.dumps({"tui": "fullscreen"}))

    out = feedback.collect(
        conversation=CONVERSATION, no_session=True, project=project,
        session_root=tmp_path / "sessions", out_dir=tmp_path / "out", layout=layout,
    )  # fmt: skip

    settings = json.loads(_read(out["path"])["claude_settings.json"])
    assert settings["user"] == {"tui": "fullscreen"}
    if layout:
        assert settings["in_effect"] == {"layout": "classic"}
    else:
        assert "in_effect" not in settings


def test__scrub__key_shaped_text_and_encoded_home__taken_out(home: Path) -> None:
    encoded = re.sub(r"[^A-Za-z0-9]", "-", str(Path.home()))
    text = (
        f"pasted {_FAKE_SK} and ghp_"
        + "a" * 36
        + f' curl -H "Authorization: Bearer {_FAKE_BEARER}"'
        + "\\nOPENAI_API_KEY=supersecretvalue\\n"
        + f"{_FAKE_AKIA} "
        + f"-----BEGIN OPENSSH {_PRIVATE_KEY}-----\\nabc\\n"
        + f"-----END OPENSSH {_PRIVATE_KEY}-----"
        + f" {encoded}-projects-x n_estimators=8 TOKEN_COUNT"
    )
    out = feedback._scrub(text, [])
    for leaked in (
        "sk-ant-api03",
        "ghp_aaaa",
        _FAKE_BEARER,
        "supersecretvalue",
        _FAKE_AKIA,
        "abc\\n-----END",
        encoded,
    ):
        assert leaked not in out
    assert "Bearer [REDACTED]" in out
    assert "OPENAI_API_KEY=[REDACTED]" in out
    assert "-~-projects-x" in out
    # Ordinary text stays.
    assert "n_estimators=8 TOKEN_COUNT" in out


def test__scrub__bearer_after_json_newline__taken_out(home: Path) -> None:
    out = feedback._scrub(f'"a\\nBearer {_FAKE_BEARER}\\n"', [])
    assert _FAKE_BEARER not in out
    assert "Bearer [REDACTED]" in out


def test__scrub__quoted_and_auth_assignments__taken_out(home: Path) -> None:
    text = (
        'export TABPFN_TOKEN="quotedsecret123" '
        "API_KEY='singlequoted456' "
        "AUTH_HEADER=authsecret789 "
        "AUTHORIZATION=authzsecret321 "
        + json.dumps('MY_SECRET="jsonescaped999"')
        + " AUTHOR_NAME=example_author"
    )
    out = feedback._scrub(text, [])
    for leaked in (
        "quotedsecret123",
        "singlequoted456",
        "authsecret789",
        "authzsecret321",
        "jsonescaped999",
    ):
        assert leaked not in out
    assert 'TABPFN_TOKEN="[REDACTED]"' in out
    assert "API_KEY='[REDACTED]'" in out
    assert "AUTH_HEADER=[REDACTED]" in out
    assert json.dumps('MY_SECRET="[REDACTED]"') in out
    assert "AUTHOR_NAME=example_author" in out


@pytest.mark.parametrize(
    ("text", "scrubbed"),
    [
        ('PASSWORD="my secret passphrase"', 'PASSWORD="[REDACTED]"'),
        ('DB_PASSWORD="p@ss w0rd!!"', 'DB_PASSWORD="[REDACTED]"'),
        ("API_KEY='abc def ghijkl'", "API_KEY='[REDACTED]'"),
        (
            f'AUTHORIZATION="{_FAKE_BASIC}"',
            'AUTHORIZATION="[REDACTED]"',
        ),
        ('SECRET="unclosed12345', 'SECRET="[REDACTED]'),
        ('AUTHOR_NAME="Jane Doe Smith"', 'AUTHOR_NAME="Jane Doe Smith"'),
    ],
)
def test__scrub__quoted_value_with_spaces__taken_out_whole(
    home: Path, text: str, scrubbed: str
) -> None:
    assert feedback._scrub(text, []) == scrubbed


@pytest.mark.parametrize("depth", [1, 2])
def test__scrub__quoted_value_in_json__taken_out_and_json_still_parses(
    home: Path, depth: int
) -> None:
    text = 'TABPFN_TOKEN="two words999"'
    for _ in range(depth):
        text = json.dumps(text)

    out = feedback._scrub(text, [])
    for _ in range(depth):
        out = json.loads(out)

    assert out == 'TABPFN_TOKEN="[REDACTED]"'


def test__secret_name__auth_but_not_author() -> None:
    assert feedback._SECRET_NAME.search("AUTHORIZATION")
    assert feedback._SECRET_NAME.search("oauth_state")
    assert not feedback._SECRET_NAME.search("GIT_AUTHOR_NAME")
    assert not feedback._SECRET_NAME.search("AUTHORS")


def test__collect__default_folder__made_private_even_if_it_exists(
    home: Path, tmp_path: Path
) -> None:
    default = home / ".autofit" / "feedback"
    default.mkdir(parents=True, mode=0o755)
    default.chmod(0o755)
    named = tmp_path / "mine"
    named.mkdir(mode=0o755)
    named.chmod(0o755)

    feedback.collect(no_session=True, project=tmp_path / "project")
    feedback.collect(no_session=True, project=tmp_path / "project", out_dir=named)

    assert default.stat().st_mode & 0o777 == 0o700
    assert named.stat().st_mode & 0o777 == 0o755


def test__scrub__short_home__whole_folder_names_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", "/root")
    out = feedback._scrub("square-root and project-root in -root-projects-x", [])
    assert out == "square-root and project-root in -~-projects-x"
