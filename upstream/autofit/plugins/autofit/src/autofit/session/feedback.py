"""A zip for the Autofit team when something went wrong: `autofit feedback`.

It holds the three things that show what happened, and only what of them the
team needs:

- the Autofit agent's conversation in a session (`work/conversation_log.json`,
  written when the agent's run ends);
- the Claude Code conversation Autofit was run from, found by the conversation's
  id (an id the caller names is found exactly, or reported not found), else the
  newest of the project folder; `summary.md` says which and how. Its messages
  only (what the user typed, what Claude wrote and thought, each tool call and
  its result). The rest of the transcript stays out: the API requests, which
  carry the user's instructions files, skills and connectors; the account,
  organization and context records; each record's working folder, branch and
  ids; the reminders Claude Code adds to messages; pasted images;
- a few of the user's Claude Code settings that change how Autofit runs: the
  model, the layout, the permission mode, the plugins, the hooks by event and
  script name, the names of the `env` variables. Not the files themselves.

Nothing is sent: the zip is written under `~/.autofit/feedback`, readable by the
user alone, and the user decides where it goes. Both conversations hold what they
saw, rows of the data among them. Secrets are taken out anywhere in the zip, as
written and as JSON escapes them: the TabPFN token (from the environment and the
one `autofit login` saved) and the value of every environment variable named like a
secret, the settings' `env` blocks included. The home folder is written `~`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path

from autofit.prerequisites import login_token_file, private_dir
from autofit.session import sessions
from autofit.settings import key_file

FEEDBACK_DIR = Path("~/.autofit/feedback")
REDACTED = "[REDACTED]"
# Environment variables whose values are taken out of everything in the zip.
# AUTH, but not AUTHOR or AUTHORS.
_AUTH = r"AUTH(?!ORS?(?![A-Z]))"
_SECRET_NAME = re.compile(rf"TOKEN|KEY|SECRET|PASSW|CREDENTIAL|{_AUTH}", re.IGNORECASE)
# Shorter values, and flags and numbers (`1`, `true`), would replace ordinary
# words everywhere; a credential is longer than that.
_MIN_SECRET = 6
_NOT_SECRET = {"true", "false", "yes", "no", "on", "off", "none", "null"}
# Where a credential can start: not inside a word, but right after an escape
# such as the `\n` in a JSON string.
_START = r"(?:(?<=\\[nrt])|(?<![A-Za-z0-9_]))"
# `NAME=` with a NAME like a secret's, as in a `.env` or `export`.
_ASSIGNED = (
    _START + rf"([A-Z0-9_]*(?:TOKEN|KEY|SECRET|PASSW|CREDENTIAL|{_AUTH})[A-Z0-9_]*="
)
# Credentials by their shape, taken out wherever they appear: keys pasted into a
# conversation, a `.env` or a curl command a tool printed. Group 1, when there is
# one, stays.
_SECRET_SHAPES = [
    re.compile(p)
    for p in (
        _START + r"sk-[A-Za-z0-9_-]{20,}",
        _START + r"gh[pousr]_[A-Za-z0-9]{20,}",
        _START + r"github_pat_[A-Za-z0-9_]{20,}",
        _START + r"AKIA[0-9A-Z]{16}(?![A-Za-z0-9])",
        _START + r"xox[abprs]-[A-Za-z0-9-]{10,}",
        _START + r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
        _START + r"((?i:bearer)\s+)[A-Za-z0-9._~+/=-]{16,}",
        r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        # `NAME=` and a quoted value, spaces and all, up to its closing quote:
        # escaped once or more (a JSON string, JSON inside one), then plain.
        _ASSIGNED + r'(\\+"))[^"\\\n]{6,}(?=\\+")',
        _ASSIGNED + r'("))[^"\n]{6,}(?=")',
        _ASSIGNED + r"('))[^'\n]{6,}(?=')",
        # `NAME=` and a bare value, or a quoted one that does not close.
        _ASSIGNED + r'(?:\\+"|["\'])?)' + r"[^\s\"'\\]{6,}",
    )
]
# A Claude Code conversation id, as its transcript's file name has it.
_CONVERSATION = re.compile(r"[0-9A-Za-z][0-9A-Za-z-]{7,63}")
# A shell variable set for one command: `API_KEY=... notify.sh`.
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# What the zip's files are, in the words the result uses.
_WHAT = {
    "agent_conversation.json": "the Autofit agent's conversation",
    "claude_conversation.jsonl": "the Claude Code conversation",
    "claude_settings.json": "a few Claude Code settings",
}


def claude_dir() -> Path:
    """Claude Code's folder: `$CLAUDE_CONFIG_DIR`, else `~/.claude`."""
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude").expanduser()


def project_folder(project: Path) -> Path:
    """Where Claude Code keeps the transcripts of conversations in `project`."""
    return claude_dir() / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(project))


def find_transcript(
    conversation: str | None, project: Path, *, strict: bool = False
) -> tuple[Path | None, str]:
    """A conversation's transcript and how it was found, else None and why not.

    By `conversation`'s id; when it has none, or (unless `strict`, for an id the
    caller named) when its transcript is not found, the project's newest one.
    """
    if conversation:
        if not _CONVERSATION.fullmatch(conversation):
            raise ValueError(f"not a Claude Code conversation id: {conversation!r}")
        found = sorted((claude_dir() / "projects").glob(f"*/{conversation}.jsonl"))
        if found:
            return found[0], "by its id"
        if strict:
            return None, f"Claude Code conversation {conversation}: not found"
    newest = sorted(
        project_folder(project).glob("*.jsonl"), key=lambda p: p.stat().st_mtime
    )
    if newest:
        return newest[-1], f"as the newest in {project}"
    return None, f"Claude Code conversation: none found for {project}"


def settings_files(project: Path) -> dict[str, Path]:
    """The Claude Code settings files that exist, by where they apply."""
    own = project / ".claude"
    files = {
        "user": claude_dir() / "settings.json",
        "project": own / "settings.json",
        "project.local": own / "settings.local.json",
    }
    return {name: path for name, path in files.items() if path.is_file()}


def settings_summary(data: dict) -> dict:
    """What of a settings file changes how Autofit runs, and nothing else.

    Hooks by event, matcher and the name of the program each runs, never the
    command line; `env` by name; the status line only as set or not.
    """
    out: dict = {k: data[k] for k in ("model", "tui") if isinstance(data.get(k), str)}
    permissions = data.get("permissions")
    if isinstance(permissions, dict) and isinstance(
        permissions.get("defaultMode"), str
    ):
        out["permission_mode"] = permissions["defaultMode"]
    plugins = data.get("enabledPlugins")
    if isinstance(plugins, dict):
        out["enabled_plugins"] = sorted(str(k) for k, on in plugins.items() if on)
    hooks = data.get("hooks")
    if isinstance(hooks, dict):
        out["hooks"] = {
            str(event): [_hook(group) for group in groups if isinstance(group, dict)]
            for event, groups in hooks.items()
            if isinstance(groups, list)
        }
    if isinstance(data.get("env"), dict):
        out["env_names"] = sorted(str(k) for k in data["env"])
    if "statusLine" in data:
        out["status_line"] = bool(data["statusLine"])
    return out


def _hook(group: dict) -> dict:
    """A hook group as its matcher and the names of the programs it runs."""
    programs = []
    for hook in group.get("hooks") or []:
        name = (
            _program(str(hook.get("command") or "")) if isinstance(hook, dict) else ""
        )
        if name:
            programs.append(name)
    return {"matcher": group.get("matcher") or "*", "programs": programs}


def _program(command: str) -> str:
    """The name of the program a shell command runs; '' when it is not clear.

    Never a variable set for the command (`API_KEY=... notify.sh`): its value can
    be a secret. `env` and its own settings before the program are skipped too.
    """
    try:
        words = shlex.split(command)
    except ValueError:  # an open quote: not a command to make out
        return ""
    while words and (_ASSIGNMENT.match(words[0]) or Path(words[0]).name == "env"):
        words = words[1:]
        while words and words[0].startswith("-"):  # `env -i`
            words = words[1:]
    return Path(words[0]).name if words else ""


_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>\s*", re.DOTALL)


def _text(text: str) -> str:
    """Message text without the reminders Claude Code adds to it."""
    return _REMINDER.sub("", text)


def _blocks(content: object) -> object:
    """A message's content as the team needs it: text, tool calls and results.

    Thinking keeps its text, not its signature; images become a placeholder.
    """
    if isinstance(content, str):
        return _text(content)
    if not isinstance(content, list):
        return content
    kept = []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            kept.append({"type": "text", "text": _text(str(block.get("text", "")))})
        elif kind == "thinking":
            kept.append({"type": "thinking", "thinking": block.get("thinking", "")})
        elif kind == "tool_use":
            kept.append({k: block.get(k) for k in ("type", "id", "name", "input")})
        elif kind == "tool_result":
            kept.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.get("tool_use_id"),
                    "is_error": bool(block.get("is_error")),
                    "content": _blocks(block.get("content")),
                }
            )
        elif kind == "image":
            kept.append({"type": "text", "text": "[image removed]"})
    return kept


def conversation_messages(transcript: Iterable[str]) -> tuple[str, str | None]:
    """A Claude Code transcript's lines (JSONL) as its messages only, one per line.

    The user's and Claude's messages, each with its time, role, model and content
    (`_blocks`). Messages Claude Code adds itself (`isMeta`) and every other
    record stay out. Also the Claude Code version that wrote the last record.
    Line by line: a transcript can be large, its messages are a small part of it.
    """
    lines = []
    version = None
    for line in transcript:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        version = record.get("version") or version
        if record.get("type") not in ("user", "assistant"):
            continue
        message = record.get("message")
        if record.get("isMeta") or not isinstance(message, dict):
            continue
        kept = {
            "timestamp": record.get("timestamp"),
            "role": message.get("role") or record["type"],
            "content": _blocks(message.get("content")),
        }
        if message.get("model"):
            kept["model"] = message["model"]
        lines.append(json.dumps(kept, ensure_ascii=False))
    return ("\n".join(lines) + "\n" if lines else ""), version


def _secrets(settings: list[dict]) -> list[str]:
    """Values to take out of every file, longest first, each as JSON writes it too.

    The TabPFN token, wherever it came from (the environment and the login's,
    which can be another), and the values of the
    environment variables named like a secret: this process's and the settings'
    `env` blocks. The files are JSON text: a secret with a quote, a backslash or a
    character beyond ASCII is in them escaped.
    """
    found = set()
    try:
        found.add(login_token_file().read_text().strip())
    except OSError:
        pass
    try:  # the keys of the user's TabPFN endpoints, which match no pattern
        found.update(
            str(v).strip() for v in json.loads(key_file().read_text()).values()
        )
    except (OSError, ValueError, AttributeError):
        pass
    envs = [dict(os.environ)] + [s.get("env") or {} for s in settings]
    for env in envs:
        if not isinstance(env, dict):
            continue
        for name, value in env.items():
            if _SECRET_NAME.search(str(name)) and isinstance(value, str):
                found.add(value.strip())
    values = {
        v
        for v in found
        if len(v) >= _MIN_SECRET and not v.isdigit() and v.lower() not in _NOT_SECRET
    }
    forms = set()
    for v in values:
        forms |= {v, json.dumps(v)[1:-1], json.dumps(v, ensure_ascii=False)[1:-1]}
    return sorted(forms, key=len, reverse=True)


def _scrub(text: str, secrets: list[str]) -> str:
    """`text` without the secrets, and with the home folder written `~`.

    The secrets are the known values (`_secrets`) and anything shaped like a
    credential (`_SECRET_SHAPES`). The home folder goes as written and as Claude
    Code names folders after it (`-Users-jane-...`), which hold the user name too.
    """
    for secret in secrets:
        text = text.replace(secret, REDACTED)
    for shape in _SECRET_SHAPES:
        text = shape.sub(lambda m: (m.group(1) if m.re.groups else "") + REDACTED, text)
    home = str(Path.home())
    text = text.replace(home, "~")
    # Whole only: a home like `/root` is `-root`, also the end of `square-root`.
    encoded = re.escape(re.sub(r"[^A-Za-z0-9]", "-", home))
    return re.sub(r"(?<![A-Za-z0-9])" + encoded + r"(?![A-Za-z0-9])", "-~", text)


def _read_settings(path: Path) -> dict:
    """A settings file as data ({} if unreadable)."""
    try:
        data = json.loads(path.read_text(errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _live_conversation() -> str | None:
    """The conversation the Claude Code running this is in now, when it is known.

    The MCP server keeps the `$CLAUDE_CODE_SESSION_ID` it started with, but /clear
    or a resume moves Claude Code to another conversation. The plugin's
    session-start hook, which runs again then, keeps the current id in a file;
    hooks/mcp_server.sh names it in `$AUTOFIT_CONVERSATION_FILE`.
    """
    path = os.environ.get("AUTOFIT_CONVERSATION_FILE")
    if not path:
        return None
    try:
        return Path(path).read_text().strip() or None
    except OSError:
        return None


def _new_zip(folder: Path, name: str) -> tuple[Path, int]:
    """A new file for the zip, owner-only from the start (it holds conversations).

    Never one that exists: a second export in the same second gets `-2`, `-3`, ...
    """
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        path = folder / (f"{name}.zip" if n == 1 else f"{name}-{n}.zip")
        try:
            return path, os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
    raise OSError(f"no free name for {name}.zip in {folder}")


def _holds(included: list[str]) -> str:
    """What the zip holds, for the user: in words, and what the conversations show."""
    what = [_WHAT[n] for n in included if n in _WHAT]
    if not what:
        return "It holds only summary.md."
    listed = ", ".join(what[:-1]) + (" and " if len(what) > 1 else "") + what[-1]
    shows = (
        " The conversations hold what they saw, rows of your data among them."
        if any(
            n.endswith(("conversation.json", "conversation.jsonl")) for n in included
        )
        else ""
    )
    return f"It holds {listed}, known secrets and key-shaped text taken out.{shows}"


def collect(
    ref: str | None = None,
    *,
    message: str | None = None,
    conversation: str | None = None,
    no_session: bool = False,
    project: str | Path | None = None,
    session_root: str | Path | None = None,
    out_dir: str | Path | None = None,
    layout: str | None = None,
) -> dict:
    """Write the zip; where it is, what it holds and what was not found.

    `ref` picks the Autofit session (default: the latest); `no_session` leaves the
    agent's conversation out, as for a Claude Code conversation that follows none.
    `conversation` is the Claude Code conversation id, found exactly; without it,
    the one the Claude Code running this is in now (`_live_conversation`), else
    `$CLAUDE_CODE_SESSION_ID`, else the project's newest. `project` is the
    conversation's folder (default `$CLAUDE_PROJECT_DIR`, else the current one).
    `layout` is the layout Claude Code draws in (`fullscreen` or `classic`), as
    the plugin sees it: the settings files may say otherwise, as a session can start
    without some of them (`--setting-sources`).
    """
    project = Path(
        project or os.environ.get("CLAUDE_PROJECT_DIR") or Path.cwd()
    ).expanduser()
    session = None
    if not no_session:
        try:
            session = sessions.find_session(ref, session_root)
        except LookupError:
            if ref is not None:
                raise

    texts: dict[str, str] = {}
    missing: list[str] = []
    if session is None:
        missing.append(
            "Autofit agent conversation: "
            + ("no Autofit session followed" if no_session else "no Autofit session")
        )
    else:
        log = Path(session.session_dir) / "work" / "conversation_log.json"
        if log.is_file():
            texts["agent_conversation.json"] = log.read_text(errors="replace")
        else:
            missing.append(
                f"Autofit agent conversation: session {session.session_id} has none "
                "yet (it is written when the agent's run ends)"
            )
    transcript, found = find_transcript(
        conversation
        or _live_conversation()
        or os.environ.get("CLAUDE_CODE_SESSION_ID")
        or None,
        project,
        strict=bool(conversation),
    )
    claude_version = None
    if transcript:
        with transcript.open(errors="replace") as lines:
            texts["claude_conversation.jsonl"], claude_version = conversation_messages(
                lines
            )
    else:
        missing.append(found)
    settings = {
        name: _read_settings(path) for name, path in settings_files(project).items()
    }
    summaries = {name: settings_summary(data) for name, data in settings.items()}
    if layout:
        summaries = {"in_effect": {"layout": layout}, **summaries}
    if summaries:
        texts["claude_settings.json"] = json.dumps(summaries, indent=2) + "\n"
    if not settings:
        missing.append("Claude Code settings: no settings files")
    secrets = _secrets(list(settings.values()))

    versions = sessions.model_versions()
    lines = [
        "# Autofit feedback",
        "",
        f"Created {time.strftime('%Y-%m-%d %H:%M:%S %z')}.",
        "",
        "## What happened",
        "",
        message or "(not said)",
        "",
        "## Versions",
        "",
        "- " + ", ".join(f"{name} {v}" for name, v in versions.items()),
        f"- {platform.platform()}",
        f"- Claude Code {claude_version or 'version not in the transcript'}",
    ]
    if transcript:
        lines += [
            "",
            "## Claude Code conversation",
            "",
            f"- {transcript.stem}, found {found}",
        ]
    if session is not None:
        lines += [
            "",
            "## Autofit session",
            "",
            f"- {session.session_id}: {session.state}, {session.metric or '-'}, "
            f"{session.n_experiments} experiments, round {session.round}",
        ]
        error = sessions.read_meta(session.session_dir).get("last_error")
        if error:
            lines.append(f"- last error: {error}")
    lines += ["", "## In this zip", ""] + [f"- {name}" for name in sorted(texts)]
    if missing:
        lines += ["", "## Not found", ""] + [f"- {m}" for m in missing]
    texts["summary.md"] = "\n".join(lines) + "\n"

    suffix = f"-{session.session_id}" if session else ""
    name = f"autofit-feedback-{time.strftime('%Y%m%d-%H%M%S')}{suffix}"
    folder = (
        Path(out_dir).expanduser()
        if out_dir
        else private_dir(FEEDBACK_DIR.expanduser())
    )
    path, fd = _new_zip(folder, name)
    with os.fdopen(fd, "wb") as f, zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        for entry in sorted(texts):
            z.writestr(entry, _scrub(texts[entry], secrets))

    included = sorted(texts)
    shown = str(path).replace(str(Path.home()), "~")
    holds = _holds(included)
    text = (
        f"Saved {shown}. {holds} Nothing was sent. Before you share it, publicly or "
        "privately, make sure it holds nothing you are not comfortable sharing."
    )
    if missing:
        text += " Not found: " + "; ".join(missing) + "."
    return {
        "path": str(path),
        "shown": shown,  # the path with the home folder written `~`
        "session_id": session.session_id if session else None,
        "conversation": transcript.stem if transcript else None,
        "included": included,
        "missing": missing,
        "text": text,
        # One line for the sidebar: where, nothing sent, what it holds.
        "brief": f"Feedback zip at {shown}. Nothing was sent. {holds}",
    }
