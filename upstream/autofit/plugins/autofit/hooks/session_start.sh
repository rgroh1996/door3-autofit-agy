#!/bin/sh
# Autofit's setup at Claude Code session start, run by the plugin.
#
# Installs Autofit for this plugin folder (uv, from the folder's own uv.lock; a
# uv too old for it gets its fix instead) the first time and again whenever the
# folder changed (its lock, or a source file), without the development tools. Each plugin folder has an install of its own
# (hooks/install.sh), so several checkouts open at once each run their own code.
# Every time: puts this install's `autofit` and `autofit-python` first on PATH for
# this session's shell commands (failing until it is installed), links them to
# ~/.autofit/bin for the user's shell once installed (the last session started
# wins there), and removes the installs of folders that are gone and that nothing
# runs from. While it installs, `installing` in the install tells hooks/mcp_server.sh
# to wait. Silent when all is well; otherwise one line for the user and the same
# for Claude, with the fix.

root="${CLAUDE_PLUGIN_ROOT:?}"
data="${CLAUDE_PLUGIN_DATA:?}"
. "$(dirname "$0")/install.sh"
problems=""
# The oldest uv that installs Autofit: pyproject.toml's `required-version`, and
# `MIN_UV` in prerequisites.py.
min_uv=0.11

# Whether uv version `$1` is at least `min_uv`, numbers compared part by part.
uv_new_enough() { printf '%s\n' "$min_uv" "$1" | sort -t. -k1,1n -k2,2n -k3,3n -C; }

# The conversation this Claude Code is in now, for the feedback zip of
# `export_feedback`: the MCP server keeps the conversation id it started with,
# and /clear or a resume starts another conversation and runs this hook again.
# Kept in <data>/conversations/<Claude Code's pid>, which hooks/mcp_server.sh
# hands its server; the files of Claude Codes that are gone go.
[ -t 0 ] || input="$(cat)"
conversation="$(printf '%s' "$input" |
    sed -n 's/.*"session_id"[[:space:]]*:[[:space:]]*"\([0-9A-Za-z-]*\)".*/\1/p' | head -n 1)"
if [ -n "$CLAUDE_PID" ] && [ -n "$conversation" ]; then
    mkdir -p "$data/conversations"
    printf '%s\n' "$conversation" >"$data/conversations/$CLAUDE_PID.$$" &&
        mv -f "$data/conversations/$CLAUDE_PID.$$" "$data/conversations/$CLAUDE_PID"
fi
for kept in "$data"/conversations/*; do
    pid="$(basename "$kept")"
    case "$pid" in
    *[!0-9]* | '') continue ;;
    esac
    kill -0 "$pid" 2>/dev/null || rm -f "$kept"
done

# Whether a process runs from the venv in folder `$1`: a server or a fit still
# running from an install whose plugin folder is gone keeps it.
# (`ps` first, alone: a `grep` started beside it would list the path itself.)
runs_from() {
    processes="$(ps -A -ww -o args= 2>/dev/null)"
    printf '%s\n' "$processes" | grep -qF -- "$1/venv/"
}

# `autofit` and `autofit-python` of this install, first on PATH for this session's
# shell commands, even before it is installed (or when that failed): they fail
# then, instead of reaching another checkout's on PATH. `autofit-python` is
# Autofit's Python, with pandas, for Claude's look at the data; not named
# `python`, so it never shadows the user's own. Scripts, not links: Python
# started through a link elsewhere does not find its venv. Written aside and
# moved in, so a session that runs one never reads half of it.
mkdir -p "$bin"
for name in autofit:autofit autofit-python:python; do
    wrapper "${name%%:*}" "${name#*:}" >"$bin/${name%%:*}.$$"
    chmod +x "$bin/${name%%:*}.$$"
    mv -f "$bin/${name%%:*}.$$" "$bin/${name%%:*}"
done
if [ -n "$CLAUDE_ENV_FILE" ]; then
    printf 'export PATH=%s:"$PATH"\n' "$(quoted "$bin")" >>"$CLAUDE_ENV_FILE"
    # Claude's `autofit doctor` then names /af login, not `autofit login` in a shell.
    printf 'export AUTOFIT_VIA_PLUGIN=1\n' >>"$CLAUDE_ENV_FILE"
fi
# The plugin folder this install is for, for the cleanup below; written aside and
# moved in, so another session's cleanup never reads it empty.
printf '%s\n' "$root" >"$install/root.$$" && mv -f "$install/root.$$" "$install/root"

if ! command -v uv >/dev/null 2>&1; then
    problems="uv is not installed: install it (https://docs.astral.sh/uv/getting-started/installation/), then restart Claude Code."
else
    # One setup installs at a time: at a launch this hook and the mod's
    # (hooks/setup.sh) can start together. `installing` is made atomically; the
    # other waits for it (up to this hook's 5 minutes), also when the install
    # already looks current (its stamp is written just before its marker goes),
    # and leaves without a marker of its own once it is: a setup beside it that
    # finds the install ready must not see a marker then. A marker left behind
    # (`installing`) is taken over.
    locked=false
    waited=0
    while { outdated || installing; } && [ "$waited" -le 300 ]; do
        if outdated && mkdir "$install/installing" 2>/dev/null; then
            printf '%s\n' "$$" >"$install/installing/pid"
            locked=true
            break
        fi
        if installing; then
            sleep 1
        elif mkdir "$install/takeover" 2>/dev/null; then
            # One setup takes a marker over at a time, and looks again first:
            # another may have just taken it over and made its own.
            installing || rm -rf "$install/installing"
            rmdir "$install/takeover"
        elif [ -n "$(find "$install/takeover" -maxdepth 0 -mmin +1 2>/dev/null)" ]; then
            # Left by a setup killed while it took a marker over.
            rmdir "$install/takeover"
        else
            sleep 1
        fi
        waited=$((waited + 1))
    done
    if [ "$locked" = true ]; then
        # Not editable: a server or fit already running keeps working when an
        # update removes the folder (the cleanup below keeps the install then).
        # Autofit itself is always rebuilt: its version does not change with its code.
        # A uv too old for it is refused with the fix, in the log too: the
        # `autofit` wrapper (install.sh) shows that line when the mod's setup
        # ran this hook, whose message nobody then sees. Another setup may have
        # made the install just before this one took the marker: then it is left
        # as it is. The stamp is written aside and moved in, so a setup or server
        # checking it never reads it empty.
        if outdated; then
            uv_version="$(uv --version 2>/dev/null | sed -n 's/^uv \([0-9][0-9.]*\).*/\1/p')"
            if [ -n "$uv_version" ] && ! uv_new_enough "$uv_version"; then
                problems="uv $uv_version cannot install Autofit, which needs uv $min_uv or newer: run uv self update (or update uv the way you installed it), then restart Claude Code."
                printf '%s\n' "$problems" >"$install/setup.log"
            else
                UV_PROJECT_ENVIRONMENT="$venv" uv sync --quiet --frozen --no-dev \
                    --no-editable --reinstall-package autofit --project "$root" \
                    >"$install/setup.log" 2>&1 &
                printf '%s\n' "$!" >>"$install/installing/pid"
                wait "$!" || problems="installing Autofit failed; see $install/setup.log."
            fi
            if [ -z "$problems" ] && [ -x "$venv/bin/autofit" ]; then
                source_line >"$stamp.$$" && mv -f "$stamp.$$" "$stamp"
            fi
        fi
        rm -rf "$install/installing"
    fi
    # The user's own shell gets the last session's install, once it works.
    if [ -x "$venv/bin/autofit" ]; then
        mkdir -p "$HOME/.autofit/bin"
        # Owner-only: it holds the sign-in token, sessions and feedback zips.
        chmod 700 "$HOME/.autofit"
        ln -sf "$bin/autofit" "$HOME/.autofit/bin/autofit"
        ln -sf "$bin/autofit-python" "$HOME/.autofit/bin/autofit-python"
    fi
fi

# The installs of folders that are gone (an update moved the plugin, or a checkout
# was removed) or no longer a plugin folder, without the uv.lock an install comes
# from (the plugin moved within a checkout), unless something still runs from them
# or installs them.
for kept in "$data"/installs/*/root; do
    [ -f "$kept" ] || continue
    folder="$(cat "$kept")"
    gone="$(dirname "$kept")"
    if [ -n "$folder" ] && [ ! -f "$folder/uv.lock" ] && ! installing "$gone" &&
        ! runs_from "$gone"; then
        rm -rf "$gone"
    fi
done

if [ -n "$problems" ]; then
    # JSON strings: no double quotes or backslashes in the messages above.
    message="Autofit setup:$(printf '%s' " $problems" | tr -s ' ')"
    printf '{"systemMessage": "%s", "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "%s Tell the user how to fix it before running Autofit."}}\n' \
        "$message" "$message"
fi
exit 0
