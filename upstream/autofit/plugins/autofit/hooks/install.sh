# The install of Autofit a plugin folder runs, sourced by the plugin's scripts:
#
#   root=<plugin folder> data=<plugin data folder>; . hooks/install.sh
#
# Each plugin folder gets an install of its own under <data>/installs, named by a
# checksum of the folder's path. Checkouts loaded with `--plugin-dir` all share
# one data folder (`autofit-inline`), and each must run its own code; an update
# of the installed plugin moves its folder, so it gets a new install too.
#
# Sets `install` (its folder), `venv` (its Python environment), `stamp` (what it
# was installed from) and `bin` (`autofit` and `autofit-python` alone, for PATH).

install="$data/installs/$(printf '%s' "$root" | cksum | cut -d ' ' -f 1)"
venv="$install/venv"
stamp="$install/installed"
bin="$install/bin"

# What an install of the plugin folder comes from: its lock (the install's folder
# already stands for the plugin folder's path).
source_line() { cksum <"$root/uv.lock"; }

# Whether the install is missing or not the one the folder makes now. A checkout
# changes in place: a source file newer than the install counts as a change too.
outdated() {
    [ ! -x "$venv/bin/autofit" ] || [ "$(cat "$stamp" 2>/dev/null)" != "$(source_line)" ] ||
        [ -n "$(find "$root/src" -newer "$stamp" -print -quit 2>/dev/null)" ]
}

# The marker of a setup still installing, in the install folder `$1` (this one by
# default). It holds the pids of the setup and of its `uv sync`, each written just
# after the marker or the sync starts; the sync can outlive the setup when Claude
# Code quits. A marker with neither running, or older than 5 minutes, was left
# behind. `ps`, not `kill -0`: another user's process counts as running.
installing() {
    [ -n "$(find "${1:-$install}/installing" -maxdepth 0 -mmin -5 2>/dev/null)" ] || return 1
    owners="$(cat "${1:-$install}/installing/pid" 2>/dev/null)"
    [ -n "$owners" ] || return 0
    for owner in $owners; do
        ps -p "$owner" >/dev/null 2>&1 && return 0
    done
    return 1
}

# `$1` as one word in single quotes, for a generated script.
quoted() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

# `{"error": $1, "installing": $2}`: no double quotes or backslashes left raw in $1.
error_json() { printf '{"error": "%s", "installing": %s}' "$(printf '%s' "$1" | sed 's/[\\"]/\\&/g')" "$2"; }

# A script that runs `$2` from the venv as `$1`, or, before the venv has it, fails
# with why (as JSON when the call asked for JSON): never another install's. The
# JSON says `installing` until the setup has run and failed (its log there, its
# marker gone), so the mod knows whether to try again. A uv too old to install
# (session_start.sh) is named with its fix: the log's line, which holds no
# double quotes or backslashes.
wrapper() {
    pending="Autofit is not installed for $root yet: it installs when Claude Code starts or the plugin loads, in about a minute"
    failed="Installing Autofit for $root failed: see $install/setup.log"
    printf '#!/bin/sh\nprogram=%s\ninstall=%s\n' "$(quoted "$venv/bin/$2")" "$(quoted "$install")"
    printf 'if [ -x "$program" ]; then exec "$program" "$@"; fi\n'
    printf 'if [ -f "$install/setup.log" ] && [ -z "$(find "$install/installing" -mmin -5 2>/dev/null)" ]; then\n'
    printf '    why=%s; json=%s\n' "$(quoted "$1: $failed")" "$(quoted "$(error_json "$failed" false)")"
    printf '    uv_fix="$(sed -n %s "$install/setup.log")"\n' "$(quoted '/cannot install Autofit/{p;q;}')"
    printf '    if [ -n "$uv_fix" ]; then why=%s"$uv_fix"; json=%s"$uv_fix"%s; fi\n' \
        "$(quoted "$1: ")" "$(quoted '{"error": "')" "$(quoted '", "installing": false}')"
    printf 'else\n'
    printf '    why=%s; json=%s\n' "$(quoted "$1: $pending")" "$(quoted "$(error_json "$pending" true)")"
    printf 'fi\n'
    printf 'case " $* " in\n'
    printf '*" --json "*) printf "%%s\\n" "$json" ;;\n'
    printf '*) printf "%%s\\n" "$why" >&2 ;;\n'
    printf 'esac\nexit 1\n'
}
