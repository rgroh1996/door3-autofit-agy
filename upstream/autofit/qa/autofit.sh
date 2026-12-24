#!/bin/sh
# Runs the `autofit` CLI on a scenario's sessions, for the QA checks.
#
#   qa/autofit.sh <scenario folder> <autofit args...>
#   qa/autofit.sh run/smoke status --json --all     # `-s` defaults to the newest session
#
# Uses this checkout's own install, the one its `--plugin-dir` sessions run
# (plugins/autofit/hooks/install.sh in the data folder `autofit-inline`), so it
# runs the same code as the Claude under test even when other checkouts are open.
# `AUTOFIT` overrides it.
set -eu

folder="$(cd "${1:?scenario folder}" && pwd)"
shift
export AUTOFIT_SESSION_ROOT="$folder/sessions"
# Reports and live pages go where the Claude under test writes its own: its
# working folder (qa/prepare.py), not the folder this runs from.
export CLAUDE_PROJECT_DIR="$folder/user/project"
# The checkout's plugin folder without symlinks, as qa/prepare.py passes it to
# `--plugin-dir`: the install is keyed on that path, so both must spell it the same.
root="$(cd "$(dirname "$0")/../plugins/autofit" && pwd -P)"
data="${CLAUDE_CONFIG_DIR:-$HOME/.claude}/plugins/data/autofit-inline"
. "$root/hooks/install.sh"
autofit="${AUTOFIT:-$venv/bin/autofit}"

case " $* " in
*" -s "* | *" --session "* | " sessions "* | " start "*) exec "$autofit" "$@" ;;
esac
# The newest session, when the arguments name none.
newest=$(ls -t "$AUTOFIT_SESSION_ROOT" 2>/dev/null | head -1)
[ -n "$newest" ] || { echo "no session under $AUTOFIT_SESSION_ROOT" >&2; exit 1; }
command="$1"
shift
exec "$autofit" "$command" -s "$newest" "$@"
