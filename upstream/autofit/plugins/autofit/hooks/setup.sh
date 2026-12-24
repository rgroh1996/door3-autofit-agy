#!/bin/sh
# Autofit's setup for the mod (hooks/register.ts), when it finds this plugin folder
# without its install: right after `/plugin install` and `/reload-plugins`, where no
# session starts and the session-start hook does not run, or at a launch while
# that hook still installs.
#
#   CLAUDE_PLUGIN_ROOT=... CLAUDE_PLUGIN_DATA=... setup.sh [--check]
#
# Runs the session-start setup (hooks/session_start.sh), which waits for a setup
# already installing, and prints `{"ready": true}` once this folder's install is
# there and current, else `{"ready": false}` (its setup log says why). `--check`
# only looks.

root="${CLAUDE_PLUGIN_ROOT:?plugin root}"
data="${CLAUDE_PLUGIN_DATA:?plugin data folder}"
. "$(dirname "$0")/install.sh"

# Whether the install is current with no setup at it. A setup beside this one
# that looked just before the install was done can take the marker a moment
# after, find the install current and let it go: its marker is no install, so
# after a setup run it is waited out (up to 5 s), the install looked at again
# each time. One that comes once this has answered changes nothing.
ready() {
    waited=0
    while ! outdated; do
        installing || return 0
        [ "$1" != --check ] && [ "$waited" -lt 50 ] || return 1
        sleep 0.1
        waited=$((waited + 1))
    done
    return 1
}

if [ "${1:-}" != --check ]; then
    AUTOFIT_SETUP_BY=mod sh "$(dirname "$0")/session_start.sh" </dev/null >/dev/null
fi
if ready "${1:-}"; then echo '{"ready": true}'; else echo '{"ready": false}'; fi
