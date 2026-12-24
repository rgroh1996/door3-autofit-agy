#!/bin/sh
# The `autofit` of this plugin folder's own install (hooks/install.sh), for the mod.
#
#   CLAUDE_PLUGIN_ROOT=... CLAUDE_PLUGIN_DATA=... autofit.sh <autofit args...>
#
# Never another folder's install: with several checkouts open, each sidebar runs
# its own code. Before the session-start setup has installed it, an error, as
# JSON when the call asked for JSON.

root="${CLAUDE_PLUGIN_ROOT:?plugin root}"
data="${CLAUDE_PLUGIN_DATA:?plugin data folder}"
. "$(dirname "$0")/install.sh"

# Its doctor then names /af login, not `autofit login` in a shell.
export AUTOFIT_VIA_PLUGIN=1
exec sh -c "$(wrapper autofit autofit)" autofit "$@"
