#!/bin/sh
# Starts the Autofit MCP server for Claude Code, from the plugin folder's own install.
#
#   mcp_server.sh <plugin root> <plugin data folder>
#
# hooks/session_start.sh installs Autofit for each plugin folder (hooks/install.sh);
# this runs that install directly, without a uv step that could keep Claude Code
# waiting past its connect timeout (30 s). Claude Code starts this alongside the
# session-start setup, so while the setup installs or is about to (the install is
# not the one the setup will make), it waits for it, up to 25 s: a server started
# from an install that is then rebuilt would lose its files while it runs. With no
# install by then it exits with why: an install takes longer than Claude Code waits
# for a server. The mod (hooks/register.ts) holds this server back while it is
# not installed and connects it once the setup has installed it.

root="${1:?plugin root}"
data="${2:?plugin data folder}"
. "$(dirname "$0")/install.sh"
server="$venv/bin/autofit-mcp"

# Its setup checks then name /af login, not `autofit login` in a shell.
export AUTOFIT_VIA_PLUGIN=1

# Where the session-start hook keeps the conversation this Claude Code (the
# server's parent) is in now: `export_feedback` packs that one, not the one the
# server started in, which /clear or a resume leaves behind.
export AUTOFIT_CONVERSATION_FILE="$data/conversations/${CLAUDE_PID:-$PPID}"

waited=0
while { installing || outdated; } && [ "$waited" -lt 250 ]; do
    sleep 0.1
    waited=$((waited + 1))
done
if [ -x "$server" ]; then
    exec "$server"
fi
if [ -f "$install/setup.log" ] && ! installing; then
    echo "Installing Autofit for $root failed: see $install/setup.log" >&2
else
    echo "Autofit is not installed for $root yet: it installs when Claude Code starts or the plugin loads, in about a minute, and its tools connect then" >&2
fi
exit 1
