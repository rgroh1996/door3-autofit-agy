#!/bin/sh
# Runs the plugin's UI tests (tests/mod) with Claude Code's own runner.
#
#   sh tests/mod/run.sh      # from anywhere in the checkout
#
# `claude plugin test` runs only the tests inside the plugin folder it is given,
# and loads nothing from outside it, while these tests stay outside
# plugins/autofit so they never ship. So this copies the plugin's hooks and the
# tests into a temporary folder named like the plugin, with the tests' imports
# of `../../plugins/autofit/hooks/...` pointed at the copy, and runs them there.
set -eu

repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
plugin="$work/autofit"
mkdir -p "$plugin/tests/mod"
cp -R "$repo/plugins/autofit/hooks" "$plugin/"
for test in "$repo"/tests/mod/*.test.ts; do
    sed 's#\.\./\.\./plugins/autofit/hooks/#../../hooks/#' "$test" >"$plugin/tests/mod/$(basename "$test")"
done
claude plugin test "$plugin"
