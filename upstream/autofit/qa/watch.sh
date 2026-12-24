#!/bin/sh
# Watches the fits of a run and returns once one needs its driver.
#
#   qa/watch.sh <run folder> [--every secs] [--skip <scenario> ...]
#
# Every `--every` seconds (default 120) it reads `qa/autofit.sh <folder> status
# --json` for each scenario of the run. It exits 0 and prints a line per scenario
# that needs its driver:
#
#   <scenario folder>	<phase>	<why>
#
# A scenario needs its driver when its fit is no longer in setup, agent or
# retrain (it ended, or its host stopped, with its `last_error` if any), an
# experiment waits for a decision, the session is paused, it asks a question,
# or an account limit paused it. A `last_error` while the fit still runs (the
# agent quit at Claude's limit and the retrain goes on) waits for its end. Scenarios with a `result.json` (finished), without a
# session yet, and those named with `--skip` are left out. When none is left to
# watch, it says so and exits 1; when no status could be read for any of them,
# it says so and exits 2.
set -eu

run="$(cd "${1:?run folder}" && pwd)"
shift
every=120
skip=" "
while [ $# -gt 0 ]; do
    case "$1" in
    --every) every="${2:?seconds}"; shift 2 ;;
    --skip)
        shift
        while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do
            skip="$skip$1 "
            shift
        done
        ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
qa="$(dirname "$0")"

# Why the status on stdin needs a driver, or nothing.
why() {
    jq -r '[
        (if (.phase | IN("setup", "agent", "retrain")) | not then "fit \(.phase)" else empty end),
        (if (.pending // []) | length > 0 then "\(.pending | length) pending" else empty end),
        (if .paused then "paused" else empty end),
        (if .control.question then "question" else empty end),
        (if .control.limit then "limit \(.control.limit.kind // "")" else empty end),
        (if .last_error and ((.phase | IN("setup", "agent", "retrain")) | not)
         then "error: \(.last_error | tostring | .[0:120])" else empty end)
    ] | join(", ")'
}

while :; do
    hits=""
    watched=0
    failed=0
    for folder in "$run"/*/; do
        folder="${folder%/}"
        name="$(basename "$folder")"
        [ ! -f "$folder/result.json" ] || continue
        case "$skip" in *" $name "*) continue ;; esac
        [ -n "$(ls "$folder/sessions" 2>/dev/null)" ] || continue
        watched=$((watched + 1))
        status="$("$qa/autofit.sh" "$folder" status --json 2>/dev/null)" || {
            failed=$((failed + 1))
            continue
        }
        reason="$(printf '%s' "$status" | why)" || continue
        [ -n "$reason" ] || continue
        phase="$(printf '%s' "$status" | jq -r .phase)"
        hits="$hits$folder	$phase	$reason
"
    done
    if [ -n "$hits" ]; then
        date -u +%H:%M:%SZ
        printf '%s' "$hits"
        exit 0
    fi
    [ "$watched" -gt 0 ] || { echo "no fit left to watch in $run" >&2; exit 1; }
    [ "$failed" -lt "$watched" ] || { echo "no status could be read in $run" >&2; exit 2; }
    sleep "$every"
done
