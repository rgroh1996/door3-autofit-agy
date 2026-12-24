#!/bin/sh
# Reads, waits on and types into a Claude under test, with any terminal tool.
#
#   qa/screen.sh <scenario folder> state            # starting, trust, working, blocked or idle
#   qa/screen.sh <scenario folder> settle [secs]    # waits until it stops working (default 300)
#   qa/screen.sh <scenario folder> say "<text>" [secs]   # types, presses Enter, settles
#   qa/screen.sh <scenario folder> keys <key> ...   # one key at a time, checked
#   qa/screen.sh <scenario folder> tail [lines]     # the last lines of the screen (default 20)
#   qa/screen.sh <scenario folder> save <name>      # the screen into screens/<name>.txt
#   qa/screen.sh <scenario folder> close            # closes the pane (QA_CLOSE)
#
# The tool's own commands come from <scenario folder>/pane, a file the driver
# writes once the pane is open (qa/drivers/<tool>.md says what goes in it):
#
#   QA_TOOL='rex 0.1.0-preview.19'                    # the tool and its version
#   QA_READ='rex capture -s S -b B --trim --unwrap'   # prints the screen as text
#   QA_KEYS='rex send-key -s S -b B'                  # presses the keys given to it
#   QA_TYPE='rex send -s S -b B'                      # types its argument, no Enter
#   QA_ENTER='enter'                                  # the tool's name for Enter
#   QA_SAY='...'                                      # or: types its argument and presses Enter
#   QA_CLOSE='rex block close -s S B'                   # closes the pane
#
# The state is read off the last 40 lines, where Claude Code shows it, in any tool.
# Keys use the tool's own names (Rex `down`, tmux `Down`). A key sent while a
# picker is still drawing can be lost: `keys` waits up to 5 s for the screen to
# change after each key, sends it once more if it did not, and fails if it still
# did not.
set -eu

folder="${1:?scenario folder}"
command="${2:?command}"
shift 2
[ -f "$folder/pane" ] || { echo "no $folder/pane: open the pane and write it first" >&2; exit 2; }
QA_ENTER=enter
QA_SAY=""
QA_TYPE=""
QA_CLOSE=""
# shellcheck disable=SC1091
. "$folder/pane"

# The screen as text; exits when the tool cannot read the pane.
screen() { eval "$QA_READ" || { echo "cannot read the pane: $QA_READ" >&2; exit 1; }; }

state() {
    s="$(screen)"
    s="$(printf "%s\n" "$s" | tail -n 40)"
    case "$s" in
    *"trust this folder"*) echo trust ;;
    *"esc to interrupt"*) echo working ;;
    *"Do you want to proceed"* | *"Do you want to allow"* | *"Do you want to make this edit"*) echo blocked ;;
    *"Enter to select"* | *"to navigate"* | *"Submit answers"*) echo blocked ;;
    *[![:space:]]*) echo idle ;;
    *) echo starting ;;
    esac
}

# Up to 15 s for work to start, then until 3 reads a second apart show no work.
settle() {
    timeout="${1:-300}"
    i=0
    while [ $i -lt 15 ]; do
        now="$(state)"
        [ "$now" = working ] && break
        sleep 1
        i=$((i + 1))
    done
    start=$(date +%s)
    calm=0
    while [ $(($(date +%s) - start)) -lt "$timeout" ]; do
        now="$(state)"
        if [ "$now" = working ]; then calm=0; else calm=$((calm + 1)); fi
        [ $calm -ge 3 ] && break
        sleep 1
    done
    state
}

key() {
    before="$(screen)"
    for attempt in 1 2; do
        eval "$QA_KEYS \"\$1\""
        i=0
        while [ $i -lt 25 ]; do
            sleep 0.2
            after="$(screen)"
            [ "$after" != "$before" ] && return 0
            i=$((i + 1))
        done
    done
    echo "the screen did not change after the key $1" >&2
    return 1
}

case "$command" in
state) state ;;
settle) settle "${1:-300}" ;;
say)
    text="${1:?text}"
    if [ -n "$QA_SAY" ]; then
        eval "$QA_SAY \"\$text\""
    else
        eval "$QA_TYPE \"\$text\""
        sleep 0.5
        eval "$QA_KEYS \"\$QA_ENTER\""
    fi
    settle "${2:-300}"
    ;;
keys) for k in "$@"; do key "$k"; done ;;
tail)
    s="$(screen)"
    printf "%s\n" "$s" | tail -n "${1:-20}"
    ;;
save)
    mkdir -p "$folder/screens"
    s="$(screen)"
    printf "%s\n" "$s" >"$folder/screens/${1:?name}.txt"
    echo "$folder/screens/$1.txt"
    ;;
close)
    [ -n "$QA_CLOSE" ] || { echo "no QA_CLOSE in $folder/pane" >&2; exit 2; }
    eval "$QA_CLOSE"
    ;;
*) echo "unknown command $command" >&2; exit 2 ;;
esac
