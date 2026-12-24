# Driving the Claude under test with tmux

- **Detect**: `TMUX` is set, or `tmux` is on PATH (it does not have to be
  running).
- **Version**: `tmux -V`.
- **Guide**: `man tmux`. Put the whole run in its own tmux session,
  `autofit-qa-<run id>`, with a window per scenario, so it never touches the
  person's own sessions.

| Verb | How |
| --- | --- |
| Tab size | You set it: `-x <columns> -y 50` below gives each window one pane of the size the scenarios need. Nobody sees a detached session until they attach, so keep one pane per window. |
| Open | First scenario: `tmux new-session -d -s autofit-qa-<run id> -n qa-<scenario> -x <columns> -y 50 -P -F '#{pane_id}' "<launch>"`. Each later one: `tmux new-window -d -t autofit-qa-<run id>: -n qa-<scenario> -P -F '#{pane_id}' "<launch>"`. Then `tmux set-option -p -t <pane> remain-on-exit on`, so the pane stays if the Claude under test exits. `<launch>` is the scenario's `launch` from `run.json`. |
| Size | `tmux resize-window -t <pane> -x <columns> -y 50`. Check with `tmux display-message -p -t <pane> '#{pane_width}x#{pane_height}'`. Once someone attaches, their terminal can shrink the window. |
| Alive | `tmux display-message -p -t <pane> '#{pane_dead}'` (1 once the Claude under test has exited). |
| Close | `qa/screen.sh <folder> close` runs `QA_CLOSE` (`tmux kill-pane`). Once no scenario window is left, tmux ends the session `autofit-qa-<run id>` by itself. Tell the person `tmux attach -t autofit-qa-<run id>` to watch. |

The `pane` file for `qa/screen.sh`, with the pane ID filled in:

```sh
QA_TOOL='tmux 3.8'
QA_WHERE='tmux session autofit-qa-<run id>, window qa-smoke, pane %3'
QA_READ='tmux capture-pane -p -J -t %3'
QA_KEYS='tmux send-keys -t %3'
QA_TYPE='tmux send-keys -t %3 -l --'
QA_ENTER=Enter
QA_CLOSE='tmux kill-pane -t %3'
```

Key names: `Enter`, `Up`, `Down`, `Escape`, `Tab`, `BTab` (shift+tab), `Space`,
`BSpace`, `C-c`. `tmux capture-pane -e` keeps colors and escape sequences, and
`-S -200` adds 200 lines of scrollback.

Known gotchas:
- tmux runs the command through a shell, so pass `<launch>` as one argument,
  exactly as `run.json` gives it.
- A tmux server started from a Claude Code session passes that session's
  `CLAUDE*` variables to every pane. The launch script drops them.
