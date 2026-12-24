# Driving the Claude under test with Herdr

- **Detect**: `HERDR_ENV=1`.
- **Version**: `herdr --version`.
- **Guide**: `herdr --skill` (or the `herdr` skill), and `herdr <command> --help`.
  Herdr recognizes Claude Code in a pane and reports its state (`idle`, `working`,
  `blocked`, `done`, `unknown`). `herdr agent wait` can replace
  `qa/screen.sh settle`.

| Verb | How |
| --- | --- |
| Tab size | `herdr pane get <pane>` on a pane that is alone in its tab. |
| Open | A tab per scenario, without focus: `herdr tab create --workspace "$HERDR_WORKSPACE_ID" --label "qa-<scenario>" --no-focus` (the pane is `.result.root_pane.pane_id`), then `herdr pane run <pane> "<launch>"`, where `<launch>` is the scenario's `launch` from `run.json`. Once Herdr detects Claude Code there (`herdr agent list`), name it: `herdr agent rename <agent> qa-<scenario>`. |
| Size | A tab gets the window's full width. Check it with `herdr pane get <pane>`. Several panes per tab have not been tried with Herdr: `herdr pane --help` may have a split. Without one, open a tab per scenario. |
| Wait | `herdr agent wait qa-<scenario> --timeout 300000`. Just after you answer a picker, the agent can still read as `blocked` for a moment, so confirm the state changed before trusting an early return. |
| Close | `qa/screen.sh <folder> close` runs `QA_CLOSE`. |

The `pane` file for `qa/screen.sh`:

```sh
QA_TOOL='herdr <version>'
QA_WHERE='tab qa-smoke, pane <pane>'
QA_READ='herdr agent read qa-smoke --source visible --lines 80'
QA_KEYS='herdr agent send-keys qa-smoke'
QA_SAY='herdr pane run <pane>'     # types its argument and presses Enter
QA_CLOSE='herdr tab close <tab>'
```

Known gotchas:
- `herdr agent prompt` refuses (`agent_blocked`) while a picker or permission
  prompt is open: answer that with keys first.
- `done` means `idle` after background work in a tab nobody has looked at. Both
  mean ready.
- This note was written from Herdr's guide. It has not been tried with the
  launch script or `qa/screen.sh` yet: record anything that differs.
