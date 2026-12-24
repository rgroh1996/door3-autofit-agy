# Driving the Claude under test with Rex

- **Detect**: `REX_SESSION` is set (Rex sets it in each of its panes).
- **Version**: `rex version | head -1`.
- **Guide**: `rex skill show` (or the `rex` skill), and `rex <command> --help`. In
  the CLI a tab is a *window* and a pane is a *block*. Pass `-s "$REX_SESSION"` to
  every command.

With Rex, open the panes **minimized in your own tab** by default (the section
below). Use tabs (the **Open** row) only when the person asks for them.

| Verb | How |
| --- | --- |
| Tab size | Your own block's size, when it is alone in its tab: `rex do -s "$REX_SESSION" -b "$REX_BLOCK" com.superlogical.terminal.size`, with `owner` a client (the Rex app lays it out). Every tab in the app window has that size. If your block shares its tab, read a block that is alone in a tab the person has looked at, or ask the person. |
| Open | The first pane of a tab: `rex window new -s "$REX_SESSION" qa-<names> --keep-open --focus=false --json -- <launch>`, where `<names>` are the tab's scenarios joined by `+` and `<launch>` is the scenario's `launch` from `run.json`. The block is `.block_ids[0]`, the tab `.window_id`. Label the block: `rex block rename -s "$REX_SESSION" <block> qa-<scenario>`. Each further pane of the tab: `rex split -s "$REX_SESSION" -b <anchor> --split=<right or below> --label qa-<scenario> --keep-open --focus=false --json -- <launch>`; the new block is `.block_ids[0]`. For 2 down, split the first block `below`. For 2 across, split the first `right`. For 2 by 2, split the first `right`, then the first `below`, then the second `below`; with only 3 scenarios in the tab, leave out the last split. If the person asks for a pane beside them instead: `rex split -s "$REX_SESSION" -b "$REX_BLOCK" --split=right --keep-open --focus=false --json -- <launch>`, then zoom it (`rex zoom -s "$REX_SESSION" <block> --on`) so it gets the tab's width, and unzoom it (`--off`) at the end. Right after the zoom its size can still show the old width: read it again a few seconds later, or once the first screen has drawn. |
| Size | `rex do -s "$REX_SESSION" -b <block> com.superlogical.terminal.size`. A tab the app has not shown yet stays 80x24, with `owner` null, so right after opening each block give it its share of the tab: `rex block call -s "$REX_SESSION" -b <block> resize '{"columns": (W - (across - 1)) // across, "rows": (H - (down - 1)) // down}'`, which leaves a cell for each divider. This works only while `owner` is null. Once the person looks at the tab, the app owns it and lays it out to about the same size. |
| Mute | Only a tab that the QA opened, and never with minimized panes, which live in the person's own tab. Once opened, so its panes play no activity sounds: `rex -C <app client> do client.tab.mute muted=true window_id=<tab>`, where `<app client>` is the `client_id` in `rex client ls --json` whose `info.kind` is `app`. The app takes it only with Remote Control on (Rex Settings, Rex Server). Otherwise it answers "Rex.app is not accepting actions": tell the person once, and go on unmuted. |
| Alive | `rex block call -s "$REX_SESSION" -b <block> process` (running, and `last_exit`). |
| Close | `qa/screen.sh <folder> close` runs `QA_CLOSE` (`rex block close`). Closing the last block of a tab, or of a floating layer, closes it too. |

## Minimized in your tab

Each scenario gets its own floating layer in your tab, covering the whole tab,
minimized right after it is created. It runs at the full tab size, so no grid is
needed, and the person restores it from the Rex app to watch.

1. Your tab is `.block.window_id` of `rex block inspect -s "$REX_SESSION" "$REX_BLOCK" --json`,
   and its size W x H is the **Tab size** row.
2. Create the layer. The size must be given here: a minimized block stays at
   80x24 otherwise, and the app owns it, so `resize` does nothing.

   ```sh
   jq -n --arg s "$REX_SESSION" --arg w "<tab>" --arg name "qa-<scenario>" \
       --arg launch "<launch>" --argjson c W --argjson r H \
       '{session_id: $s, window_id: $w, bounds: [0, 0, 1, 1], focus: false,
         layout: {block: {flavor: "com.superlogical.terminal.shell", label: $name,
           options: {command: ["sh", "-c", $launch], exit: {on_completion: false},
                     size: {columns: $c, rows: $r}}}}}' |
       rex api call -s "$REX_SESSION" session.new_layer -
   ```

   The result has `layer_id` and the block in `block_ids[0]`.
3. Minimize it at once (it shows over your tab until then):
   `rex api call -s "$REX_SESSION" session.set_layer_state '{"layer_id": "<layer>", "state": "minimized"}'`.
4. In the `pane` file, `QA_WHERE` names the layer, e.g. `'minimized in your tab, layer:… block:…'`.
   Reading, typing and closing work as for any block. To show one to the
   person: `session.set_layer_state` with `"state": "normal", "focus": true`.

Do not use **Mute** here: it mutes the whole tab, the person's own pane too.

The `pane` file for `qa/screen.sh`, with the IDs filled in:

```sh
QA_TOOL='rex 0.1.0-preview.19'
QA_WHERE='tab qa-smoke+leakage, top, window:… block:…'
QA_READ='rex capture -s session:… -b block:… --trim --unwrap'
QA_KEYS='rex send-key -s session:… -b block:…'
QA_TYPE='rex send -s session:… -b block:…'
QA_ENTER=enter
QA_CLOSE='rex block close -s session:… block:…'
```

Key names: `enter`, `up`, `down`, `esc`, `tab`, `shift+tab`, `space`,
`backspace`, `ctrl+c`.

Known gotchas:
- Claude Code redraws the whole screen in its fullscreen layout, so a capture
  holds only what is visible now, with no scrollback. Save the screen at each
  step that has a check. After `/exit` the screen is cleared down to the
  resume line, which is why the Claude under test stays open at the end.
- Escape sequences: `--format=vt` keeps them, and `--format=html` keeps colors
  (a dimmed button shows there). OSC 8 links survive both (`ESC ]8;id=…;file://…`
  and `<a href="file://…">`), as of rex 0.1.0-preview.19.
