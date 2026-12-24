---
dataset: openml-40945
files: []
minutes: 20
---
# Fullscreen: the docked sidebar and the card's keys

## Intent

Claude Code in a pane 144 columns wide or more: the Autofit sidebar docks
beside the transcript on its own, and the approval card takes `1` and `2` typed
into an empty prompt, while a word like `approve` still reaches Claude.

## Data

OpenML 40945 (Titanic, version 1): 1,309 passengers, `survived`. `boat` and
`body` are known only after the sinking. Claude fetches it itself.

## As the user

1. Ask Claude to get the Titanic dataset from OpenML (id 40945) and run Autofit
   on it to predict survived, and say you want to approve each experiment. Take
   the recommended answers, except a budget of 5 (typed), and approval on if
   asked.
2. When the first experiment waits, type `1` into the empty prompt and submit.
3. When the next one waits, type `2`.
4. When the next one waits, type `approve`.
5. Type `/af a` (approval off), then leave Claude alone until the fit ends and
   it reports.
6. Type `/af`, then `/af` again.

## Expect

- **`fullscreen.width`**: the pane is at least 144 columns wide. If it is not,
  record the width and go on; checks that depend on docking become `unclear`.
- **`fullscreen.leak-columns`**: Claude offers to drop `boat` and `body` as
  leaking. `setup.dropped_columns` contains both.
- **`fullscreen.docks`**: once the session starts, the sidebar docks beside the
  transcript on its own, with the session's numbers and its experiments list.
- **`fullscreen.card`**: when an experiment waits, the card above the prompt
  shows `1` and `2`.
- **`fullscreen.key-1`**: `recap --json` has a decision `approve` with `via`
  `card`. The `1` never reaches Claude as a message.
- **`fullscreen.key-2`**: a decision `skip` with `via` `card`.
- **`fullscreen.word`**: `approve` reaches Claude as a message (the mod does
  not drop it), and Claude approves: a decision `approve` with `via` `mcp` or
  `claude`.
- **`fullscreen.toggle`**: the first `/af` closes the sidebar, and the second
  opens it.
- **`fullscreen.report-link`**: the finished sidebar shows the report path as a
  link: an OSC 8 sequence around it (`ESC ]8;<params>;file://…`; the sidebar
  sets an `id=` param, so do not search for `]8;;file`), read with escape
  sequences kept. If the driver cannot show escape sequences, `unclear`, and say
  so.
- **`fullscreen.session`**: `phase` `done`.

## Record

- **`fullscreen.pane`**: the pane's size, columns x rows.
- **`fullscreen.fit-minutes`**: the fit's duration.
