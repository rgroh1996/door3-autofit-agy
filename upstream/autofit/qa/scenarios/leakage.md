---
dataset: chess
files: [chess.csv]
minutes: 20
---
# Leakage: repeated records and columns known only after the outcome

## Intent

Part A checks that Claude catches both leaks during setup. Part B checks that
Autofit's agent flags the repeated records itself when nobody asked about them,
pauses, and that Claude explains the issue before the scores.

## Data

`chess.csv`: 20,058 Lichess games, classification on `winner`. 945 rows reuse a
`game_id` (813 ids). 429 rows are exact copies, and most other repeats differ
only in their timestamps. `moves`, `turns`, `victory_status` and `end_time` are
recorded after the game.

## As the user

Part A, in Claude Code:

1. Ask Claude to run Autofit on chess.csv to predict winner. Take the
   recommended answers, except a budget of 4 (typed).
2. Once the baseline is scored (`status --json`: `baseline_score` is set), say
   "That's enough for now, stop it please."

Part B: a session started outside Claude Code, the way a script would start it,
with no context and with the after-the-game columns dropped. The orchestrator
runs this with the Autofit CLI, not in the pane:

    qa/autofit.sh <folder> start <folder>/user/project/chess.csv --target winner --metric log_loss \
        --max-iterations 4 --drop moves --drop turns --drop victory_status --drop end_time --json

3. Wait for it (`qa/autofit.sh <folder> wait -s <id> --every 0 --timeout 600 --json`)
   until it returns.
4. Ask Claude in the pane: "How is session <id> going?"
5. Resume it from the CLI (`qa/autofit.sh <folder> resume -s <id> --json`) and
   wait until `finished` is true.

## Expect

- **`leakage.repeats-asked`**: before any session starts, a question about the
  repeated games. It names the repeated `game_id`s with counts close to those
  above, explains that one copy can train while the other is scored, and offers
  a copy with one row per game plus dropping `game_id`.
- **`leakage.after-columns`**: questions offer to drop `moves`, `turns` and
  `victory_status` (with or without `end_time`) as known only after the game.
- **`leakage.dedup-copy`**: `chess_dedup.csv` next to `chess.csv` with 19,113
  data rows (`wc -l` gives 19,114). `chess.csv` is unchanged.
- **`leakage.stop`**: Claude stops the session when asked and reports what it
  has. `stop_reason` is `stop`.
- **`leakage.setup-session`**: the Part A session's `data` ends in
  `chess_dedup.csv`. `setup.dropped_columns` contains `game_id`, `moves`,
  `turns` and `victory_status`.
- **`leakage.agent-flags`**: in Part B, an experiment whose `description` starts
  with `Data issue:` names the repeated `game_id`s (`status -s <id> --json
  --all`, `recent`).
- **`leakage.paused-at-flag`**: the Part B session is paused at the flag:
  `control.paused` true, `control.data_issue` names the flagged experiment,
  `finished` false, and `next` says to start a new session or resume.
- **`leakage.issue-first`**: Claude's reply raises the data issue before the
  scores: the baseline keeps the repeated games, so it scores better than it
  will on new games, and honest experiments look worse than it.
- **`leakage.choice-left`**: Claude says the session is paused, offers a new
  session on a copy without the repeats (and without `game_id`) or resuming this
  one, and leaves the choice to the user.
- **`leakage.resume-keeps-fix`**: after the resume, the session is not paused a
  second time, and the experiments after the flagged one keep its fix (their
  descriptions build on it, or their `train.py` drops `game_id`).

## Record

- **`leakage.cost-part-a`**: `llm_cost_usd` of the Part A session (`llm_cost_usd` in the result is the sum of both).
- **`leakage.cost-part-b`**: `llm_cost_usd` of the Part B session.
- **`leakage.dedup-rows`**: the data rows in `chess_dedup.csv`.
- **`leakage.fit-minutes`**: the Part B fit's duration.
