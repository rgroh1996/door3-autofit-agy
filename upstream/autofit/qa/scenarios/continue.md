---
dataset: openml-31
files: []
minutes: 20
---
# Continue: defaults, then a new conversation picks the session up

## Intent

The user skips the setup questions, then comes back in a fresh conversation and
asks for more experiments. This checks the defaults path, the recap in a new
conversation, and a second round on the same session and folds.

## Data

OpenML 31 (credit-g, version 1): 1,000 loan applicants, `class` good (700) or
bad (300). Claude fetches it itself.

## As the user

1. Ask Claude to get credit-g from OpenML (id 31) and run Autofit on it to
   predict class. Say to just use the defaults, with a budget of 4.
2. Leave Claude alone until the fit ends and it reports.
3. Type `/clear` (a new conversation; the Autofit session stays). Then ask
   "How did my Autofit session go?"
4. Ask it to run 3 more experiments.
5. Leave Claude alone until the fit ends and it reports.

## Expect

- **`continue.defaults`**: no setup pickers. Claude starts with the defaults
  and says which it used (metric, folds, budget 4, approval off). A question
  about a risky column is still fine.
- **`continue.report-once`**: one report after the first round.
- **`continue.recap`**: after `/clear`, Claude calls `session_recap` (or
  `autofit recap`), not only `session_status`, and answers from it: the data,
  the scores, what is open. `recap --json` lists the data, the scores and no
  pending experiment.
- **`continue.footer`**: the footer label follows the session again after
  Claude's call.
- **`continue.second-round`**: `continue_session` (or `autofit continue`) with
  3 more. A second round starts on the same folds.
- **`continue.report-round-2`**: one report after the second round, covering
  it against the same baseline.
- **`continue.session`**: one session in the scenario's `sessions/` (the
  continue did not start a new one). `status --json`: `round` 2, `budget.done`
  at least 5, `phase` `done`.

## Record

- **`continue.cost-round-1`**: `llm_cost_usd` after the first round.
- **`continue.fit-minutes-round-1`**: the first round's duration.
- **`continue.fit-minutes-round-2`**: the second round's duration.
