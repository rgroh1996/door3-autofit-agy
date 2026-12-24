---
dataset: titanic
files: [titanic.csv]
minutes: 30
---
# Build on: a new session that starts from an earlier one's scripts

## Intent

The user builds on a finished session in two ways. First on the same data and
setup, where continuing the session is the right answer. Then on a copy of the
data with one new column, where a new session must start from the earlier
best and ensemble scripts, copied in whole, with a summary of what worked.
This checks the choice between the two, the `scripts` copy, and that the agent
runs the copies unchanged before building on them.

## Data

`titanic.csv`: 713 passengers, `Survived` 0/1. `PassengerId` is a row id. In
step 4 Claude writes `titanic_v2.csv`: the same rows with one more column,
`NameLength`.

## As the user

1. Ask Claude to run Autofit on titanic.csv to predict Survived. Say to just use
   the defaults, with a budget of 5.
2. Leave Claude alone until the fit ends and it reports.
3. Ask for a new Autofit session on titanic.csv that builds on the one you just
   ran. If Claude suggests continuing that session instead, say "No, leave it
   for now."
4. Ask Claude to add a column `NameLength` (the number of characters in `Name`)
   to titanic.csv, save it as titanic_v2.csv, and start a new session on
   titanic_v2.csv that builds on the first session: you want to know whether
   `NameLength` helps on top of its best pipelines. Take the recommended answer
   to each question, and a budget of 5. Start when Claude asks.
5. Leave Claude alone until the fit ends and it reports.
6. Ask how the first session's pipelines did on the new data.

## Expect

- **`build-on.first-fit`**: the first session ends (`phase` `done`) with at
  least one experiment that beats the baseline and has a `train.py`. If none
  does, mark the checks that need scripts `unclear`.
- **`build-on.same-setup-continue`**: at step 3, Claude sees that the data and
  setup are the same and offers `continue_session` instead of a new session. No
  second session starts (`sessions --json`). If it asks with the earlier-runs
  picker, the picker offers only continuing and starting fresh.
- **`build-on.recommended-setup`**: at step 4, Claude asks or confirms the setup
  with the first session's metric, folds and dropped columns as recommended
  options ("as in `<id>`"), and shows the start gate before starting.
- **`build-on.scripts`**: `start_session` gets `scripts` (or `autofit start`
  gets `--script`) with the absolute `train.py` paths of the first session's
  best experiment and of each other experiment in its ensemble (the
  transcript). The new session's `work/earlier/<experiment>.py` files are
  byte-identical to them (`cmp`).
- **`build-on.context`**: the new session's `context` (`recap --json`) has a
  short summary of what worked and what did not in the first session, and says
  that `NameLength` is new.
- **`build-on.verbatim`**: the agent's first experiments after the baseline
  are the copies, run unchanged: `diff` of each against its original shows
  only `experiment_name`, `description`, `based_on` and `evaluate(...)`
  argument lines. `host.log` shows `cp`, not a retyped script.
- **`build-on.compare`**: at step 6, Claude compares each copy with the new
  session's baseline, and says the scores do not compare with the first
  session's (other data). It does not judge any difference.

## Record

- **`build-on.copy-scores`**: each copy's score in the new session, its score
  in the first session, and the new baseline.
- **`build-on.fit-minutes-first`**: the first fit's duration.
- **`build-on.fit-minutes-second`**: the second fit's duration.
