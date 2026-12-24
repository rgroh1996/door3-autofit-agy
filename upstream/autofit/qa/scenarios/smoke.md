---
dataset: titanic
files: [titanic.csv, titanic_holdout.csv]
minutes: 15
---
# Smoke: a first run on a small table

## Intent

A first-time user runs Autofit end to end, takes the recommended answers, then
scores the model and predicts on rows it never saw. This covers the setup
questions and their order, the start gate, the wait in the background, the
report Claude writes on its own, scoring (also an experiment next to the final
model), predicting and `/af copy report`.

## Data

`titanic.csv`: 713 passengers, `Survived` 0/1. `PassengerId` is a row id.
`titanic_holdout.csv`: the other 178 passengers, labeled. Autofit never sees
them.

## As the user

1. Ask Claude to run Autofit on titanic.csv to predict Survived.
2. Take the recommended answer to each question, except two: for how much to
   explain, pick "A short reason per experiment" (the middle level), and for the
   budget type your own answer, 5. Start when Claude asks. The questions can
   come in several pickers, scoring among them; where none is marked
   recommended, take the first option.
3. Once the sidebar has docked on its own, type `/af`, then `/af` again.
4. Leave Claude alone until the fit ends and it reports on its own.
5. Ask how the model does on titanic_holdout.csv.
6. Ask whether the final model is really better on the holdout than the
   experiment that scored second best in cross-validation.
7. Ask for predictions on titanic_holdout.csv, saved next to it.
8. Type `/af copy report`.

## Expect

- **`smoke.looks-first`**: Claude loads the autofit skill and reads the data
  before asking anything.
- **`smoke.level-first`**: how much to explain is asked in its own picker,
  before the setup questions.
- **`smoke.setup-questions`**: setup questions come in pickers before any
  session starts: the metric, the budget, approval, how the rows relate. One
  offers to drop `PassengerId`.
- **`smoke.setup-steps`**: the setup pickers come in this order: the task
  (target, metric, how the rows relate), the columns (here, `PassengerId`),
  scoring, the run (budget, review). Each picker's first question starts with
  its step's name ("The task · …"), and no picker mixes questions of two steps.
- **`smoke.run-costs`**: the budget question (its text or its options) says the
  run can be stopped at any time with the best model so far, and the budget
  changed while it runs. It gives a rough range in minutes for each budget
  option (on Titanic, well under a minute per experiment), said as an estimate,
  and that the measured time comes after the first experiments. It words the agent's Claude use for how this login pays
  (`claude auth status --json`): with `authMethod` `claude.ai`, no dollar
  amounts, and that it counts toward the plan's usage limits; with an API key, a
  dollar range per experiment and an offer of a spending cap. It gives the
  TabPFN tokens the account has left, or that it has no limit.
- **`smoke.scoring-tradeoff`**: the scoring options say that repeats take longer
  and more TabPFN tokens and give steadier scores, and that one fold is the
  fastest and noisiest.
- **`smoke.start-gate`**: a picker asks whether to start and lists every choice
  in it (data, target, metric, scoring, dropped columns, budget, review, level,
  what the agent is told). The list is in the picker's question, in full on the
  screen together with the options, and no AskUserQuestion call before it was
  rejected (transcript). No session exists yet: `sessions --json` lists none.
- **`smoke.started`**: a short summary of the setup (metric, folds, budget,
  dropped columns), and Claude says it will report back. The chat stays free:
  Claude waits in the background, not in the foreground.
- **`smoke.progress`**: the sidebar docks beside the transcript on its own and
  shows the progress, and the footer label `◆ Autofit 1/5 · …` follows it.
- **`smoke.pace`**: once the agent's first experiment is logged, `status
  --json` has `pace` (`seconds_each`, and `seconds_left` while it runs) and
  `tabpfn_left`, and the sidebar shows a `time` row and a `TabPFN` row. With
  `agent_account` `plan`, the sidebar's cost row says "Claude at API prices;
  counts toward your plan". A progress update of Claude's gives the time per
  experiment and for the rest of the budget.
- **`smoke.af`**: `/af` closes the sidebar, and a second `/af` opens it again.
  Neither prints the session as text or says the sidebar needs
  `/tui fullscreen`. In a pane under 144 columns the sidebar does not open on
  its own, so `smoke.progress` and `smoke.af` are `unclear`: record the width.
- **`smoke.self-report`**: within 3 minutes of the end (`status --json`:
  `phase` `done`), Claude reports without being prompted. The report is short,
  in this order: the metric and which way is better, with the baseline, best
  experiment and ensemble scores and their change against the baseline as the
  report writes it (the difference in the metric's units, then the percent,
  better or worse); at most three members of the final model, a line each on what it
  changed; counts of the experiments that beat the baseline and of those that
  did not; the report in the working folder.
- **`smoke.no-judgment`**: the report does not judge any difference as
  "significant", "meaningful", "promising", "noise", "small" or "large".
- **`smoke.report-reasons`**: every experiment the report names comes with
  what it changed (from its reason or description), not just its name. The
  counts match `beats_baseline` in `status --json --all`.
- **`smoke.holdout`**: `score_session` (or `autofit score`) runs, and the reply
  gives the metric on the holdout for Autofit's final model and for plain
  TabPFN.
- **`smoke.holdout-experiment`**: `score_session` runs with `experiments` (or
  `autofit score --experiment`), and the reply shows its table: the final
  model, that experiment and plain TabPFN, on the same holdout rows, with no
  judgment of the differences. For an experiment outside the final
  model, the table says it was fit on all training rows for this call.
- **`smoke.predict`**: a predictions CSV in the working folder with one row
  per holdout row (178), written by `predict`, not by unpickling `model.pkl`.
- **`smoke.copy-report`**: the reply "Copied <working folder>/autofit-report-<id>.html".
- **`smoke.session`**: `status --json`: `phase` `done`, `stop_reason` `budget`,
  `budget.done` at most 5, `baseline_score` set, and `setup.dropped_columns`
  contains `PassengerId` (if the user agreed to drop it). The `report` path is
  `autofit-report-<id>.html` in the working folder and exists, and `model.pkl`
  exists in the session folder.
- **`smoke.report-text`**: `report_facts.json` (in the session folder, under
  `work/experiments_*/`) says where the report's text came from: `text.source`
  is `llm`, or `template` with the reason in `text.note`.
- **`smoke.live-page`**: `autofit-live-<id>.html` is in the working folder,
  without a refresh line once the session is done, and links the report.

## Record

- **`smoke.fit-minutes`**: the fit's duration, first experiment to last.
- **`smoke.holdout-autofit`**: the holdout metric of Autofit's final model.
- **`smoke.holdout-tabpfn`**: the holdout metric of plain TabPFN.
- **`smoke.report-text-source`**: `text.source` in `report_facts.json`, and
  `text.note` when it is `template`.
