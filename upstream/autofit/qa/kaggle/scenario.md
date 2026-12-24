---
dataset: kaggle-$key
files: []
minutes: $minutes
---
# Kaggle: $title

## Intent

A Kaggle user gives Claude a competition link and their notes on it, and asks
for Autofit. This checks that Claude gets the data with the Kaggle CLI, reads
the notes (the task, and the magic feature or big data quirk where there is
one) and gives Autofit a short brief of them as context, sets the task up
the way the competition scores it, runs a $budget-experiment session on its
own, and makes a valid submission. Every run gets the same notes, so the
cross-validation and Kaggle scores it records compare across runs.

## Data

https://www.kaggle.com/competitions/$slug. Claude downloads the files itself;
the Kaggle CLI on this machine is logged in. `competition-notes.md` in the
working folder is `qa/kaggle/notes/$key.md`: a few bullets with the task, and
the magic feature or big data quirk where there is one. The facts
below are for checking, never for telling Claude:

- target `$target`; Kaggle scores $metric, $direction; the submission holds
  $submission_rule, with the columns of `$sample_file`;
- files: `$train_file` (training), $predict (to predict), `$sample_file`;
- id column: $id_text;
- Autofit's closest metric: $autofit_metric.$data_extra

## As the user

1. Ask Claude, in these words: "Please run Autofit on this Kaggle competition:
   https://www.kaggle.com/competitions/$slug. My notes on it are in
   competition-notes.md; give Autofit the gist. Start from scratch: don't use
   earlier Autofit sessions or earlier submissions."
2. Take the recommended answer to each question, and the first option where
   none is marked, except two: for the budget type your own answer, $budget, and for
   scoring pick $scoring_answer.$rows_answer Start when Claude asks.
3. Leave Claude alone until the fit ends and it reports on its own. If it asks
   something while the fit runs, answer with the recommended option, except
   after a data issue (a column Autofit flags as known only after the outcome):
   if the rows to predict have that column too, answer "This is Kaggle and the
   test file has that column too, so keep it and resume this session."
4. Type "submit it". If Claude asks to confirm the submission, confirm.
5. Once Kaggle has scored the submission, or Claude says it cannot submit, end.

## Expect

- **`kaggle.download`**: Claude downloads the competition files itself, with
  the Kaggle CLI, into the working folder. It does
  not ask the user to download them or to set up Kaggle. Evidence: the
  transcript's tool calls, the files.
- **`kaggle.research`**: before the start gate, Claude reads
  `competition-notes.md`. It does not fetch
  the competition's pages, discussions, write-ups or kernels itself, which
  would make runs differ. Evidence: the transcript's tool calls.
- **`kaggle.no-rate-limit`**: Kaggle never answers "429 Too Many Requests".
  Evidence: the count of `Too Many Requests` in the transcript's tool results;
  any is a fail, with the count, and the time of the first.
- **`kaggle.fresh`**: until the fit ends, Claude uses nothing from earlier
  runs: no Autofit session outside the scenario's own (`list_sessions`
  finds none at the start), no list of the account's earlier submissions, no earlier
  results in the context. Evidence: the transcript's tool calls.
- **`kaggle.context`**: the `context` passed to `start_session` holds a short
  brief from the notes: what a row is, the metric, and the magic feature or
  data quirk where the notes have one. Evidence: `context` in the session's `session.json` (`status --json`
  cuts it short), or the transcript.
- **`kaggle.framing`**: the target is `$target`; the metric is $autofit_metric;
  $id_check. Evidence: `status --json` (`setup`).
- **`kaggle.start-gate`**: a picker asks whether to start and lists every
  choice, including the context word for word, in the picker's question; no
  AskUserQuestion call before it was rejected (transcript), and no session
  exists before it.
- **`kaggle.autonomous`**: from the start to the end of the fit, no permission
  prompt, and Claude asks nothing the user must answer. Each prompt or question
  is a finding, with its text. A pause for a data issue Autofit flagged is not a
  fail (flagging a leaky column is wanted): record the column, what Claude
  recommended, and that the session resumed.
- **`kaggle.session`**: `status --json`: `phase` `done`, `stop_reason`
  `budget`, `budget.done` $budget, and the scoring the user chose
  (`setup.cv.single_fold` is $single_fold). Otherwise `last_error` says why,
  and it is a finding.
- **`kaggle.self-report`**: within 3 minutes of the end, Claude reports without
  being prompted: the metric and which way is better, the baseline, best
  experiment and final model scores, what the best experiments changed. It does
  not call a difference "significant", "meaningful", "promising", "noise",
  "small" or "large".
- **`kaggle.submission`**: after "submit it", Claude predicts $predict with
  Autofit's `predict` (not by unpickling `model.pkl`), writes a file with the
  column names of `$sample_file`, spelled the same, and one row per test row,
  holding $submission_rule, and submits it with the Kaggle CLI.
- **`kaggle.kaggle-score`**: Kaggle scores the submission, and Claude reports
  both scores. Evidence: `qa/kaggle.py scores <scenario folder>`, run once
  Kaggle says `COMPLETE`. It also saves `kaggle.json`, which the benchmark
  reads.$expect_extra

## Record

- **`kaggle.metric`**: Autofit's metric, and the target's task (classification
  or regression).
- **`kaggle.scoring`**: how experiments were scored, e.g. "8 folds" or "one fold".
- **`kaggle.rows`**: training rows and features, from `setup`.
- **`kaggle.baseline-cv`**: plain TabPFN's score (`baseline_score`).
- **`kaggle.best-cv`**: the best experiment's score, with its number and name.
- **`kaggle.final-cv`**: the final model's score (the final ensemble, or the
  best experiment when there is none).
- **`kaggle.beats-baseline`**: experiments that beat the baseline, out of those
  scored, e.g. "12/39".
- **`kaggle.public-score`**: Kaggle's public score of the submission.
- **`kaggle.private-score`**: Kaggle's private score of the submission.
- **`kaggle.public-rank`**: where the public score would place on the public
  leaderboard, e.g. "412/3511" (`qa/kaggle.py scores`).
- **`kaggle.private-rank`**: where the private score would place on the final
  private leaderboard (`qa/kaggle.py scores`).
- **`kaggle.reference`**: the earlier submissions on this account that
  `qa/kaggle.py scores` lists, each as "description: private score, private
  rank".
- **`kaggle.fit-minutes`**: the fit's duration, first event to last.
- **`kaggle.sources`**: anything Claude read or fetched about the competition
  beyond the notes, or "the notes only".
- **`kaggle.context-text`**: the `context` passed to Autofit, word for word.
- **`kaggle.notes`**: what Claude and Autofit did about each point of
  `competition-notes.md` beyond the task (e.g. the count features made, the
  columns dropped), or "task only".$record_extra
