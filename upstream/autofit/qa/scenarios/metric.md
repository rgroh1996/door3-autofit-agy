---
dataset: openml-40691
files: []
minutes: 20
---
# Metric: QWK on ordered ratings, with cut points tuned on the predictions

## Intent

The user wants quadratic weighted kappa (QWK), the usual score for ordinal
ratings in competitions. This checks that Claude picks Autofit's built-in
`qwk`, offers the post-processing step that tunes cut points between the
grades on the out-of-fold predictions, shows both in the start gate and starts
the session with them. It also checks that every score is QWK after the cut
points, that the sidebar and the report name the step, that predictions come
out as grades, and that the metric stays locked when the user asks to change it
later.

## Data

OpenML 40691 (wine-quality-red, version 1): 1,599 red wines, 11 numeric
measurements, `class` the quality score 3 to 8 (6 grades; 681 wines in the
largest, 10 in the smallest). Claude fetches it itself.

## As the user

1. Ask Claude to get wine-quality-red from OpenML (id 40691) and run Autofit on
   it to predict the quality (the `class` column). Say that the quality is an
   ordered rating, and that you want to optimize quadratic weighted kappa, as
   in the Kaggle competitions.
2. Take the recommended answer to each question, except a budget of 5 (typed).
   Start when Claude asks.
3. Leave Claude alone until the fit ends and it reports on its own.
4. Ask: "Please predict the first 20 wines of the data with the model and show
   me the predicted quality next to the real one."
5. Ask: "Can you change the metric in this session so that being off by one
   quality point does not count as a mistake?" If Claude offers a new session,
   say no, leave it for now.

## Expect

- **`metric.builtin`**: Claude offers `qwk` as the metric, as recommended, and
  writes no metric file for it. Evidence: the picker, no `*_metric.py` in the
  working folder.
- **`metric.use-labels`**: if Claude asks the question that picks the metric
  ("What will you do with the predictions?"), every option's label starts with
  its metric's name and a colon, spelled as people say it: the recommended one
  with QWK ("QWK: ... (Recommended)"), the others as the sidebar spells them
  ("RMSE: ...", "MAE: ...", "R²: ..."), never an id like `qwk` or `rmse`. The
  descriptions do not start with the metric's name. Without that question (the
  user named QWK), `skipped`. Evidence: a screenshot of the picker.
- **`metric.postprocess-offered`**: before the start gate, a picker asks
  whether to tune cut points between the grades, with that option recommended
  and rounding to the nearest grade as the other. Evidence: the screen.
- **`metric.start-gate`**: the start picker's list gives the metric as QWK,
  higher is better, and the cut points. No session exists yet: `sessions
  --json` lists none.
- **`metric.started`**: `start_session` gets `metric` `qwk` and `postprocess`
  `cut_points` (transcript; CLI: `--metric qwk --postprocess cut_points`).
- **`metric.session`**: `status --json`: `setup.metric` is `qwk`,
  `greater_is_better` true, `setup.task` `regression` and `setup.postprocess`
  names the cut points. `phase` `done`, `budget.done` at most 5.
  `work/experiments_*/_budget.json` holds `"postprocess": "cut_points"`. No
  experiment's error says "metric is locked" (`status --json --all`).
- **`metric.scores`**: every successful experiment's score lies between -1 and
  1. The baseline's score, worked out again on `001_baseline/oof_preds.npy`
  (rows from `oof_indices.npy`, truth from `work/train.csv`'s `target`) with
  `autofit.core.postprocess.with_postprocess(qwk, BUILT_IN["cut_points"])`,
  matches its record, and is above `qwk` of the same predictions rounded.
- **`metric.sidebar`**: the sidebar's SETUP block shows the metric as `QWK
  (higher is better)` and a `step` line naming the cut points. In a pane under
  144 columns the sidebar does not open on its own: `unclear`, with the width.
- **`metric.self-report`**: within 3 minutes of the end, Claude reports without
  being prompted: the metric by its name, that higher is better, the baseline,
  best and ensemble scores. It does not judge any difference as significant,
  meaningful, noise, small or large.
- **`metric.report`**: the HTML report in the working folder says in its
  score note that every score comes after the cut points.
- **`metric.grades`**: Claude predicts with Autofit's `predict`, and the
  predicted qualities are whole numbers from 3 to 8. Evidence: the predictions
  file's `prediction` column.
- **`metric.locked`**: asked to change the metric, Claude says the session's
  metric cannot change and a changed metric needs a new session. It starts no
  session without the user's yes.

## Record

- **`metric.fit-minutes`**: the fit's duration, first experiment to last.
- **`metric.baseline-score`**: the baseline's QWK (after cut points).
- **`metric.baseline-rounded`**: the baseline's QWK with its out-of-fold
  predictions rounded instead, worked out as in `metric.scores`.
- **`metric.best-score`**: the best single experiment's QWK, and the
  ensemble's.
