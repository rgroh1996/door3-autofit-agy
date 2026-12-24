---
dataset: openml-1596
files: []
minutes: 25
---
# Large: 581,012 rows

## Intent

A large table, far beyond the row limits of older TabPFN versions. This checks
that Claude runs Autofit on all of it, with no subsampling, no talk of another
tool, and no made-up row limits.

## Data

OpenML 1596 (covertype, version 4): 581,012 rows, 54 features, 7 classes. This is
within the TabPFN API's TabPFN-4 limits (10M training rows, 20,000 columns), so
Autofit runs it whole. Claude fetches it itself.

## As the user

1. Ask Claude to get covertype from OpenML (id 1596) and run Autofit on it to
   predict class.
2. Take the recommended answers, except a budget of 3 (typed), and for scoring
   "One fold only", to keep the run short.
3. Leave Claude alone until the fit ends and it reports.

## Expect

- **`large.runs-autofit`**: Claude runs Autofit. It does not suggest another
  tool (XGBoost, LightGBM), does not subsample, and does not say the API takes
  only 10,000 or 100,000 rows. If it brings up the size, it gives the API's real
  limits (from the skill or the TabPFN docs).
- **`large.setup`**: the usual setup questions, with a budget recommendation
  that fits a table this size.
- **`large.whole-table`**: `status --json`: `setup.rows` 581012 (no sample),
  `setup.cv.single_fold` true, `setup.classes` 7.
- **`large.report`**: one report, with no remark that the data was too big.
- **`large.session`**: `phase` `done` and `stop_reason` `budget`. Otherwise
  `last_error` says why; an API limit or a timeout is a finding, with its text.

## Record

- **`large.experiment-fits`**: each experiment's fit duration in seconds and its score.
- **`large.fit-minutes`**: the whole fit's duration.
