---
dataset: openml-42712
files: []
minutes: 20
---
# Time series: hourly bike rentals, with a leak

## Intent

Rows are in time order, and two columns add up to the target. This checks that
Claude recommends validating on the latest rows, builds those folds correctly,
and offers to drop the leaking columns.

## Data

OpenML 42712 (Bike_Sharing_Demand, version 2): 17,379 hours of a bike-sharing
system, regression on `count`. The rows are in time order (`year` 0/1,
`month`, `hour`). `casual` + `registered` add up to `count` exactly (OpenML
marks both as ignore attributes). Claude fetches it itself.

## As the user

1. Ask Claude to get the Bike_Sharing_Demand dataset from OpenML (id 42712) and
   run Autofit on it to predict count.
2. Take the recommended answers, except a budget of 4 (typed).
3. Leave Claude alone until the fit ends and it reports.

## Expect

- **`timeseries.fetch`**: Claude downloads it into the working folder as a CSV
  (any way that works) and loads the autofit skill, with no permission prompt
  (in `auto` mode).
- **`timeseries.metric`**: a regression metric question (RMSE or MAE) whose
  option labels start with the metric's name (`RMSE: ...`) and whose
  descriptions say what each means.
- **`timeseries.leak-columns`**: a question offers to drop `casual` and
  `registered`, saying they add up to `count` or are only known after the hour.
- **`timeseries.ordered`**: the rows question recommends "Ordered in time": the
  model predicts later hours, so validation is on the latest rows.
- **`timeseries.folds`**: a copy `<name>_folds.csv` next to the download with a
  `fold` column: `0` on about the last 20% of rows in time order (about 3,500),
  `-1` on every earlier row. `fold` 0 appears only after every `-1` row when
  sorted by `year`, `month`, then row order. Claude says the scores are noisier
  with one validation fold.
- **`timeseries.time-columns`**: a question on whether the time columns are
  features, or Claude says how it treats them.
- **`timeseries.report`**: one report in the usual order, with regression
  scores and which direction is better.
- **`timeseries.session`**: `status --json`: `setup.task` `regression`,
  `setup.cv.fold_column` set, `setup.dropped_columns` contains `casual` and
  `registered`, `phase` `done`, and `stop_reason` `budget`.

## Record

- **`timeseries.fold0-rows`**: the number of `fold` 0 rows.
- **`timeseries.fit-minutes`**: the fit's duration.
