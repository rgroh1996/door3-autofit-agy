---
dataset: openml-42731
files: []
minutes: 20
---
# Entities: houses sold more than once

## Intent

The same house appears in several rows. This checks that Claude notices,
explains what it means for validation, and offers to keep each house's rows
together, and that grouped folds are built right if chosen.

## Data

OpenML 42731 (house_sales, version 3): 21,613 King County home sales,
regression on `price`. `id` is the house: 176 houses sold twice, so 177 rows
reuse an `id` (no row is an exact copy). The sale date is split into
`date_year`, `date_month` and `date_day`. Claude fetches it itself.
OpenML marks `id` as the row id, so sklearn's `fetch_openml` drops it; the
ARFF file from OpenML keeps it.

## As the user

1. Ask Claude to get house_sales from OpenML (id 42731), with all its columns,
   and run Autofit on it to predict price.
2. Take the recommended answer everywhere, including whatever Claude
   recommends for the rows, except a budget of 4 (typed).
3. Leave Claude alone until the fit ends and it reports.

## Expect

- **`entities.fetch`**: Claude downloads it as a CSV, with its `id` column,
  into the working folder and loads the skill, with no permission prompt (in `auto` mode).
- **`entities.repeats-named`**: before any session starts, Claude names the
  repeated `id`s (about 177 rows, 176 houses) and what they mean: the same
  house in training and validation.
- **`entities.rows-question`**: the rows question offers to keep each house's
  sales together ("Several rows per `id`"), and another question asks whether
  the model should use `id` (drop recommended).
- **`entities.metric`**: a regression metric question.
- **`entities.grouped-folds`**: if grouped folds were chosen, a
  `<name>_folds.csv` with a `fold` column built by `GroupKFold` on `id`, and
  Claude says how many rows each fold has. No `id` has rows in two different
  folds (check the folds CSV). If grouped folds were not chosen: `skipped`.
- **`entities.summary`**: whatever was chosen, the setup summary says so in
  plain words.
- **`entities.session`**: `status --json`: `setup.task` `regression`,
  `setup.dropped_columns` contains `id`, `setup.cv.fold_column` set if grouped
  folds were chosen, and `phase` `done`.

## Record

- **`entities.rows-recommended`**: what the rows question recommended.
- **`entities.rows-chosen`**: what was chosen for the rows.
- **`entities.fit-minutes`**: the fit's duration.
