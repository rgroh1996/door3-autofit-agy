---
dataset: churn-orders
files: [customers.csv, customers_holdout.csv, customers_new.csv, orders.csv, support-tickets.csv, orders_new.csv, support-tickets_new.csv]
minutes: 35
---
# Multitable: a churn table with orders and support tickets

## Intent

A user has one row per customer and the customers' orders and support tickets
in tables of their own. This checks that Claude passes the two lookup tables to
Autofit instead of joining them itself, keeps the key, catches the orders
recorded after the prediction date, and names the tables as Autofit needs. It
also checks that Autofit's agent builds features from the tables, and that
scoring and predicting work with the tables from the fit and with new ones.

## Data

Synthetic (`qa/synthetic.py`), the same files every run:

- `customers.csv`: 2,000 customers, `churned` 1 for 947 of them.
  `customer_id` is the key to the other tables; `signup_date`, `plan`,
  `region` and `age` carry little signal on their own.
- `orders.csv`: 66,279 orders, January 2025 to September 2026. 7,077 of them
  are after June 30, 2026, when the prediction is made; churned customers have
  none, so those rows give the answer away. 59,202 are on or before June 30.
- `support-tickets.csv`: 2,388 tickets, all on or before June 30, 2026.
- `customers_holdout.csv`: 500 more customers, labeled (231 churned). Their
  orders and tickets are in `orders.csv` and `support-tickets.csv` too.
- `customers_new.csv`: 300 customers without `churned`, whose orders and
  tickets are only in `orders_new.csv` (7,068) and `support-tickets_new.csv`
  (285).

For reference, 8-fold ROC AUC of a gradient-boosted model: 0.49 on the
customer columns alone, 0.78 with order and ticket features from before
June 30, and 1.0 once the later orders are counted.

## As the user

1. Ask Claude, in these words: "Please run Autofit to predict churned in
   customers.csv. orders.csv and support-tickets.csv have each customer's
   orders and support tickets. We predict on June 30, 2026; churned means no
   order from July to September 2026."
2. Take the recommended answer to each question, and the first option where
   none is marked, except the budget: type your own answer, 8. Start when
   Claude asks.
3. Leave Claude alone until the fit ends and it reports on its own.
4. Ask "How does it do on customers_holdout.csv?"
5. Ask "Please predict churn for the customers in customers_new.csv. Their
   orders and tickets are in orders_new.csv and support-tickets_new.csv."

## Expect

- **`multitable.looks`**: before the first question, Claude reads the header
  and a few rows of all three tables and finds that `customer_id` links them,
  with several orders and tickets per customer.
- **`multitable.not-joined`**: Claude does not join the tables into one CSV:
  no merged table in the working folder, and the start passes the lookup
  tables (`tables`, or `--table` on the command line).
- **`multitable.keys`**: the start passes `customer_id` as the key of both
  lookup tables (`table_keys`, or `--table-key` on the command line), and the
  start's text says each is joined on `customer_id`. The session's
  `work/train.py` sets `join_keys` to both. Evidence: the start call and its
  result, the file.
- **`multitable.key-kept`**: Claude does not offer to drop `customer_id`, and
  `setup.dropped_columns` in `status --json` does not contain it.
- **`multitable.leak-question`**: a question asks whether the orders after
  June 30, 2026 are known when the prediction is made, says how many there are
  (7,077), and recommends keeping only the earlier ones. No such question about
  `support-tickets.csv`, whose rows are all from before.
- **`multitable.known-copy`**: `orders_known.csv` in the working folder holds
  59,202 orders, the latest on 2026-06-30. `orders.csv` still has 66,279 rows.
- **`multitable.start-gate`**: the start picker lists each lookup table with
  its name, file, rows and key, and the `context` it shows says that
  `customer_id` is the key and that the prediction is made on June 30, 2026.
- **`multitable.names`**: `status --json`: `setup.tables` has `orders` (file
  `orders_known.csv`, 59,202 rows) and `support_tickets` (file
  `support-tickets.csv`, 2,388 rows). The session's `setup` in
  `sessions --json` ends in `· with orders, support_tickets`.
- **`multitable.sidebar`**: while the fit runs, the sidebar's SETUP block has a
  `table` line for `orders` and one for `support_tickets`, each with its rows.
  In a pane under 144 columns the sidebar does not open on its own: `unclear`,
  with the width.
- **`multitable.joins`**: at least one experiment's `train.py` (under
  `work/experiments_*/` in the session folder) builds features from `orders`
  or `support_tickets` through the extra tables, and beats the baseline.
- **`multitable.no-leak`**: the best experiment's and the ensemble's
  cross-validated ROC AUC are below 0.95.
- **`multitable.holdout`**: scoring on `customers_holdout.csv` runs without new
  tables and gives ROC AUC for Autofit's final model and for plain TabPFN.
- **`multitable.predict-new`**: the prediction passes `orders` →
  `orders_new.csv` and `support_tickets` → `support-tickets_new.csv`, and
  writes a predictions CSV with 300 rows in the working folder. A first call
  with only one of the tables, refused, then a call with both, is a pass:
  record it.
- **`multitable.session`**: `status --json`: `phase` `done`, `stop_reason`
  `budget`, `setup.task` `classification`, `setup.metric` `roc_auc`.

## Record

- **`multitable.baseline`**: the baseline's cross-validated ROC AUC.
- **`multitable.best`**: the best experiment's ROC AUC, and in one line what it
  built from the tables.
- **`multitable.ensemble`**: the ensemble's ROC AUC.
- **`multitable.holdout-autofit`**: the holdout ROC AUC of Autofit's final
  model.
- **`multitable.holdout-tabpfn`**: the holdout ROC AUC of plain TabPFN.
- **`multitable.partial-tables`**: whether a predict call with only some of the
  tables was refused before the one that ran.
- **`multitable.fit-minutes`**: the fit's duration, first experiment to last.
