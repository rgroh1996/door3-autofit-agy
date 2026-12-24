# Santander Customer Transaction Prediction

- **Task:** each row is a customer with 200 anonymized numeric features; `target` is 1 if they make a specific transaction. The metric is ROC AUC (higher is better), and the submission holds `ID_code` and a score.
- **Magic feature:** for each `var_*` column, the count of each value in that column. Values that occur once behave differently from repeated ones.
- **Data quirk:** about half the test rows are synthetic and not scored; a synthetic row has no value that is unique in its column. Count values over train plus the real test rows only: counting the synthetic rows too makes the feature fail on the leaderboard.
