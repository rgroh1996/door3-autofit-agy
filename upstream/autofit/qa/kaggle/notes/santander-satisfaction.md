# Santander Customer Satisfaction

- **Task:** each row is a bank customer; `TARGET` is 1 for an unsatisfied customer. The metric is ROC AUC (higher is better), and the submission holds `ID` and a probability.
- **Data quirk:** `var38` holds one placeholder value, 117310.979016494, in a large share of rows; it marks a missing value.
