# Amazon.com - Employee Access Challenge

- **Task:** each row is an employee's request for access to a resource; `ACTION` is 1 if it was approved. The metric is ROC AUC (higher is better), and the submission holds `id` and a score for `ACTION`.
- **Data quirk:** every column is a categorical ID (resource, manager, role codes), stored as integers.
