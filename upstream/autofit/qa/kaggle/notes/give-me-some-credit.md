# Give Me Some Credit

- **Task:** each row is a borrower; `SeriousDlqin2yrs` is 1 if they were 90 days or more past due within two years. The metric is ROC AUC (higher is better), and the submission holds `Id` and a probability.
- **Data quirk:** the three past-due counts (30 to 59, 60 to 89 and 90 or more days) normally range from 0 to about 20, but some rows hold the codes 96 or 98 in all three, not real counts.
