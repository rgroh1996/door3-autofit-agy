# Allstate Claims Severity

- **Task:** each row is an insurance claim with 116 anonymized categorical columns (`cat1` to `cat116`) and 14 continuous ones (`cont1` to `cont14`); `loss` is what the claim cost. The metric is mean absolute error (lower is better), and the submission holds `id` and the predicted `loss`.
- **Data quirk:** `loss` is heavily right-skewed with a long tail of very large claims. The top teams trained on a transformed target, such as `log(loss + 200)` or `loss ** 0.25`, and mapped predictions back.
- **Trick:** combinations of categorical columns (pairs and more) as new categorical features, with the category codes encoded in sorted (lexical) order, helped the top tree models.
