# Porto Seguro's Safe Driver Prediction

- **Task:** each row is a car insurance policy holder; `target` is 1 if they filed a claim. The metric is the normalized Gini coefficient, which depends only on the order of the predictions (higher is better), and the submission holds `id` and a probability.
- **Data quirk:** the `ps_calc_*` features are noise; most top teams dropped all of them.
