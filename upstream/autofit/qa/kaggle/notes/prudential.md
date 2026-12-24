# Prudential Life Insurance Assessment

- **Task:** each row is a life insurance application with about 125 anonymized features (product, age, height, weight, BMI, employment, insurance, family and medical history, and 48 binary medical keywords); `Response` is the applicant's risk level, an ordered grade from 1 to 8. The metric is quadratic weighted kappa (higher is better), and the submission holds `Id` and a whole-number `Response`.
- **Trick:** treat `Response` as an ordered number, not eight classes: predict a value between the grades, then tune the cut points between grades on out-of-fold predictions to maximize kappa, instead of rounding. Every top solution did this.
- **Data quirk:** the grades are noisy and kappa moves a lot between samples; the top teams found that public and private scores often disagreed, and chose robust models over the best cross-validation score.
