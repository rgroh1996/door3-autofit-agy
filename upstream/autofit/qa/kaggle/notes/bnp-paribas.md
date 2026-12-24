# BNP Paribas Cardif Claims Management

- **Task:** each row is an insurance claim; `target` is 1 when the claim suits accelerated approval. The metric is log loss (lower is better), and the submission holds `ID` and `PredictedProb`.
- **Magic feature:** `v22` is a customer and `v40 - v50` a contract start date, so `{v22, v40 - v50}` identifies a contract with several claims. The target rarely changes within a contract: ordered by `v50`, the targets of a claim's previous and next claims in the same contract are the strongest features. Train and test claims share contracts.
