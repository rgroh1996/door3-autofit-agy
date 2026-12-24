# Don't Get Kicked!

- **Task:** each row is a used car a dealer bought at auction; `IsBadBuy` is 1 if it was a bad buy (a "kick"). The metric is the Gini coefficient, which depends only on the order of the predictions (higher is better); it is not normalized, so even a perfect model scores below 1. The submission holds `RefId` and a score.
- **Data quirk:** the train/test split is not random; for example, every car with zip code `VNZIP1` 75141 is in test.
