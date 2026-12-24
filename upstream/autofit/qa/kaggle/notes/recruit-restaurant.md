# Recruit Restaurant Visitor Forecasting

- **Task:** each row is a restaurant (`air_store_id`) on one day; `visitors` is how many came. The metric is RMSLE (lower is better). The submission holds `id` (`<air_store_id>_<date>`) and `visitors`; there is no test file, the rows to predict are the ids in `sample_submission.csv`. Days a restaurant had no visitors are not scored.
- **Tables:** `air_visit_data.csv` is the training data. `air_store_info.csv` (genre, area, location) and `air_reserve.csv` (reservations) join by `air_store_id`; `hpg_reserve.csv` and `hpg_store_info.csv` join by `hpg_store_id`, linked through `store_id_relation.csv` for 150 restaurants (28,183 of the 2,000,320 `hpg_reserve` rows); `date_info.csv` has the day of week and holidays.
- **Time:** training runs to April 22, 2017, and the test is the 39 days after it, including Golden Week. Validate on the last weeks of training.
- **Data quirk:** for the test, only reservations made by April 22 are known, so reservations made later than the start of a validation period would leak. Each restaurant's typical visitors per day of week is the strongest feature.
