# Home Depot Product Search Relevance

- **Task:** each row is a search term and a product it returned; `relevance` is the mean of raters' scores from 1 (irrelevant) to 3 (exact match). The metric is RMSE (lower is better), and the submission holds `id` and `relevance`.
- **Tables:** `product_descriptions.csv` has one row per `product_uid` with its description; `attributes.csv` has several `name`/`value` rows per product (brand as `MFG Brand Name`, color, size).
- **Data quirk:** `train.csv` and `test.csv` are Latin-1, not UTF-8. A product can appear in several rows, and 57% of test rows are for products not in training. Search terms have spelling errors. The strongest features are how many words of the search term appear in the title, description and brand.
