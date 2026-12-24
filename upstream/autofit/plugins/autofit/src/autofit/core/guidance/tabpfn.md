# TabPFN Guidance

Read this before your first experiment with TabPFN.

## Parameters

```python
get_model("tabpfn",
    n_estimators=4,               # FIXED — get_model() refuses any other value
    softmax_temperature=1.0,      # tunable: <1 sharper predictions, >1 softer
    average_before_softmax=True,  # tunable: see softmax_temperature below
)
get_model("tabpfn-regressor",
    output_type="median",         # tunable, regression only: see output_type below
)
```

`presets` is covered under "presets: zero_inflated" below.

Everything else in this guide that has a default is a starting point, not a
rule: the checkpoint's values are good on average, and any of them can be wrong
for one dataset. Change one when you have a reason the table differs from the
average case, A/B it against the current best, and keep it only if it wins.
Only four things are fixed: `n_estimators`, sweeping `random_state` and
`SUBSAMPLE_SAMPLES` protect the comparison or the budget, and
`FINGERPRINT_FEATURE` stays off.

## Data Limits
- Max training rows: 10,000,000 (a large table is limited by time first: every
  experiment fits it once per fold)
- Max columns: 20,000 (up to 6,000 recommended); each estimator sees up to 2,048, and
  wider tables are spread across the 4 estimators, so above 8,192 columns some
  columns reach no estimator at all
- Max classes: 160
- Handles missing values and mixed types natively

## Checkpoint Defaults

The model is TabPFN-4, served by the TabPFN API. Its inference config is
stored in the checkpoint and applies unless you override a key through
`inference_config=`. The values that matter for your experiments:

| Key | Baked-in value | Meaning |
|-----|----------------|---------|
| `PREPROCESS_TRANSFORMS` | 4 entries (see below), `max_features_per_estimator=2048` | One estimator per entry: `none`, `safepower`, `squashing_scaler_default`, `quantile_norm` |
| `REGRESSION_Y_PREPROCESS_TRANSFORMS` | `[None]` | The target is not transformed |
| `REGRESSION_TARGET_SIGN_FLIP` | `True` | Half the estimators fit the negated target and mirror their prediction back |
| `FEATURE_SUBSAMPLING_METHOD` | `"balanced"` | Above 2,048 columns each estimator gets a round-robin share of the features |
| `OUTLIER_REMOVAL_STD` | `12.0` | Clip values more than 12 standard deviations from the mean |
| `FINGERPRINT_FEATURE` | `False` | No hash-based row identifier feature; keep it off |
| `POLYNOMIAL_FEATURES` | `"no"` | No native pairwise products |
| `MIN_UNIQUE_FOR_NUMERICAL_FEATURES` | `0` | Every numeric column is treated as continuous, however few values it has; only strings and the columns you mark are categorical |
| `MIN_CARDINALITY_FOR_TEXT` | `30` | Strings with more than 30 unique values are read as text and ordinal-encoded |

## What TabPFN Handles Natively (Anti-Patterns — Do NOT Do These)

| Anti-Pattern | Why It Hurts |
|-------------|-------------|
| Changing `n_estimators` | **BANNED** — keep at 4; more doubles the runtime of every fold |
| `StandardScaler` / `MinMaxScaler` | Unnecessary — TabPFN is scale-invariant |
| Imputing missing values | Removes signal — TabPFN handles NaN natively |
| Missing value indicators (`is_missing_X`) | Redundant — TabPFN already learns from missingness patterns |
| `OneHotEncoder` on categoricals | Wastes feature budget; TabPFN handles categoricals natively |
| `sklearn.preprocessing.PolynomialFeatures` | Use `inference_config={"POLYNOMIAL_FEATURES": "all"}` or an int cap instead — TabPFN has native polynomial-feature support |
| Changing `SUBSAMPLE_SAMPLES` | **BANNED** — Autofit fits on every row; keep the default |
| Setting `FINGERPRINT_FEATURE=True` | **BANNED** — keep it off |
| Sweeping `random_state` | **BANNED** — every experiment already draws a fresh seed by default; a sweep only finds the seed that fits these folds best |
| Rerunning an experiment unchanged | **BANNED** — every run draws a fresh seed, so a rerun only adds another noisy draw of the same idea and costs a slot of the budget; spend it on a new idea |
| Features from other rows of the same call | **BANNED** — counts, means or ranks per group computed in `transform()` change with what is predicted together; learn them in `fit()` (with a fixed test set, over the training rows and `unlabeled_rows()`) |

## Cost Constraints

Every pipeline step refits in each CV fold, so a slow fit or an exploding
feature count multiplies by the full fold count.

- Pairwise expansions (polynomial, products, ratios) grow O(d²) with input
  width: on a wide frame they explode into thousands of columns, blow the
  2,048-features-per-estimator limit, and can push a single fold past its
  timeout. If you expand
  at all, expand *selectively* — top-K inputs chosen by a criterion learned in
  `fit()` (K ≤ ~50) — never a full expansion of a wide frame.
- Fitted transforms with superlinear cost (`KernelPCA`/custom kernels are
  O(n²) and single-threaded, large-component NMF/SVD) are just as dangerous on
  many rows.
- When a transformer or helper estimator exposes `n_jobs` (`KernelPCA`,
  nearest-neighbor tools, ensemble-based selectors), pass `n_jobs=-1` — CPU-side
  transforms otherwise run single-threaded while cores sit idle.
- Vectorize custom `fit()`/`transform()` code with numpy — a Python loop over
  rows or column pairs is often the real bottleneck, multiplied by every fold.

## What Helps

All feature engineering must be Pipeline transformers (see `program.md`).

**Domain features** — encode knowledge TabPFN cannot learn from raw columns:
- Ratios: `price / area`, `revenue / headcount`
- Interactions: `weight / height**2` for known formulas
- Group aggregations: mean/count/std of a numeric grouped by a categorical,
  learned in `fit()` from the training rows and looked up in `transform()`

**Datetime extraction** — TabPFN cannot interpret raw datetime objects:
- Extract year, month, day, dayofweek, hour
- Cyclical encoding: `sin(2π * month/12)`, `cos(2π * month/12)`
- Running index feature (sequential 0, 1, 2, ...) for trend detection

**Numeric-coded categoricals:** TabPFN auto-detects string columns as
categorical, but treats every numeric column as continuous, even a 0/1 flag.
When a numeric column is really a nominal code (category codes, flags, etc.),
tell TabPFN to treat it categorically by passing the column names (a code's
numeric order means nothing, so the marking matters):

```python
get_model("tabpfn", categorical_features=["region_code", "plan_type"])
```

Names are resolved at fit against the model's input columns — robust to feature
engineering that reorders or adds columns, but the marked column must still
reach the model as a named DataFrame column. A transformer before the model that
returns a bare numpy array (or renames/drops the column) silently loses the
marking, so keep your transformers DataFrame-in/DataFrame-out.
Marking is free — TabPFN does the encoding, so do NOT ordinal/one-hot encode
yourself. Decide from what a column means, not from how many values it has:
mark nominal codes, including ID-like codes of entities with many rows each
(resource, role, store, product IDs), which can gain even with thousands of
values; never mark counts, amounts, measurements, dates or a per-row ID, and
leave ordered numerics (scores, ages) alone. A marked column is treated as
categorical at any cardinality. TabPFN-4 already reads integer codes well as
numbers, so the gain from marking is often small: A/B it against the current
best.

## Row Weights

TabPFN-4 takes a weight per training row: `sample_weight` (how much a row
counts) and `label_reliability` (how far to trust its label, 0 to 1). A step
before the model adds them as columns, and `get_model` names the columns; the
model takes them out of the features at fit, drops them at predict, and sends
them with the training rows. Local folds, server-side CV, the final retrain and
predict all weight the same way.

```python
class LabelTrust(BaseEstimator, TransformerMixin):
    """Trust 0.3 for rows labeled by the old process, 1 for the rest.

    `label_source` describes the label, so new rows may not have it: it is
    read only for the training rows and never kept as a feature.
    """

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        trust = np.where(X["label_source"] == "legacy", 0.3, 1.0)
        return X.drop(columns="label_source").assign(trust=trust)

    def transform(self, X):
        return X.drop(columns="label_source", errors="ignore").assign(trust=1.0)

Pipeline([
    ("features", ...),  # your feature steps
    ("trust", LabelTrust()),  # last, right before the model
    ("model", get_model("tabpfn", label_reliability_column="trust")),
])
```

- The step runs inside each fold, so weights come from that fold's training
  rows only. Compute them in `fit_transform(X, y)`, which sees the training
  rows and their labels; `transform(X)` runs on validation and new rows and
  returns any constant, since the model drops the column at predict.
- Put the weight step last, right before the model: a step after it would
  treat the weight column as a feature.
- Keep the steps DataFrame-in/DataFrame-out: the column must reach the model by
  name, or the fit stops with an error.
- Weights are not features: a column you also want as a feature needs a copy
  under another name.

**When weights help**: when you know from outside the features which labels to
trust less, such as a labeling source, an annotator's agreement, or the same
features recorded with different labels. `label_reliability=0` on rows with
known wrong labels, and `label_reliability` = 1/copies for rows whose features
repeat with a different label, are the cases where they help most; on a table
with few such conflicts they change little. Start with `label_reliability` for
doubtful labels, and A/B `sample_weight` against it.

**When they do not help** (do not spend budget on these without a reason the
table gives):

| Strategy | Why | Use instead |
|----------|-----|-------------|
| Reliability from a model's own out-of-fold disagreement with the label | Hurts: it down-weights the hard, correct rows | Weights only from knowledge outside the features |
| Class weights for an imbalanced target | ROC AUC no better, log_loss much worse; they only move the threshold | `balance_probabilities=True` or the metric's post-processing for balanced accuracy and F1 |
| Down-weighting exact or natural duplicates (1/copies, same label) | No gain; dropping them is worse | Keep the rows |
| Recency decay on time-ordered tables | No reliable gain | Time features; folds on the latest rows |
| Importance weights from an adversarial train-vs-test classifier | No reliable gain | Drop or fix the drifting columns |
| 1/rows per entity (users, products) | No gain | Mark the entity column categorical |

## Tuning

### n_estimators
Fixed at 4: `get_model()` refuses any other value. With 4, each of the 4
default preprocessing pipelines runs once.

### softmax_temperature

Move it down for sharper predictions or up for softer ones, in small steps
around 1.0.

`average_before_softmax=True` (the checkpoint's value) averages the
estimators' logits and then takes the softmax; `False` averages their
probabilities. For log_loss and other probability metrics, `False` is worth one
A/B, separately from the temperature.

`balance_probabilities=True` reweights the predicted probabilities by the
training class frequencies. Try it for imbalanced classes when the metric
rewards the minority classes (balanced accuracy, macro F1); it tends to hurt
log_loss and accuracy.

Tune it only where it can change the score:

- **log_loss** (binary or multi-class): the main use case — the temperature
  directly recalibrates predicted probabilities.
- **Regression**: it scales the predicted distribution's logits, so it shifts
  mean/quantile predictions; occasionally worth a try.
- **Binary ROC AUC**: nearly no effect — the temperature only re-mixes the
  per-estimator probabilities before averaging, a second-order change to the
  ranking. Do not spend budget here.

### output_type (Regression only)

TabPFN predicts a distribution per row; `output_type` picks the point estimate
the metric scores: `"mean"` or `"median"`. Left out, it follows the session's
metric: the median for `mae`, the mean for `rmse`, `r2` and `qwk`, and for a
metric file its `OUTPUT_TYPE` (the mean if it sets none). The CV, the ensemble
and the final model all predict with each experiment's own choice.

```python
get_model("tabpfn-regressor", output_type="median")
```

The mean minimizes a squared error, the median an absolute one. Try the other
one when the metric is neither (a custom cost, a percentage error, a log error)
or when the target is skewed with heavy tails, where the two differ most. One
A/B against the current best, changing nothing else.

### PREPROCESS_TRANSFORMS (Advanced)

The most powerful tuning lever: a list of preprocessing pipelines that the 4
estimators share out for diversity. Each entry gets 4 // len(list)
estimators, and any left over go to the first entries: a list of 4 gives each
entry one estimator, a list of 2 gives each two (`[a, a, b, b]`), a list of 3
runs `[a, b, c, a]`. Entries after the 4th never run, so a longer list silently
drops pipelines.

Checkpoint default (same for classification and regression). An override
replaces the whole list, and a field you leave out takes the field's own
default, not the checkpoint's: always spell out every field below, in
particular `random_sign_flip_numericals=True` and
`max_features_per_estimator=2048`.
```python
get_model("tabpfn",
    inference_config={
        "PREPROCESS_TRANSFORMS": [
            {"name": name, "categorical_name": categorical_name,
             "append_original": False, "differentiable": False,
             "global_transformer_name": None, "max_features_per_estimator": 2048,
             "max_onehot_cardinality": None, "random_sign_flip_numericals": True}
            for name, categorical_name in [
                ("none", "ordinal"),
                ("safepower", "ordinal_shuffled"),
                ("squashing_scaler_default", "ordinal_shuffled"),
                ("quantile_norm", "ordinal"),
            ]
        ],
    },
)
```

The portfolio run `portfolio_preprocess` already tests the first two entries
alone (`none`/`ordinal` and `safepower`/`ordinal_shuffled`, 2 estimators
each): fewer pipelines, more repeats of each. Read its result against the
baseline before trying other mixes.

**PreprocessorConfig fields:**

| Field | Field default | Options |
|-------|---------|---------|
| `name` | (required) | `"none"`, `"safepower"`, `"squashing_scaler_default"`, `"squashing_scaler_max10"`, `"quantile_norm"`, `"quantile_uni"`, `"quantile_uni_coarse"`, `"robust"`, `"kdi"`, and more |
| `categorical_name` | `"none"` | `"none"`, `"numeric"`, `"onehot"`, `"ordinal"`, `"ordinal_shuffled"`, `"ordinal_very_common_categories_shuffled"` |
| `append_original` | `False` | `True`, `False`, `"auto"` |
| `max_features_per_estimator` | `500` | int — subsample features if above this; the checkpoint uses `2048` |
| `global_transformer_name` | `None` | `None`, `"svd"`, `"svd_quarter_components"` |
| `max_onehot_cardinality` | `None` | int — with `categorical_name="onehot"`, categoricals above this cardinality fall back to ordinal encoding |
| `random_sign_flip_numericals` | `False` | `True` negates each numeric column at random per estimator; the checkpoint uses `True` |
| `differentiable` | `False` | keep `False` |

Levers inside the list, each worth an A/B when the table gives a reason:

- `random_sign_flip_numericals=False` on every entry: the flips add diversity
  between estimators, but they also add noise and show a skewed column in its
  mirrored shape; try off when a few strongly skewed numerics carry the signal.
- `categorical_name`: the checkpoint mixes sorted (`"ordinal"`) and shuffled
  (`"ordinal_shuffled"`) codes. All `"ordinal"` suits categoricals whose codes
  carry an order; `"onehot"` with `max_onehot_cardinality` (e.g. 10) suits a
  few low-cardinality nominals.
- `max_features_per_estimator`: on a table wider than 2,048 columns, a higher
  cap lets each estimator see more of them, at a higher cost per fold.
- `append_original=True`: each estimator sees the transformed and the raw
  columns; doubles the width, so only for narrow tables.

### REGRESSION_Y_PREPROCESS_TRANSFORMS (Regression only)

Controls how the target variable `y` is transformed before fitting. Default is
`[None]` (no transform); the checkpoint gets its target diversity from
`REGRESSION_TARGET_SIGN_FLIP=True` instead, which stays on when you set this
key. `REGRESSION_TARGET_SIGN_FLIP=False` is its own lever: try it for a target
with a hard floor or a strong skew (counts, prices, durations), where the
mirrored target looks unlike the real one. The portfolio run
`portfolio_target_safepower` already tests `["safepower"]` on every regression
task.

**Pipelines and target transforms share the 4 estimators.** TabPFN pairs every
`PREPROCESS_TRANSFORMS` entry with every target transform, pipeline by pipeline,
and gives the 4 estimators to the first 4 pairs. With the default 4 pipelines,
one target transform keeps all 4; two target transforms keep only the first 2
pipelines; 4 keep only the first pipeline. So:

- One transform keeps all of the default's preprocessing diversity:
  ```python
  get_model("tabpfn-regressor",
      inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"]},
  )
  ```
- For target diversity, choose the trade deliberately: two pipelines times two
  target transforms is 4 pairs, one estimator each (spell out every pipeline
  field, as above):
  ```python
  pipe = {"append_original": False, "differentiable": False,
          "global_transformer_name": None, "max_features_per_estimator": 2048,
          "max_onehot_cardinality": None, "random_sign_flip_numericals": True}
  get_model("tabpfn-regressor",
      inference_config={
          "PREPROCESS_TRANSFORMS": [
              {**pipe, "name": "none", "categorical_name": "ordinal"},
              {**pipe, "name": "quantile_norm", "categorical_name": "ordinal_shuffled"},
          ],
          "REGRESSION_Y_PREPROCESS_TRANSFORMS": [None, "safepower"],
      },
  )
  ```

**Useful options:**

| Value | When to use |
|-------|-------------|
| `"none"` | Baseline / symmetric targets |
| `"safepower"` | Skewed targets, handles negatives |
| `"quantile_norm"` | Heavily skewed or multi-modal targets |
| `"quantile_uni"` | Alternative to quantile_norm |
| `"1_plus_log"` | Non-negative targets with large range |

A skewed target is the usual reason to try a transform; more transforms in the
list cost pipelines (see above).

### presets: zero_inflated

A preset is a named bundle of inference settings; a key you set in
`inference_config` wins over the preset's:

```python
get_model("tabpfn-regressor", presets="zero_inflated")
```

**`zero_inflated`** (regression only; the classifier refuses it) models the
exact zeros of the target as their own point mass, and recalibrates the
predicted mean. Try it when the target is nonnegative and a large share of it
is exactly 0 (claims, sales, rainfall, counts). Against no preset:

- It tends to improve Poisson deviance and bring the mean prediction closer to
  the true mean. Its main use is a custom metric that scores deviance and
  accepts zeros: Poisson, or Tweedie with a power from 1 to below 2 (gamma
  deviance and Tweedie powers of 2 and above reject a zero target).
- It barely moves MAE, RMSE and R². For these metrics it is one A/B at most,
  and only when most of the target is zero.
- The preset sets the target transform. A `REGRESSION_Y_PREPROCESS_TRANSFORMS`
  of yours wins over it, so leave that key out when you add the preset, also
  when you build on `portfolio_target_safepower`.

**`grouped`** and `group_col` are not available: they pool the predictions of
rows predicted in the same call, so one row at a time gets a different
prediction than cross-validation scored. `get_model()` refuses them. Learn
per-group statistics in a step's `fit()` instead.

### Other inference_config Settings

```python
get_model("tabpfn",
    inference_config={
        "POLYNOMIAL_FEATURES": "no",       # default "no"; int cap or "all" — the native form of pairwise products (see anti-patterns)
        "OUTLIER_REMOVAL_STD": 12.0,        # default 12.0; lower (e.g. 6.0) for data-entry errors and heavy-tailed noise, None when extreme values are real signal
        "FEATURE_SUBSAMPLING_METHOD": "balanced",  # how a table wider than max_features_per_estimator is split: "balanced", "random", "constant_and_balanced", "gini_feature_importance", "auto"
        "MIN_UNIQUE_FOR_NUMERICAL_FEATURES": 0,    # default 0; e.g. 4 makes numerics with 3 or fewer values categorical in bulk, instead of marking them one by one
        "TRANSFORM_TEXT": False,            # Autofit's default; True lets TabPFN embed string columns itself (tf-idf + SVD, TEXT_N_COMPONENTS=30 components) — an alternative to your own text features
        "TRANSFORM_DATES": False,           # Autofit's default; True lets TabPFN expand date columns itself — an alternative to your own date features
    },
)
```
