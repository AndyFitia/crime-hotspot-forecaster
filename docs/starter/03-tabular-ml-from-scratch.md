# Chapter 03: Tabular Machine Learning & Time-Series Forecasting

Machine learning on tables (`pandas` DataFrames) works very differently from computer vision or chatbots. Instead of pixels or text tokens, the model learns patterns from **numeric and categorical clue columns (`X`)** to predict a **target column (`y`)**.

---

## 1. What Supervised Tabular ML Looks Like

For our forecasting problem, every row is one `(area_id, crime_family, period_start)` combination. Suppose we look at 6 consecutive weeks of `property` crime in Chicago's Loop (`area_id = 32`):

| `period_start` | `incident_count` ($y$) | `lag_1` | `lag_2` | `lag_4` | `rolling_mean_4` | `month` | `has_public_holiday` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2025-01-06 | **40** | — | — | — | — | 1 | 0 |
| 2025-01-13 | **44** | 40 | — | — | 40.0 | 1 | 0 |
| 2025-01-20 | **38** | 44 | 40 | — | 42.0 | 1 | 1 *(MLK Day)* |
| 2025-01-27 | **42** | 38 | 44 | — | 40.7 | 1 | 0 |
| 2025-02-03 | **46** | 42 | 38 | 40 | 41.0 | 2 | 0 |

Notice the key rule on row `2025-02-03`:
- The **target ($y$)** is `46`.
- Every **feature ($X$)** (`lag_1 = 42`, `rolling_mean_4 = 41.0`, `month = 2`, `has_public_holiday = 0`) is known **before** the week `2025-02-03` starts!

---

## 2. Step-by-Step Walkthrough of `features/builder.py`

### A. `_complete_panel_grid()`: Filling Zero-Count Weeks First

Suppose Area 9 had 0 `drugs` incidents during `2025-01-20`. Because SQL/pandas `groupby().size()` only counts existing rows, `2025-01-20` simply **does not exist** in `data/processed/chicago.parquet`.

If you called `.shift(1)` directly without filling missing weeks:
- `2025-01-27` would pull `lag_1` from `2025-01-13` (2 weeks ago!) instead of `0` (last week).

`_complete_panel_grid()` builds the full Cartesian product (`areas x crime_families x all_calendar_periods`), fills missing cells with `0`, and sorts ascending by `period_start`. Only then are lags computed.

### B. Every Feature Column Explained

| Feature | How It Is Computed | Why It Helps |
| :--- | :--- | :--- |
| `lag_1`, `lag_2`, `lag_4`, `lag_52` | `grp.shift(k)` per `(area_id, crime_family)` | Captures recent momentum (1–4 weeks ago) and same week last year (`lag_52`). |
| `rolling_mean_4`, `rolling_mean_12` | Rolling average over `grp.shift(1)` | Smooths out noisy single-week spikes to capture 1-month and 1-quarter level. |
| `rolling_std_4` | Rolling std dev over `grp.shift(1)` | Measures recent volatility (calm vs erratic area-week counts). |
| `period_sin`, `period_cos` | $\sin(2\pi \cdot \text{week}/52)$, $\cos(2\pi \cdot \text{week}/52)$ | Raw week numbers put Week 52 far from Week 1 (`52 - 1 = 51`). Mapping onto a circle places Dec 31 right next to Jan 1! |
| `month` | Calendar month (`1..12`) | Coarse monthly seasonality. |
| `has_public_holiday` | `1.0` if any date in that period is a national holiday (`holidays` library) | Captures holiday shifts per `country_code` (US, GB, CA, MG). |
| `area_id`, `crime_family` | Categorical text columns | Lets the model learn baseline differences per neighborhood and offense family. |

*(For shorter histories where `lag_52` is `NaN` in early weeks, `lag_52` falls back to `rolling_mean_12` so early months remain usable.)*

---

## 3. Data Leakage & Chronological Splitting (`modeling/split.py`)

**Data leakage** happens whenever information that would not exist at prediction time sneaks into training features or splits. Two classic mistakes:
1. **Random splitting (`shuffle=True`):** Training on `2025-07-14` and testing on `2025-07-07` lets future trends leak backward, inflating accuracy artificially.
2. **Unshifted rolling means:** Computing `rolling(4).mean()` *without* `.shift(1)` includes today's `incident_count` inside today's `rolling_mean_4`.

`temporal_train_val_test_split()` enforces strict calendar cutoffs (from `configs/pipeline.yaml`) and raises `DataLeakageError` on any overlap:
- **Train (`<= 2024-12-31`):** Model fits parameters here.
- **Validation (`2025-01-01` to `2025-12-31`):** Used to compare models and tune hyperparameters.
- **Test (`>= 2026-01-01`):** Touched once at the end to report unbiased generalization performance.

---

## 4. Baselines & Count Metrics (`baselines.py`, `metrics.py`)

Before training any complex algorithm, you establish simple **naive baselines** (`ColumnLookupBaseline`):
1. `baseline_last_period`: predict `lag_1` ("next week equals last week")
2. `baseline_rolling_4_avg`: predict `rolling_mean_4` ("next week equals average of last 4 weeks")
3. `baseline_same_period_last_year`: predict `lag_52`

On Chicago (77 community areas, 88 weeks from Jan 2025 to Sep 2026), the 4-week rolling average achieves **area-week MAE = 7.89** and **Top-10 Hit Rate = 88%**. Any ML model must beat `7.89` to justify its complexity.

### Metrics We Track
- **MAE (`mean_absolute_error`):** Average error in real incident counts:
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
  We report both row-level `mae` (per `area x week x crime_family`) and `area_period_mae` (summed per `area x week`, directly comparable to `7.89`).
- **Poisson Deviance (`mean_poisson_deviance`):** Standard loss for non-negative count data—penalizes bad percentage misses on low-count cells properly and expects predictions $> 0$.
- **Top-10 Hit Rate:** Across each week, sums predicted incidents per area, picks the top 10 areas, and checks what fraction actually landed in the real top 10. Because big hotspots barely shift week to week (~87–88% even for naive baselines), **MAE** and **rising-area deltas** matter more than Top-10 rank alone.

---

## 5. Models, `Pipeline`, and MLflow (`train.py`, `experiments.py`)

### Candidate Models
- **`PoissonRegressor`:** Generalized linear model predicting $\exp(w \cdot x)$—fast, interpretable, guaranteed non-negative, great sanity-check baseline.
- **`RandomForestRegressor`:** Ensemble of independent decision trees averaging predictions—captures non-linear interactions (`area_id` x `season`).
- **`HistGradientBoostingRegressor(loss="poisson")`:** Fast scikit-learn gradient boosted trees optimizing Poisson count loss sequentially (each tree corrects residual errors of earlier trees).
- **`XGBRegressor(objective="count:poisson")`:** Dedicated gradient boosting candidate tuned during Phase 2.

### Why Preprocessing Lives Inside `model.pkl`
Machine learning algorithms only accept numbers—so `OneHotEncoder` converts `area_id="32"` and `crime_family="property"` into binary `0/1` columns, and `StandardScaler` scales numeric features for linear models. Wrapping `ColumnTransformer` + the estimator inside a single `scikit-learn` **`Pipeline`** saved as `model.pkl` ensures **zero training/serving skew**: FastAPI passes raw feature DataFrames straight into `model.predict(df)` without duplicating preprocessing logic.

### MLflow Tracking & Portability Experiments
Every `crime-train` run logs parameters (`model_name`, `train_end`, `is_baseline`), metrics (`val_mae`, `test_mae`, `area_period_mae`, `poisson_deviance`, `top10_hit_rate`), and `model.pkl` to MLflow on DagsHub.

In addition to Chicago, `modeling/experiments.py` supports the portability experiments proving the pipeline generalizes only via **local retraining**:
1. **Same Code, Five Locations:** Train on Chicago, San Francisco, London Met, Toronto, and Madagascar ACLED—each must beat its own local baseline.
2. **Direct Transfer Test:** Evaluate a Chicago-trained model directly on San Francisco (zero retraining) vs. a locally trained SF model to quantify why raw cross-city transfer fails.
3. **Learning Curve:** Retrain on 4, 8, 12, 26, and 52 weeks of local history to measure how much local data a new city needs before beating its baseline.

### Try Training Locally Right Now
```bash
uvx dvc pull ingest_chicago
uv run crime-train --city chicago --model poisson_regression
cat artifacts/models/chicago/metadata.json
```
