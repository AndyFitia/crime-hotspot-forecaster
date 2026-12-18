# Chapter 05: Industry-Standard Data Visualization & Hands-On EDA

In production machine learning projects, visualization is split across **four distinct layers** depending on the audience and purpose. Keeping these layers separate prevents mixing ad-hoc chart scripts into serving code or Docker images.

---

## 1. The 4 Visualization Layers

| Layer | Question It Answers | Standard Tool | Location in Repo |
| :--- | :--- | :--- | :--- |
| **1. Exploratory Data Analysis (EDA)** | *"What does the raw/cleaned data look like? Are there outliers, COVID drops, or skew?"* | Jupyter Notebooks (`notebooks/*.ipynb`) with `matplotlib` / `seaborn` / `plotly` | `notebooks/` *(git-clean, excluded from Docker)* |
| **2. Experiment Tracking** | *"Which model, lag set, and hyperparameters beat the 7.89 baseline?"* | **MLflow UI** (on DagsHub) | Logged by `src/crime_forecaster/modeling/train.py` |
| **3. Drift & Performance Monitoring** | *"Did feature distributions or error shift compared to training data?"* | **Evidently AI** HTML reports | `src/crime_forecaster/monitoring/drift.py` -> `artifacts/reports/` |
| **4. End-User Application UI** | *"Which areas are forecasted highest next week, with what uncertainty, and why?"* | **React + TypeScript + Leaflet** web app | `frontend/` |

### What Evidently AI Is (and Is Not) For
- **Evidently AI is NOT a general EDA charting tool or end-user crime map.**
- Evidently compares **two time windows** (`reference_data` from training vs. `current_data` from recent weeks) to run statistical drift tests and drive the Stage 9 automated retrain trigger (`monitoring/trigger.py`).
- When you simply want to explore `data/processed/chicago.parquet` visually before building features or tuning models, use a **Jupyter notebook inside `notebooks/`** (after running `make setup-ml`).

---

## 2. Clean EDA Best Practices

1. Put exploratory notebooks under `notebooks/` (using the parameterized [01_eda_city.ipynb](../../notebooks/01_eda_city.ipynb) template for single-city checks), never inside `src/`.
2. Never import notebook code into `src/`—if an analysis reveals a useful rule (such as dropping `"0"` and `"None"` area IDs), move that logic into `src/crime_forecaster/data/` with unit tests.
3. Clear heavy cell outputs or avoid committing multi-megabyte HTML dashboards to Git.

---

## 3. Five Essential EDA Checks for `notebooks/01_eda_city.ipynb`

After pulling a city's data (`uvx dvc pull ingest_chicago`), set `CITY = "chicago"` (or `"san_francisco"`, etc.) and run these checks in [01_eda_city.ipynb](../../notebooks/01_eda_city.ipynb) before modeling:

### Check 1: Integrity & Coverage
```python
import pandas as pd

df = pd.read_parquet("../data/processed/chicago.parquet")
df["period_start"] = pd.to_datetime(df["period_start"])

print("Rows:", len(df))
print("Date range:", df["period_start"].min(), "->", df["period_start"].max())
print("Unique areas:", df["area_id"].nunique())
print("Crime families:", df["crime_family"].value_counts().to_dict())
```

### Check 2: City-Wide Weekly Trend (Spot Gradual & Sudden Drift)
```python
import matplotlib.pyplot as plt

weekly = df.groupby("period_start")["incident_count"].sum()
ax = weekly.plot(figsize=(12, 4), title="Chicago Total Reported Incidents per Week (2021-2026)")
ax.set_ylabel("Weekly incidents")
plt.tight_layout()
plt.show()
```
Look for seasonal summer peaks and the gradual 2024 -> 2025 decline (~10% fewer incidents).

### Check 3: Monthly Seasonality Pattern
```python
df["month"] = df["period_start"].dt.month
monthly_avg = df.groupby(["month", "period_start"])["incident_count"].sum().groupby("month").mean()
ax = monthly_avg.plot(kind="bar", figsize=(9, 4), title="Average Weekly Chicago Incidents by Month")
ax.set_ylabel("Mean weekly incidents")
plt.tight_layout()
plt.show()
```

### Check 4: Top 10 Community Areas & Crime Family Mix
```python
n_weeks = df["period_start"].nunique()
top10 = (
    df.groupby("area_name")["incident_count"]
    .sum()
    .div(n_weeks)
    .sort_values(ascending=False)
    .head(10)
)
top10.sort_values().plot(kind="barh", figsize=(9, 4), title="Top 10 Chicago Areas (Mean Weekly Incidents)")
plt.xlabel("Mean incidents / week")
plt.tight_layout()
plt.show()
```

### Check 5: Why Count Data Needs Poisson Loss (Skewness Check)
```python
ax = df["incident_count"].plot(
    kind="hist", bins=50, figsize=(9, 4), title="Distribution of Incident Counts per (Area x Week x Family)"
)
ax.set_xlabel("incident_count")
plt.tight_layout()
plt.show()
```
You will see a steep spike near `0–20` with a long right tail—the classic **non-negative right-skewed count distribution** that motivates `PoissonRegressor` and `HistGradientBoostingRegressor(loss="poisson")` instead of ordinary linear regression.
