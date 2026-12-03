# Chapter 02: Data Engineering, Parquet, `pandas` & DVC

In Stage 1, city portals publish millions of individual incident reports in completely different formats. Everything downstream (features, models, XAI, FastAPI, monitoring) expects **one single clean table**.

---

## 1. Raw Incident Logs vs. the Common Schema

Raw Chicago crime data from Socrata has **8.6+ million individual event rows** and **22+ columns** (one row = one police report, with case numbers, blocks, FBI codes, latitudes, etc.).

Our forecasting question is *area-level weekly counts*, not individual reports. So `BaseCrimeAdapter.normalize()` (`src/crime_forecaster/data/base.py`) compresses millions of raw rows into a **Common Schema** table (`data/processed/chicago.parquet`):

| Column | Example Row 1 | Example Row 2 | Contract Rules |
| :--- | :--- | :--- | :--- |
| `city` | `"chicago"` | `"chicago"` | Matches YAML key |
| `area_id` | `"32"` | `"8"` | Valid non-empty area ID (trailing `.0` stripped) |
| `area_name` | `"Loop"` | `"Near North Side"` | Mapped via `configs/maps/chicago_areas.csv` |
| `period_start` | `2025-01-06` | `2025-01-06` | ISO Monday (`week`) or 1st of month (`month`) |
| `time_step` | `"week"` | `"week"` | `"week"` or `"month"` |
| `crime_family` | `"property"` | `"violent"` | Unified canonical family |
| `incident_count` | `42` | `19` | Integer `>= 0` |

On Chicago (2021–2026), **1,381,610 raw incidents** aggregate cleanly into **98,254 Common Schema rows** across **77 official community areas** and **5 crime families**.

### Why Mapping CSVs & Invalid-Area Filters Matter
- **Crime Categories (`configs/maps/chicago_iucr.csv`):** Chicago uses labels like `BATTERY` and `MOTOR VEHICLE THEFT`; London uses `violent-crime` and `vehicle-crime`; Toronto uses `Break and Enter`. Mapping CSVs translate every city into the same 5 families (`violent`, `property`, `vehicle`, `drugs`, `public_order`)—and for Madagascar ACLED, the 4 unrest families (`violence_against_civilians`, `battles`, `riots`, `protests`).
- **Area Names (`configs/maps/chicago_areas.csv`):** Raw Chicago records store numeric codes `1..77` (plus occasional `"0"` for unknown area and `null`/`None` for un-geocoded reports). `base.py` filters out `{"", "nan", "none", "null", "0"}` and maps `1..77` to official neighborhood names (`32 -> Loop`, `8 -> Near North Side`).

---

## 2. Automated Data Quality & Ethics Gates (`data/validation.py`)

Before any ingested DataFrame is saved to `data/processed/<city>.parquet`, two validation functions act as hard circuit breakers:

1. **`validate_raw_source_schema(df, expected_columns, city)`:**
   - **PII / Ethics Guard:** Checks if any column matches `FORBIDDEN_PII_COLUMNS` (`person_id`, `suspect_name`, `victim_name`, `ssn`, `face_embedding`, `risk_score_person`, etc.) and raises `SchemaDriftError` immediately if found.
   - **Schema-Drift Guard:** Checks that all expected raw source columns exist. When an agency renames columns (as LAPD did on 7 March 2024 switching from UCR to NIBRS), ingestion fails loudly instead of silently writing corrupted zeros.
2. **`validate_canonical_dataframe(df, expected_city)`:**
   - Verifies all 7 `CANONICAL_COLUMNS` are present, zero `NaN` values exist, no `incident_count < 0`, all `crime_family` values are allowed, and `city` matches `expected_city`.

---

## 3. Why `.parquet` Instead of `.csv`?

| Property | `.csv` | `.parquet` |
| :--- | :--- | :--- |
| **Layout** | Row-by-row plain text | Column-by-column binary with compression |
| **Data types** | Lost on save (dates & `"08"` become ambiguous strings) | Preserved (`date`, `int64`, `string`) |
| **File size (Chicago 98k rows)** | Several MBs | **~186 KB** |
| **Read speed** | Slow text parsing | Milliseconds (supports reading selected columns only) |

Keeping raw quarterly pulls in `data/raw/<city>/` and normalized tables in `data/processed/<city>.parquet` follows the classic **raw (immutable) -> processed (clean schema)** pattern: if you tweak `chicago_iucr.csv`, you can re-normalize from cached raw files in seconds without re-querying Chicago's API.

---

## 4. Practical `pandas` Crash Course on Real Chicago Data

Think of a `pandas.DataFrame` as an in-memory SQL table. First pull Chicago data (`uvx dvc pull ingest_chicago`), then run this snippet to explore the real table:

```bash
uv run python -c "
import pandas as pd

df = pd.read_parquet('data/processed/chicago.parquet')
print('Shape (rows, cols):', df.shape)
print('Dtypes:\n', df.dtypes)
print('\nFirst 3 rows:\n', df.head(3))

# Filter to Loop (area_id == '32') and property crime
loop_prop = df[(df['area_id'] == '32') & (df['crime_family'] == 'property')]
print('\nLoop property weeks:', len(loop_prop), '| avg/week:', round(loop_prop['incident_count'].mean(), 2))

# SQL-style GROUP BY: top 5 areas by total reported incidents
top5 = (
    df.groupby(['area_id', 'area_name'], as_index=False)['incident_count']
    .sum()
    .sort_values('incident_count', ascending=False)
    .head(5)
)
print('\nTop 5 areas:\n', top5.to_string(index=False))
"
```

### Common `pandas` Traps to Watch For
- **`.astype(str)` turns `None`/`NaN` into `"None"`/`"nan"`:** That is why `base.py` explicitly excludes `"none"`, `"null"`, and `"nan"` after string conversion.
- **Filtering returns a view:** Use `.copy()` before mutating a filtered DataFrame so pandas does not trigger `SettingWithCopyWarning`.
- **Missing weeks in sparse series:** If Area 9 had 0 `drugs` incidents during a week, that row simply does not exist in grouped counts! Chapter 03 shows why `features/builder.py` fills missing grid cells with `0` before computing lags.

---

## 5. How Git, DVC, and DagsHub Fit Together

Git is built for source code, not multi-megabyte binary datasets or `.pkl` files. **DVC (Data Version Control)** bridges that gap:

- **GitHub (Git):** Stores code, YAML configs, tests, `dvc.yaml`, `params.yaml`, and **`dvc.lock`** (a tiny ~1 KB YAML file containing the exact MD5 hash of each dataset and model).
- **DagsHub (DVC Remote):** Stores the actual binary `.parquet` and `.pkl` files indexed by those MD5 hashes.

### `dvc.yaml`, `params.yaml`, and `dvc.lock`

1. **`params.yaml`** stores pipeline knobs (`ingest.start_date`, `ingest.end_date`, `train.model_name`).
2. **`dvc.yaml`** declares stages (`ingest_chicago` -> `train_chicago`) with explicit `deps` (code + config files), `params`, `outs` (cached by DVC, ignored by Git), and `metrics` (`metadata.json` with `cache: false`, meaning Git tracks `metadata.json` directly so PRs can diff MAE scores!).
3. Running **`uvx dvc repro <stage>`** checks MD5 hashes of every dependency and parameter:
   - If unchanged -> DVC skips re-running that stage.
   - If changed -> DVC re-runs only affected stages and updates **`dvc.lock`**.

### Everyday DVC Commands

```bash
# 1. One-time local credential setup (--local writes to .dvc/config.local, NEVER committed to Git!)
uvx dvc remote modify origin --local auth basic
uvx dvc remote modify origin --local user <dagshub-username>
uvx dvc remote modify origin --local password <dagshub-token>

# 2. Pull the latest Stage 1 dataset after git pull
uvx dvc pull ingest_chicago

# 3. Run or reproduce Stage 1 and upload new data to DagsHub
uvx dvc repro ingest_chicago
uvx dvc push ingest_chicago
```

*(Note: Never pass DagsHub passwords/tokens to `dvc remote modify` without `--local`, otherwise credentials are written into `.dvc/config` which is tracked by Git.)*
