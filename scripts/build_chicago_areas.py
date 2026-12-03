from pathlib import Path

import httpx
import pandas as pd

URL = "https://data.cityofchicago.org/resource/igwz-8jzy.json"
OUTPUT = Path("configs/maps/chicago_areas.csv")

params = {
    "$select": "area_numbe,community",
    "$limit": 100,
}

response = httpx.get(URL, params=params, timeout=15)
response.raise_for_status()
rows = response.json()

NAME_FIXES = {
    "OHARE": "O'Hare",
    "MCKINLEY PARK": "McKinley Park",
}

df = pd.DataFrame(rows)
df["area_id"] = df["area_numbe"].astype(int)
df["area_name"] = (
    df["community"].str.strip().str.upper().map(lambda n: NAME_FIXES.get(n, n.title()))
)

df = df.sort_values("area_id")
df["area_id"] = df["area_id"].astype(str)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df[["area_id", "area_name"]].to_csv(OUTPUT, index=False)

print(df[["area_id", "area_name"]].head())
print(f"{len(df)} zones écrites")
