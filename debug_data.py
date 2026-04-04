"""
Run this to see exactly why rows are being dropped.
python debug_data.py
"""
import pandas as pd
import numpy as np
import os

def safe_float(val):
    try:
        s = str(val).strip().replace(",", "")
        if "-" in s:
            parts = s.split("-")
            return (float(parts[0]) + float(parts[1])) / 2
        return float(s)
    except:
        return np.nan

folder = "data/raw/metro_areas"
city_files = {
    "Bangalore": "Bangalore.csv",
    "Chennai":   "Chennai.csv",
    "Delhi":     "Delhi.csv",
    "Hyderabad": "Hyderabad.csv",
    "Kolkata":   "Kolkata.csv",
    "Mumbai":    "Mumbai.csv",
}

for city, fname in city_files.items():
    fpath = os.path.join(folder, fname)
    if not os.path.exists(fpath):
        print(f"❌ Missing: {fname}")
        continue

    df = pd.read_csv(fpath)
    cols = {c.lower().strip().replace(" ","_"): c for c in df.columns}

    print(f"\n{'='*50}")
    print(f"City: {city}  |  Rows: {len(df)}")
    print(f"All columns: {list(df.columns)}")

    # Show sqft column
    for k in ["area","size","total_sqft","sqft"]:
        if k in cols:
            print(f"  sqft col '{cols[k]}': sample = {df[cols[k]].head(3).tolist()}")
            raw = df[cols[k]].apply(safe_float)
            print(f"  sqft stats: min={raw.min()}, max={raw.max()}, nulls={raw.isna().sum()}")
            break

    # Show bhk column
    for k in ["no._of_bedrooms","bhk","bedrooms","bedroom"]:
        if k in cols:
            print(f"  bhk col '{cols[k]}': sample = {df[cols[k]].head(3).tolist()}")
            raw = pd.to_numeric(df[cols[k]], errors="coerce")
            print(f"  bhk stats: min={raw.min()}, max={raw.max()}, nulls={raw.isna().sum()}")
            break

    # Show price column
    for k in ["price","price_in_lakhs","amount","value"]:
        if k in cols:
            print(f"  price col '{cols[k]}': sample = {df[cols[k]].head(3).tolist()}")
            raw = df[cols[k]].apply(safe_float)
            med = raw.median()
            print(f"  price stats: median={med}, min={raw.min()}, max={raw.max()}, nulls={raw.isna().sum()}")
            if med > 1_000_000:
                converted = raw / 100_000
                print(f"  → Converting rupees to lakh: median=₹{converted.median():.1f}L")
            break

    # Show locality column
    for k in ["location","locality","area"]:
        if k in cols:
            print(f"  locality col '{cols[k]}': sample = {df[cols[k]].head(3).tolist()}")
            break

print("\n✅ Debug complete")