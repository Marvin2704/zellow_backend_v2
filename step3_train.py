"""
STEP 3 — Train XGBoost models from real Kaggle Metro Area data
===============================================================
Uses Metro Areas dataset (Dataset 2) only — has REAL locality names.
Confirmed columns from debug:
  Mumbai.csv  → Price, Area, Location, No. of Bedrooms
  (same structure for all 6 city files)

Usage:
    python step3_train.py
"""

import os, json, warnings, joblib
import pandas as pd
import numpy as np
from sklearn.pipeline        import Pipeline
from sklearn.compose         import ColumnTransformer
from sklearn.preprocessing   import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics         import mean_absolute_error, r2_score
from xgboost                 import XGBRegressor

warnings.filterwarnings("ignore")
os.makedirs("models",         exist_ok=True)
os.makedirs("data/processed", exist_ok=True)


def safe_float(val):
    try:
        s = str(val).strip().replace(",", "")
        if "-" in s:
            a, b = s.split("-", 1)
            return (float(a) + float(b)) / 2
        return float(s)
    except:
        return np.nan


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD METRO AREA DATA
#  Confirmed columns (from debug_data.py):
#    "Price"          → price in Rupees (e.g. 4850000 = ₹48.5L)
#    "Area"           → sqft
#    "Location"       → locality name (e.g. Kharghar, Andheri)
#    "No. of Bedrooms"→ BHK count
# ═══════════════════════════════════════════════════════════════════════════════
def load_metro_data(folder="data/raw/metro_areas"):
    city_files = {
        "Bangalore": "Bangalore.csv",
        "Chennai":   "Chennai.csv",
        "Delhi":     "Delhi.csv",
        "Hyderabad": "Hyderabad.csv",
        "Kolkata":   "Kolkata.csv",
        "Mumbai":    "Mumbai.csv",
    }

    frames = []

    for city, fname in city_files.items():
        fpath = os.path.join(folder, fname)
        if not os.path.exists(fpath):
            print(f"   ⚠️  Missing: {fpath}")
            continue

        df = pd.read_csv(fpath)
        print(f"\n   {fname}: {len(df)} rows")
        print(f"   Columns: {list(df.columns)}")

        # Build output using df index so all columns align correctly
        out = pd.DataFrame(index=df.index)
        out["city"] = city

        # ── Locality ──────────────────────────────────────────────────────────
        # Try each possible column name directly (case-sensitive match first)
        locality_found = False
        for col in ["Location", "Locality", "Area", "Neighbourhood", "Place", "Suburb"]:
            if col in df.columns:
                out["locality"] = df[col].astype(str).str.strip()
                locality_found = True
                print(f"   locality ← '{col}'")
                break
        if not locality_found:
            # case-insensitive fallback
            for col in df.columns:
                if col.lower() in ["location","locality","area","place","suburb"]:
                    out["locality"] = df[col].astype(str).str.strip()
                    locality_found = True
                    print(f"   locality ← '{col}' (fallback)")
                    break
        if not locality_found:
            out["locality"] = city
            print(f"   locality ← city name (no column found)")

        # ── Sqft ──────────────────────────────────────────────────────────────
        sqft_found = False
        for col in ["Area", "Size", "Total_SqFt", "Sqft", "Built_Up_Area", "Carpet_Area"]:
            if col in df.columns:
                out["sqft"] = df[col].apply(safe_float)
                sqft_found = True
                print(f"   sqft ← '{col}'")
                break
        if not sqft_found:
            for col in df.columns:
                if col.lower() in ["area","size","sqft","total_sqft","built_up_area"]:
                    out["sqft"] = df[col].apply(safe_float)
                    sqft_found = True
                    print(f"   sqft ← '{col}' (fallback)")
                    break

        # ── BHK — "No. of Bedrooms" confirmed ────────────────────────────────
        bhk_found = False
        for col in ["No. of Bedrooms", "BHK", "Bedrooms", "Bedroom", "Beds", "Rooms"]:
            if col in df.columns:
                out["bhk"] = pd.to_numeric(df[col], errors="coerce")
                bhk_found = True
                print(f"   bhk ← '{col}'")
                break
        if not bhk_found:
            for col in df.columns:
                if col.lower() in ["no. of bedrooms","bhk","bedrooms","bedroom","beds","rooms"]:
                    out["bhk"] = pd.to_numeric(df[col], errors="coerce")
                    bhk_found = True
                    print(f"   bhk ← '{col}' (fallback)")
                    break

        # ── Price — "Price" confirmed (value in Rupees) ───────────────────────
        price_found = False
        for col in ["Price", "price", "Amount", "Total_Price", "Value"]:
            if col in df.columns:
                raw = df[col].apply(safe_float)
                med = raw.median()
                print(f"   price ← '{col}' | median raw={med:.0f}")
                if med > 1_000_000:
                    out["price_lakh"] = raw / 100_000   # Rupees → Lakh ✅
                    print(f"   price converted: rupees ÷ 100000 → lakh")
                elif med > 100:
                    out["price_lakh"] = raw             # already in lakh
                else:
                    out["price_lakh"] = raw * 100       # crore → lakh
                price_found = True
                break
        if not price_found:
            for col in df.columns:
                if col.lower() in ["price_in_lakhs","price_lakh","price(lakhs)"]:
                    out["price_lakh"] = df[col].apply(safe_float)
                    price_found = True
                    print(f"   price ← '{col}' (fallback)")
                    break

        # ── Bath: not in this dataset, fill from BHK after merge ─────────────
        out["bath"] = np.nan

        # ── Ensure all columns exist ──────────────────────────────────────────
        for col in ["city","locality","sqft","bhk","bath","price_lakh"]:
            if col not in out.columns:
                out[col] = np.nan

        out = out[["city","locality","sqft","bhk","bath","price_lakh"]]

        # Check what we got before dropping
        print(f"   Nulls → sqft:{out['sqft'].isna().sum()} bhk:{out['bhk'].isna().sum()} price:{out['price_lakh'].isna().sum()}")

        before = len(out)
        out = out.dropna(subset=["sqft","bhk","price_lakh"])
        print(f"   Rows: {before} → {len(out)} after dropna")

        frames.append(out)

    if not frames:
        print("❌ No data loaded at all!")
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  CLEAN MASTER DATASET
# ═══════════════════════════════════════════════════════════════════════════════
def clean(master):
    print(f"\n📊 Rows before cleaning: {len(master)}")

    for col in ["sqft","bhk","bath","price_lakh"]:
        master[col] = pd.to_numeric(master[col], errors="coerce")

    master = master.dropna(subset=["sqft","bhk","price_lakh"])
    print(f"   After dropna:        {len(master)}")

    # Sensible filters
    master = master[
        (master["sqft"]       >= 100)   & (master["sqft"]       <= 50_000) &
        (master["bhk"]        >= 1)     & (master["bhk"]        <= 10)     &
        (master["price_lakh"] >= 1)     & (master["price_lakh"] <= 100_000)
    ]
    print(f"   After range filter:  {len(master)}")

    # Fill missing bath from BHK
    master["bath"] = master["bath"].fillna(master["bhk"]).clip(1, 10)

    # Clean locality
    master["locality"] = (
        master["locality"].fillna("Unknown")
        .astype(str).str.strip()
        .replace({"nan":"Unknown","":"Unknown"})
    )

    print(f"\n🏙️  Records per city:")
    for city, cnt in master["city"].value_counts().items():
        print(f"   {city:<15} {cnt:>6} records")

    master.to_csv("data/processed/master.csv", index=False)
    print(f"\n✅ Master saved → data/processed/master.csv")
    return master


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAIN ONE XGBoost MODEL PER CITY
# ═══════════════════════════════════════════════════════════════════════════════
def train_city(city, df_city):
    print(f"\n{'─'*50}")
    print(f"🔧 Training: {city}  ({len(df_city)} records)")

    if len(df_city) < 30:
        print(f"   ⚠️  Skipping — need ≥30 records")
        return None

    X = df_city[["locality","sqft","bhk","bath"]]
    y = df_city["price_lakh"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("loc", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["locality"])
        ], remainder="passthrough")),
        ("xgb", XGBRegressor(
            n_estimators=300, learning_rate=0.08,
            max_depth=6, subsample=0.8,
            colsample_bytree=0.8, random_state=42, verbosity=0,
        ))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)
    print(f"   MAE: ₹{mae:.2f}L   R²: {r2:.3f}")

    localities = sorted(df_city["locality"].dropna().unique().tolist())
    path = f"models/model_{city.lower().replace(' ','_')}.pkl"
    joblib.dump({
        "model":      pipe,
        "city":       city,
        "localities": localities,
        "mae":        round(mae, 2),
        "r2":         round(r2,  3),
        "records":    len(df_city),
    }, path)
    print(f"   ✅ Saved → {path}  ({len(localities)} localities)")
    return pipe


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("📥 Loading Metro Areas data...")
    raw    = load_metro_data()
    master = clean(raw)

    if len(master) == 0:
        print("❌ No data after cleaning — check debug_data.py output")
        return

    print("\n" + "="*50)
    print("TRAINING XGBoost — ONE MODEL PER CITY")
    print("="*50)

    results = {}
    for city in sorted(master["city"].unique()):
        df_city = master[master["city"] == city].copy()
        model   = train_city(city, df_city)
        if model:
            results[city] = {
                "localities": sorted(df_city["locality"].dropna().unique().tolist()),
                "records":    len(df_city),
            }

    with open("models/city_config.json","w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "="*50)
    print("TRAINING COMPLETE")
    print("="*50)
    for city, info in results.items():
        print(f"  ✅ {city:<15} {info['records']:>5} records  {len(info['localities'])} localities")
    print(f"\n✅ Saved city_config.json")
    print(f"📋 Next: python step4_verify.py")

if __name__ == "__main__":
    main()