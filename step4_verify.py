"""
STEP 4 — Verify all trained models
=====================================
Tests every saved model with a sample prediction.
Run this after step3_train.py completes.

Usage:
    python step4_verify.py
"""

import os
import json
import joblib
import pandas as pd

MODELS_DIR = "models"

print("="*60)
print("MODEL VERIFICATION REPORT")
print("="*60)

# Load city config
config_path = os.path.join(MODELS_DIR, "city_config.json")
if not os.path.exists(config_path):
    print("❌ models/city_config.json not found — run step3_train.py first")
    exit(1)

with open(config_path) as f:
    city_config = json.load(f)

print(f"\n✅ Found {len(city_config)} trained cities\n")

all_ok = True

for city, info in city_config.items():
    model_path = os.path.join(MODELS_DIR, f"model_{city.lower().replace(' ','_')}.pkl")

    if not os.path.exists(model_path):
        print(f"❌ {city}: model file missing")
        all_ok = False
        continue

    try:
        saved = joblib.load(model_path)
        model      = saved["model"]
        localities = saved["localities"]
        mae        = saved.get("mae", "?")
        r2         = saved.get("r2", "?")
        records    = saved.get("records", "?")

        # Pick the first locality for a test prediction
        test_locality = localities[0] if localities else "Unknown"

        test_input = pd.DataFrame([{
            "locality": test_locality,
            "sqft":     1200,
            "bhk":      2,
            "bath":     2,
        }])

        prediction = float(model.predict(test_input)[0])
        price_lakh  = round(prediction, 2)
        price_crore = round(prediction / 100, 4)

        print(f"✅ {city}")
        print(f"   Records:     {records}")
        print(f"   MAE:         ₹{mae:.1f}L" if isinstance(mae, float) else f"   MAE: {mae}")
        print(f"   R² Score:    {r2:.3f}" if isinstance(r2, float) else f"   R²: {r2}")
        print(f"   Localities:  {len(localities)} areas")
        print(f"   Test Input:  {test_locality}, 1200sqft, 2BHK, 2Bath")
        print(f"   Prediction:  ₹{price_lakh}L  (₹{price_crore}Cr)")
        print()

    except Exception as e:
        print(f"❌ {city}: Error — {e}")
        all_ok = False

print("="*60)
if all_ok:
    print("✅ ALL MODELS VERIFIED — backend is ready!")
    print("📋 Next: replace main.py with the new multi-city version")
else:
    print("⚠️  Some models had issues — check errors above")
print("="*60)