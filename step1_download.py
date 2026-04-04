"""
STEP 1 — Download datasets from Kaggle
=======================================
Run this ONCE. It downloads 3 real Indian property datasets.

Usage:
    pip install kaggle pandas
    python step1_download.py
"""

import os
import json
import zipfile
import pandas as pd

# ─── Set Kaggle credentials ───────────────────────────────────────────────────
os.environ["KAGGLE_USERNAME"] = "marvinpatel01"
os.environ["KAGGLE_KEY"]      = "KGAT_ae586b18357c4b38a06203c62edb03e1"

# Also write kaggle.json so the CLI works
kaggle_dir = os.path.expanduser("~/.kaggle")
os.makedirs(kaggle_dir, exist_ok=True)
with open(os.path.join(kaggle_dir, "kaggle.json"), "w") as f:
    json.dump({
        "username": "marvinpatel01",
        "key":      "KGAT_ae586b18357c4b38a06203c62edb03e1"
    }, f)
os.chmod(os.path.join(kaggle_dir, "kaggle.json"), 0o600)
print("✅ Kaggle credentials set")

import kaggle

print("✅ Kaggle API authenticated")

# ─── Datasets to download ─────────────────────────────────────────────────────
DATASETS = [
    {
        "id":   "ankushpanday1/india-house-price-prediction",
        "name": "India House Price Prediction",
        "dir":  "data/raw/india_house"
    },
    {
        "id":   "ruchi798/housing-prices-in-metropolitan-areas-of-india",
        "name": "Housing Prices in Metropolitan Areas",
        "dir":  "data/raw/metro_areas"
    },
    {
        "id":   "mohamedtalhaoukal/india-real-estate-dataset",
        "name": "India Real Estate Dataset",
        "dir":  "data/raw/real_estate"
    },
]

os.makedirs("data/raw", exist_ok=True)

for ds in DATASETS:
    print(f"\n📥 Downloading: {ds['name']}...")
    os.makedirs(ds["dir"], exist_ok=True)
    try:
        kaggle.api.dataset_download_files(
            ds["id"],
            path=ds["dir"],
            unzip=True,
            quiet=False
        )
        # List what was downloaded
        files = os.listdir(ds["dir"])
        print(f"   ✅ Downloaded {len(files)} files: {files}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

print("\n✅ All downloads complete!")
print("\n📋 Next: run  python step2_explore.py  to see the data structure")