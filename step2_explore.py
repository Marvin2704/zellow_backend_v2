"""
STEP 2 — Explore downloaded datasets
======================================
Run this after step1_download.py completes.
Shows you exactly what columns each dataset has.

Usage:
    python step2_explore.py
"""

import os
import pandas as pd

def explore_folder(folder):
    """Find and display all CSV files in a folder."""
    if not os.path.exists(folder):
        print(f"  ⚠️  Folder not found: {folder}")
        return

    csv_files = []
    for root, dirs, files in os.walk(folder):
        for f in files:
            if f.endswith(".csv"):
                csv_files.append(os.path.join(root, f))

    if not csv_files:
        print(f"  ⚠️  No CSV files found in {folder}")
        # Show what IS there
        all_files = []
        for root, dirs, files in os.walk(folder):
            for f in files:
                all_files.append(os.path.join(root, f))
        print(f"  Found these files: {all_files}")
        return

    for csv_path in csv_files:
        print(f"\n  📄 File: {csv_path}")
        try:
            df = pd.read_csv(csv_path, nrows=5)
            print(f"  Shape:   {df.shape[0]} rows × {df.shape[1]} columns")
            print(f"  Columns: {list(df.columns)}")
            print(f"  Sample:")
            print(df.head(3).to_string())
            print()
        except Exception as e:
            print(f"  ❌ Could not read: {e}")


print("=" * 70)
print("DATASET EXPLORATION REPORT")
print("=" * 70)

folders = [
    ("India House Price Prediction",         "data/raw/india_house"),
    ("Housing Prices — Metro Areas",         "data/raw/metro_areas"),
    ("India Real Estate Dataset",            "data/raw/real_estate"),
]

for name, folder in folders:
    print(f"\n{'─'*60}")
    print(f"📦 {name}")
    print(f"{'─'*60}")
    explore_folder(folder)

print("\n" + "=" * 70)
print("✅ Exploration complete!")
print("📋 Next: run  python step3_train.py  to train models")
print("=" * 70)