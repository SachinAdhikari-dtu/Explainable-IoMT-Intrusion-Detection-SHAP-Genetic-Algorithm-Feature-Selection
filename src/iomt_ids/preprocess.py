"""Clean CICIDS2017 and create the train/test split.

Run from the repository root:  python src/iomt_ids/preprocess.py
"""
import gc
import glob
import os
import pickle
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ZIP_FILE = "data/archive.zip"
EXTRACT_DIR = "data/cicids2017_raw"
OUTPUT_PKL = "data/ml_ready_data.pkl"
TEST_SIZE = 0.30
RANDOM_STATE = 42


def extract_zip(zip_path, extract_dir):
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print(f"[1] Extracted '{zip_path}' -> '{extract_dir}'")


def load_and_clean_file(filepath):
    df = pd.read_csv(filepath, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.replace("\ufffd", "-", regex=False)

    float_cols = df.select_dtypes(include=[np.float64]).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    for c in df.select_dtypes(include=[np.int64]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")

    before = len(df)
    df = df.drop_duplicates()
    print(f"    {os.path.basename(filepath)}: {before} -> {len(df)} rows")
    return df


def merge_all_csvs(extract_dir):
    files = sorted(glob.glob(os.path.join(extract_dir, "*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(extract_dir, "**", "*.csv"), recursive=True))
    print(f"[2] Found {len(files)} CSV files")

    frames = [load_and_clean_file(f) for f in files]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    del frames
    gc.collect()

    before = len(combined)
    combined = combined.drop_duplicates()
    print(f"[2] Global dedup: {before} -> {len(combined)} rows")
    return combined


def clean_inf_nan(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna()
    print(f"[3] Dropped inf/NaN rows: {before} -> {len(df)}")
    return df


def remove_useless_columns(df):
    nunique = df.nunique()
    zero_var = [c for c in nunique[nunique <= 1].index if c != "Label"]
    df = df.drop(columns=zero_var)

    seen, duplicates = {}, []
    for c in df.select_dtypes(include=[np.number]).columns:
        key = pd.util.hash_pandas_object(df[c]).sum()
        if key in seen and df[c].equals(df[seen[key]]):
            duplicates.append(c)
        else:
            seen[key] = c
    df = df.drop(columns=duplicates)

    print(f"[4] Dropped {len(zero_var)} constant and {len(duplicates)} duplicate columns")
    return df


def main():
    extract_zip(ZIP_FILE, EXTRACT_DIR)
    df = merge_all_csvs(EXTRACT_DIR)
    df = clean_inf_nan(df)
    df = remove_useless_columns(df)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Label"])
    X = df.drop(columns=["Label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[5] Train: {X_train.shape}, Test: {X_test.shape}")

    with open(OUTPUT_PKL, "wb") as f:
        pickle.dump(
            {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "label_encoder": encoder,
                "feature_names": list(X.columns),
            },
            f,
        )
    print(f"[6] Saved '{OUTPUT_PKL}'")


if __name__ == "__main__":
    main()
