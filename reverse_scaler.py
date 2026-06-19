"""
Reverse-engineer the exact preprocessing that produced Data_raw/* from the
original raw Cleveland heart-disease values, so the web app can map RAW
clinical inputs -> the scaled space the (already trained) models expect.

Strategy: the transform is per-column and exact. For each column we compute
candidate parameters from the raw Cleveland data and check that the resulting
values, *as a sorted set*, match Data_raw (order-independent, since both hold
the same 303 patients in a different order).
"""
import os
import ssl
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "Data_raw")
RAW_CACHE = os.path.join(HERE, "heart_cleveland_raw.csv")

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEG = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def get_raw():
    if os.path.exists(RAW_CACHE):
        return pd.read_csv(RAW_CACHE)
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.cleveland.data")
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    txt = urllib.request.urlopen(url, context=ctx, timeout=30).read().decode()
    df = pd.read_csv(pd.io.common.StringIO(txt), header=None, names=COLS)
    df = df.replace("?", np.nan)
    for c in COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(RAW_CACHE, index=False)
    return df


def load_scaled():
    parts = [pd.read_csv(os.path.join(DATA_DIR, f))
             for f in ("raw_train.csv", "raw_val.csv", "raw_test.csv")]
    return pd.concat(parts, ignore_index=True)


def main():
    raw = get_raw()
    scaled = load_scaled()
    print("raw shape:", raw.shape, " scaled shape:", scaled.shape)
    print("raw NaNs per col:\n", raw.isna().sum()[raw.isna().sum() > 0].to_dict())

    # Drop rows with missing ca/thal (typical Cleveland cleaning) so counts line up
    raw_clean = raw.dropna().reset_index(drop=True)
    print("raw_clean shape after dropna:", raw_clean.shape)

    print("\n--- NUMERIC columns: recover exact linear transform via sorted regression ---")
    # scaled = (raw - mean)/std is the SAME linear map for every row (the train
    # mean/std are applied to all). The map is monotonic increasing, so the k-th
    # smallest raw pairs with the k-th smallest scaled. Regress to get a,b exactly.
    params = {}
    for col in NUMERIC:
        raw_sorted = np.sort(raw[col].values.astype(float))      # 303 values
        scl_sorted = np.sort(scaled[col].values.astype(float))   # 303 values
        assert len(raw_sorted) == len(scl_sorted)
        a, b = np.polyfit(raw_sorted, scl_sorted, 1)  # scaled = a*raw + b
        std = 1.0 / a
        mean = -b / a
        resid = np.max(np.abs((raw_sorted - mean) / std - scl_sorted))
        params[col] = {"type": "standard", "mean": float(mean), "std": float(std)}
        print(f"  {col:10s} mean={mean:10.4f} std={std:9.4f}  maxerr={resid:.2e}")

    print("\n--- CATEGORICAL columns: recover mapping raw->scaled ---")
    for col in CATEG:
        raw_vals = sorted(raw_clean[col].dropna().unique())
        scaled_vals = sorted(scaled[col].unique())
        # try (x - min)/(max - min) style and label-encode/(n-1)
        rmin, rmax = min(raw_vals), max(raw_vals)
        mapping = {}
        ok_minmax = True
        for rv in raw_vals:
            sv = (rv - rmin) / (rmax - rmin) if rmax > rmin else 0.0
            mapping[rv] = sv
        # verify minmax reproduces the scaled set
        repro = np.sort(raw_clean[col].map(mapping).values)
        tgt = np.sort(scaled[col].values)
        if len(repro) == len(tgt):
            err = np.max(np.abs(repro - tgt))
        else:
            err = float("nan")
        print(f"  {col:10s} raw={raw_vals} -> scaled_unique={[round(v,3) for v in scaled_vals]} "
              f" minmax_maxerr={err:.2e}")
        params[col] = {"type": "minmax", "min": float(rmin), "max": float(rmax),
                       "raw_values": [float(v) for v in raw_vals]}

    import json
    out = os.path.join(HERE, "scaler_params.json")
    with open(out, "w") as f:
        json.dump(params, f, indent=2)
    print("\nSaved ->", out)


if __name__ == "__main__":
    main()
