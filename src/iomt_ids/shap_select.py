"""SHAP TreeExplainer attribution and proportional V_min feature selection."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from iomt_ids.config import RANDOM_STATE
from iomt_ids.metrics import write_json


def aggregate_shap_values(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.mean([np.abs(np.asarray(sv)).mean(axis=0) for sv in shap_values], axis=0)
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return np.abs(arr).mean(axis=(0, 2))
    return np.abs(arr).mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ml_ready_data.pkl"))
    parser.add_argument("--vmin-ratio", type=float, default=0.12)
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--max-depth", type=int, default=15)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("reports/shap_selected.json"))
    args = parser.parse_args()

    import shap

    with args.data.open("rb") as f:
        bundle = pickle.load(f)

    X_train, y_train = bundle["X_train"], bundle["y_train"]
    features = list(bundle.get("feature_names", X_train.columns))

    rf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train[features], y_train)

    sample = X_train[features].sample(n=min(args.sample, len(X_train)), random_state=RANDOM_STATE)
    scores = aggregate_shap_values(shap.TreeExplainer(rf).shap_values(sample))
    series = pd.Series(scores, index=features).sort_values(ascending=False)

    threshold = float(args.vmin_ratio * series.max())
    selected = series[series >= threshold].index.tolist()

    write_json(
        args.out,
        {
            "vmin_ratio": args.vmin_ratio,
            "threshold": threshold,
            "n_selected": len(selected),
            "selected_features": selected,
            "scores": series.to_dict(),
        },
    )


if __name__ == "__main__":
    main()