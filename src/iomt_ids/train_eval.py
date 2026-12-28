"""Unified training and evaluation for SHAP-43 and GA-27 subsets."""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from iomt_ids.config import GA_27_FEATURES, RANDOM_STATE, SHAP_43_FEATURES
from iomt_ids.metrics import summarize_predictions, write_json


def evaluate_subset(name, cols, X_train, y_train, X_test, y_test, max_depth=None, svm_strategy="stratified"):
    sw = compute_sample_weight(class_weight="balanced", y=y_train)
    models = {
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=max_depth if max_depth is not None else 6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=max_depth,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }
    results = {}
    for m_name, clf in models.items():
        t0 = time.perf_counter()
        if m_name == "XGBoost":
            clf.fit(X_train[cols], y_train, sample_weight=sw)
        else:
            clf.fit(X_train[cols], y_train)
        fit_sec = time.perf_counter() - t0
        preds = clf.predict(X_test[cols])
        rec = {"n_features": len(cols), "train_seconds": round(fit_sec, 4), **summarize_predictions(y_test, preds)}
        if hasattr(clf, "predict_proba"):
            try:
                proba = clf.predict_proba(X_test[cols])
                if proba.shape[1] == len(np.unique(y_test)):
                    rec["roc_auc_ovr_macro"] = float(
                        roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
                    )
            except ValueError:
                pass
        results[m_name] = rec

    y_tr, y_te = np.asarray(y_train), np.asarray(y_test)
    n_tr, n_te = min(50_000, len(y_tr)), min(20_000, len(y_te))
    if svm_strategy == "stratified":
        tr_idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=n_tr, random_state=RANDOM_STATE).split(X_train, y_tr))
        te_idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=n_te, random_state=RANDOM_STATE).split(X_test, y_te))
    else:
        rng = np.random.RandomState(RANDOM_STATE)
        tr_idx = rng.choice(len(y_tr), size=n_tr, replace=False)
        te_idx = rng.choice(len(y_te), size=n_te, replace=False)

    svm = SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    svm.fit(X_train.iloc[tr_idx][cols], y_tr[tr_idx])
    svm_sec = time.perf_counter() - t0
    results["SVM"] = {
        "n_features": len(cols),
        "train_rows": int(len(tr_idx)),
        "test_rows": int(len(te_idx)),
        "svm_strategy": svm_strategy,
        "train_seconds": round(svm_sec, 4),
        **summarize_predictions(y_te[te_idx], svm.predict(X_test.iloc[te_idx][cols])),
    }
    return {"subset": name, "models": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ml_ready_data.pkl"))
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--svm-strategy", choices=["stratified", "unstratified"], default="stratified")
    parser.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args()

    with args.data.open("rb") as f:
        bundle = pickle.load(f)

    X_tr, X_te = bundle["X_train"], bundle["X_test"]
    y_tr, y_te = bundle["y_train"], bundle["y_test"]
    write_json(
        args.out,
        {
            "SHAP-43": evaluate_subset("SHAP-43", [c for c in SHAP_43_FEATURES if c in X_tr.columns], X_tr, y_tr, X_te, y_te, args.max_depth, args.svm_strategy),
            "GA-27": evaluate_subset("GA-27", [c for c in GA_27_FEATURES if c in X_tr.columns], X_tr, y_tr, X_te, y_te, args.max_depth, args.svm_strategy),
        },
    )


if __name__ == "__main__":
    main()