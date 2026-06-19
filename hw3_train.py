"""
HW3 - Heart Disease Classification: Model Training
==================================================
Train 8 classifiers + a Soft-Voting ensemble on the (already scaled)
heart-disease data in ./Data_raw, evaluate accuracy on validation/test
sets, and persist everything to `models.joblib` so the Streamlit web app
can load the trained models without retraining.

Run:
    python hw3_train.py
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - xgboost optional
    HAS_XGB = False

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "Data_raw")
TRAIN_CSV = os.path.join(DATA_DIR, "raw_train.csv")
VAL_CSV = os.path.join(DATA_DIR, "raw_val.csv")
TEST_CSV = os.path.join(DATA_DIR, "raw_test.csv")
MODELS_PATH = os.path.join(HERE, "models.joblib")

TARGET = "target"
RANDOM_STATE = 42

# Order of the 13 features (matches the web-app input fields)
FEATURES = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_xy(path):
    df = pd.read_csv(path)
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    return X, y


def build_models():
    """Return a dict {name: estimator} of base classifiers."""
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "k-NN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    return models


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def main():
    print("=" * 64)
    print("Loading data from:", DATA_DIR)
    X_train, y_train = load_xy(TRAIN_CSV)
    X_val, y_val = load_xy(VAL_CSV)
    X_test, y_test = load_xy(TEST_CSV)
    print(f"  train: {X_train.shape}   val: {X_val.shape}   test: {X_test.shape}")
    print(f"  features ({len(FEATURES)}): {FEATURES}")
    print(f"  XGBoost available: {HAS_XGB}")
    print("=" * 64)

    models = build_models()

    # Fit every base model and collect accuracies -------------------------
    results = []  # (name, val_acc, test_acc)
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, model.predict(X_val))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        results.append((name, val_acc, test_acc))
        fitted[name] = model

    # Soft-voting ensemble over all base models ---------------------------
    ensemble = VotingClassifier(
        estimators=[(n, m) for n, m in models.items()],
        voting="soft",
    )
    ensemble.fit(X_train, y_train)
    val_acc = accuracy_score(y_val, ensemble.predict(X_val))
    test_acc = accuracy_score(y_test, ensemble.predict(X_test))
    results.append(("Ensemble (Soft Voting)", val_acc, test_acc))
    fitted["Ensemble (Soft Voting)"] = ensemble

    # Report --------------------------------------------------------------
    print("\nAccuracy summary")
    print("-" * 64)
    print(f"{'Model':<26}{'Val Acc':>12}{'Test Acc':>12}")
    print("-" * 64)
    for name, v, t in results:
        print(f"{name:<26}{v:>11.2%}{t:>11.2%}")
    print("-" * 64)

    best = max(results, key=lambda r: r[2])
    print(f"Best on test set: {best[0]}  ({best[2]:.2%})\n")

    print("Detailed report for the Ensemble on the TEST set:")
    y_pred = fitted["Ensemble (Soft Voting)"].predict(X_test)
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3))

    # Persist for the web app --------------------------------------------
    payload = {
        "models": fitted,
        "features": FEATURES,
        # test-set accuracy per model, used by the web app
        "accuracy": {name: t for name, _, t in results},
        "val_accuracy": {name: v for name, v, _ in results},
    }
    joblib.dump(payload, MODELS_PATH)
    print("Saved trained models ->", MODELS_PATH)


if __name__ == "__main__":
    main()
