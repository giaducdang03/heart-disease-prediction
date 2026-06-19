"""
HW3 - Heart Disease Prediction Web App (Streamlit)
==================================================
Left  : 13 raw clinical input fields.
Right : "Model Predictions Overview" bar chart + accuracy of every model.

The models were trained on SCALED data (see hw3_train.py). This app accepts
RAW clinical values, applies the exact same scaling that produced Data_raw
(recovered in scaler_params.json), then feeds the kept models. No retraining.

Run:
    streamlit run hw3.py
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_PATH = os.path.join(HERE, "models.joblib")
SCALER_PATH = os.path.join(HERE, "scaler_params.json")
DATA_DIR = os.path.join(HERE, "Data_raw")

# Feature order the models were trained with
FEATURES = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]

CLASS_NAMES = {0: "No Heart Disease", 1: "Heart Disease"}
COLOR_OK = "#2e7d32"      # green  -> No Heart Disease
COLOR_RISK = "#c62828"    # red    -> Heart Disease


# --------------------------------------------------------------------------
# Loading (cached) + preprocessing
# --------------------------------------------------------------------------
def _train_payload():
    """Train all models from Data_raw (fallback when models.joblib is absent
    or was pickled with an incompatible library version, e.g. on the cloud)."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                                  GradientBoostingClassifier, VotingClassifier)
    from sklearn.metrics import accuracy_score

    def load_xy(name):
        df = pd.read_csv(os.path.join(DATA_DIR, name))
        return df[FEATURES].copy(), df["target"].astype(int)

    X_tr, y_tr = load_xy("raw_train.csv")
    X_te, y_te = load_xy("raw_test.csv")

    base = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "k-NN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        base["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.1,
                                        max_depth=3, eval_metric="logloss",
                                        random_state=42)
    except Exception:
        pass

    fitted, acc = {}, {}
    for name, m in base.items():
        m.fit(X_tr, y_tr)
        fitted[name] = m
        acc[name] = accuracy_score(y_te, m.predict(X_te))

    ens = VotingClassifier(estimators=list(base.items()), voting="soft")
    ens.fit(X_tr, y_tr)
    fitted["Ensemble (Soft Voting)"] = ens
    acc["Ensemble (Soft Voting)"] = accuracy_score(y_te, ens.predict(X_te))

    return {"models": fitted, "features": FEATURES, "accuracy": acc}


@st.cache_resource
def load_artifacts():
    # Models: load the pre-trained file, else retrain from Data_raw.
    try:
        payload = joblib.load(MODELS_PATH)
    except Exception:
        payload = _train_payload()
    # Scaler params (plain JSON -> always version-safe).
    with open(SCALER_PATH, "r") as f:
        scaler = json.load(f)
    return payload, scaler


def scale_value(col, raw, scaler):
    p = scaler[col]
    if p["type"] == "standard":
        return (raw - p["mean"]) / p["std"]
    # min-max
    rng = p["max"] - p["min"]
    return 0.0 if rng == 0 else (raw - p["min"]) / rng


def build_scaled_row(raw_dict, scaler):
    """raw input dict -> single-row DataFrame in FEATURES order, scaled."""
    row = {c: scale_value(c, float(raw_dict[c]), scaler) for c in FEATURES}
    return pd.DataFrame([row], columns=FEATURES)


# --------------------------------------------------------------------------
# Example patients (raw clinical values)
# --------------------------------------------------------------------------
EXAMPLES = {
    "Example 1 (No Heart Disease)": dict(
        age=58, sex=1, cp=2, trestbps=130, chol=250, fbs=0, restecg=1,
        thalach=150, exang=0, oldpeak=1.0, slope=1, ca=0, thal=3,
    ),
    "Example 2 (Heart Disease)": dict(
        age=63, sex=1, cp=4, trestbps=145, chol=233, fbs=1, restecg=2,
        thalach=108, exang=1, oldpeak=2.3, slope=2, ca=3, thal=7,
    ),
}


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="Heart Disease Prediction", layout="wide")
st.title("❤️ Heart Disease Prediction — Web App Demo")

payload, scaler = load_artifacts()
models = payload["models"]
accuracy = payload["accuracy"]

left, right = st.columns([1, 1.3], gap="large")

# ---------------------------- LEFT: inputs --------------------------------
with left:
    st.subheader("📝 Enter Patient Features")

    example_choice = st.selectbox(
        "Select Example Patient",
        ["(manual input)"] + list(EXAMPLES.keys()),
    )
    ex = EXAMPLES.get(example_choice, {})

    def dv(key, default):
        return ex.get(key, default)

    r1 = st.columns(4)
    age = r1[0].number_input("age (years)", 1, 120, int(dv("age", 58)))
    sex = r1[1].selectbox("sex (0=female, 1=male)", [0, 1],
                          index=[0, 1].index(int(dv("sex", 1))))
    cp = r1[2].selectbox("cp (chest pain type 1..4)", [1, 2, 3, 4],
                         index=[1, 2, 3, 4].index(int(dv("cp", 2))))
    trestbps = r1[3].number_input("trestbps (resting BP mmHg)", 80, 220,
                                  int(dv("trestbps", 130)))

    r2 = st.columns(4)
    chol = r2[0].number_input("chol (serum cholesterol mg/dl)", 100, 600,
                              int(dv("chol", 250)))
    fbs = r2[1].selectbox("fbs (>120 mg/dl? 1/0)", [0, 1],
                          index=[0, 1].index(int(dv("fbs", 0))))
    restecg = r2[2].selectbox("restecg (0..2)", [0, 1, 2],
                              index=[0, 1, 2].index(int(dv("restecg", 1))))
    thalach = r2[3].number_input("thalach (max heart rate)", 60, 230,
                                 int(dv("thalach", 150)))

    r3 = st.columns(4)
    exang = r3[0].selectbox("exang (exercise angina 1/0)", [0, 1],
                            index=[0, 1].index(int(dv("exang", 0))))
    oldpeak = r3[1].number_input("oldpeak (ST depression)", 0.0, 7.0,
                                 float(dv("oldpeak", 1.0)), step=0.1)
    slope = r3[2].selectbox("slope (1..3)", [1, 2, 3],
                            index=[1, 2, 3].index(int(dv("slope", 1))))
    ca = r3[3].selectbox("ca (major vessels 0..3)", [0, 1, 2, 3],
                         index=[0, 1, 2, 3].index(int(dv("ca", 0))))

    thal = st.selectbox("thal (3=normal, 6=fixed, 7=reversible)", [3, 6, 7],
                        index=[3, 6, 7].index(int(dv("thal", 3))))

    predict = st.button("🔍 Predict", type="primary", use_container_width=True)

raw_input = dict(
    age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
    restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
    slope=slope, ca=ca, thal=thal,
)

# ---------------------------- RIGHT: results ------------------------------
with right:
    st.subheader("📊 Model Predictions Overview")

    if not predict:
        st.info("Enter patient features on the left and press **Predict**.")
    else:
        X = build_scaled_row(raw_input, scaler)

        names, confidences, colors, labels, rows = [], [], [], [], []
        for name, model in models.items():
            proba = model.predict_proba(X)[0]
            pred = int(np.argmax(proba))
            conf = float(proba[pred])
            names.append(name)
            confidences.append(conf)
            labels.append(pred)
            colors.append(COLOR_RISK if pred == 1 else COLOR_OK)
            rows.append({
                "Model": name,
                "Prediction": CLASS_NAMES[pred],
                "Confidence": f"{conf:.0%}",
                "Test Accuracy": f"{accuracy.get(name, float('nan')):.1%}",
            })

        # --- bar chart (mirrors the screenshot) ---
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(range(len(names)), confidences, color=colors,
                      edgecolor="black", width=0.7)
        # highlight the ensemble bar
        for i, n in enumerate(names):
            if "Ensemble" in n:
                bars[i].set_edgecolor("black")
                bars[i].set_linewidth(2.5)
        for i, (b, conf, pred) in enumerate(zip(bars, confidences, labels)):
            ax.text(b.get_x() + b.get_width() / 2, conf + 0.02, f"{conf:.0%}",
                    ha="center", va="bottom", fontsize=9)
            ax.text(b.get_x() + b.get_width() / 2, 0.04, CLASS_NAMES[pred],
                    ha="center", va="bottom", rotation=90, fontsize=8,
                    color="white", fontweight="bold")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Prediction Confidence")
        ax.set_xlabel("Model")
        ax.set_title("Model Predictions")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        st.pyplot(fig)

        # --- ensemble headline result ---
        ens = "Ensemble (Soft Voting)"
        if ens in models:
            ep = models[ens].predict_proba(X)[0]
            epred = int(np.argmax(ep))
            if epred == 1:
                st.error(f"🩺 **Ensemble prediction: {CLASS_NAMES[1]}** "
                         f"(confidence {ep[epred]:.0%})")
            else:
                st.success(f"🩺 **Ensemble prediction: {CLASS_NAMES[0]}** "
                           f"(confidence {ep[epred]:.0%})")

        # --- per-model table with accuracy ---
        st.markdown("#### Per-model details")
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     use_container_width=True)

# ---------------------------- accuracy footer -----------------------------
st.divider()
st.caption("Model test-set accuracy (trained on scaled Data_raw):")
acc_cols = st.columns(len(accuracy))
for c, (name, a) in zip(acc_cols, accuracy.items()):
    c.metric(name, f"{a:.1%}")
