
import streamlit as st
import pandas as pd
import numpy as np
import math
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="AI Drilling Optimization", layout="wide")
st.title("🛢️ AI & ML Integrated Drilling Optimization Application (Enhanced)")

st.markdown("""
### Features Added
- Automatic feature selection (3W dataset)
- Confusion matrix & ML metrics
- Real-time streaming simulation
""")

dataset_type = st.sidebar.selectbox(
    "Select Dataset Mode",
    ["Synthetic Drilling Dataset", "3W Real Dataset"]
)

@st.cache_data
def load_synthetic():
    return pd.read_csv("synthetic_drilling.csv", parse_dates=["timestamp"])

@st.cache_data
def load_3w(file):
    return pd.read_csv(file)

# ================= ENGINEERING MODELS =================
def compute_mse(WOB, Torque, RPM, ROP, bit_diam=8.5):
    WOB_lbf = WOB * 1000
    Torque_lbf_ft = Torque * 1000
    v = max(ROP / 60, 1e-6)
    A = math.pi * bit_diam**2 / 4
    return (WOB_lbf / A) + (120 * Torque_lbf_ft * RPM) / (A * v)

# ================= SYNTHETIC MODE =================
if dataset_type == "Synthetic Drilling Dataset":
    st.subheader("🔧 Synthetic Drilling Dataset (Engineering + ML)")
    df = load_synthetic()

    df["MSE"] = df.apply(
        lambda r: compute_mse(r["WOB_klbf"], r["Torque_klbf_ft"], r["RPM"], r["ROP_ftph"]),
        axis=1
    )
    df["BitWear"] = df["MSE"].rolling(30, min_periods=1).mean()

    features = ["WOB_klbf","RPM","Torque_klbf_ft","ROP_ftph","MSE","BitWear"]
    df["Problem"] = (
        (df["BitWear"] > df["BitWear"].quantile(0.97)) |
        (df["ROP_ftph"] < df["ROP_ftph"].quantile(0.03))
    ).astype(int)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(df[features], df["Problem"])
    df["Prediction"] = model.predict(df[features])

    st.line_chart(df.set_index("timestamp")[["MSE","BitWear"]])

# ================= 3W MODE =================
else:
    st.subheader("📊 3W Dataset – ML Abnormal Event Detection")
    uploaded = st.file_uploader("Upload 3W CSV file", type=["csv"])

    if uploaded:
        df = load_3w(uploaded)
        st.dataframe(df.head())

        if "label" not in df.columns:
            st.error("3W file must contain a 'label' column.")
        else:
            X = df.drop(columns=["label"])
            y = df["label"]

            # -------- Automatic Feature Selection --------
            selector_model = RandomForestClassifier(n_estimators=100, random_state=42)
            selector_model.fit(X, y)
            selector = SelectFromModel(selector_model, prefit=True, threshold="median")
            X_selected = selector.transform(X)
            selected_features = X.columns[selector.get_support()]

            st.success(f"Selected Features: {list(selected_features)}")

            # -------- Train ML Model --------
            model = RandomForestClassifier(n_estimators=200, random_state=42)
            model.fit(X_selected, y)
            y_pred = model.predict(X_selected)

            # -------- Metrics --------
            st.subheader("📈 Classification Metrics")
            st.text(classification_report(y, y_pred))

            # -------- Confusion Matrix --------
            cm = confusion_matrix(y, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

            # -------- Real-Time Streaming Simulation --------
            st.subheader("⏱️ Real-Time Streaming Simulation")
            if st.button("Start Streaming"):
                placeholder = st.empty()
                for i in range(min(100, len(df))):
                    row = X_selected[i].reshape(1, -1)
                    pred = model.predict(row)[0]
                    placeholder.write(f"Time step {i} → Predicted state: {pred}")
                    time.sleep(0.05)

            st.download_button(
                "Download Predictions",
                pd.concat([df, pd.Series(y_pred, name="Prediction")], axis=1)
                .to_csv(index=False),
                "3w_predictions.csv"
            )
    else:
        st.info("Upload a CSV file from the 3W dataset.")
