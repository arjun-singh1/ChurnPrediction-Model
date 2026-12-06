from pathlib import Path
import sys
import json
import joblib
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import preprocess_data
st.set_page_config(page_title="Churn Decision Dashboard", layout="wide")
st.title("Customer Churn Decision Dashboard")
path = ROOT / "models/calibrated_churn.joblib"
if not path.exists():
    st.info("Generate the model with python src/threshold_study.py before launching.")
    st.stop()
@st.cache_resource
def load():
    return joblib.load(path)
bundle = load()
threshold = bundle["threshold"]
st.metric("Selected decision threshold", f"{threshold:.2f}")
st.caption("Upload IBM Telco-format customer records. Scores are calibrated estimates, not treatment effects.")
file = st.file_uploader("Customer CSV", type=["csv"])
if file:
    try:
        df = pd.read_csv(file)
        x, _, _, _ = preprocess_data(df, False, bundle["preprocessor"])
        raw = bundle["model"].predict_proba(x)[:, 1]
        prob = bundle["calibrator"].predict(raw)
        result = pd.DataFrame({"churn_probability": prob, "offer_recommended": prob >= threshold})
        if "customerID" in df:
            result.insert(0, "customerID", df.customerID)
        st.metric("Customers flagged", int(result.offer_recommended.sum()))
        st.dataframe(result)
        st.download_button("Download scores", result.to_csv(index=False), "churn_scores.csv", "text/csv")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Invalid customer data: {exc}")
report = ROOT / "models/threshold_study.json"
if report.exists():
    st.subheader("Held-out evaluation")
    st.json(json.loads(report.read_text()))
st.caption("Financial results are hypothetical and depend on the assumed offer cost, success rate and retained contribution.")
