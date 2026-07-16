"""
Flight Delay Prediction — Streamlit App
----------------------------------------
Loads the model trained in flight_delay_ML_project.ipynb and serves an
interactive prediction UI.

Required files in the SAME repo/folder as this script:
  - flight_delay_xgb_model.pkl
  - feature_columns.json
  - categorical_columns.json

Run locally:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""

import json
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "flight_delay_xgb_model.pkl"
FEATURE_COLUMNS_PATH = "feature_columns.json"
CATEGORICAL_COLUMNS_PATH = "categorical_columns.json"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(FEATURE_COLUMNS_PATH) as f:
        feature_columns = json.load(f)
    with open(CATEGORICAL_COLUMNS_PATH) as f:
        categorical_columns = json.load(f)
    return model, feature_columns, categorical_columns


def preprocess_for_inference(raw_df, feature_columns, categorical_columns):
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["month"] = df["Date"].dt.month
    df["day"] = df["Date"].dt.day
    df = df.drop(columns=["Date"])

    df_encoded = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)
    return df_encoded


st.set_page_config(page_title="Flight Delay Predictor", page_icon="✈️")
st.title("✈️ Flight Delay Predictor")
st.write("Predicts the probability a flight is delayed 60+ minutes (carrier delay).")

model, feature_columns, categorical_columns = load_artifacts()

with st.form("flight_form"):
    col1, col2 = st.columns(2)
    with col1:
        day_of_week = st.selectbox("Day of Week", [1, 2, 3, 4, 5, 6, 7],
                                    format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d - 1])
        date = st.date_input("Date")
        dep_time = st.number_input("Departure Time (HHMM, e.g. 1830)", min_value=0, max_value=2359, value=1200, step=5)
    with col2:
        airline = st.text_input("Airline code (e.g. DL, AA, UA)", value="DL").upper()
        origin = st.text_input("Origin airport code (e.g. ATL)", value="ATL").upper()
        dest = st.text_input("Destination airport code (e.g. JFK)", value="JFK").upper()

    threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.05)
    submitted = st.form_submit_button("Predict")

if submitted:
    raw_df = pd.DataFrame([{
        "DayOfWeek": day_of_week,
        "Date": date.strftime("%d-%m-%Y"),
        "DepTime": dep_time,
        "Airline": airline,
        "Origin": origin,
        "Dest": dest,
    }])

    X_new = preprocess_for_inference(raw_df, feature_columns, categorical_columns)
    proba = float(model.predict_proba(X_new)[:, 1][0])
    pred = int(proba >= threshold)

    st.metric("Delay probability (60+ min)", f"{proba:.1%}")
    if pred:
        st.error("Prediction: Likely delayed 60+ minutes")
    else:
        st.success("Prediction: Not likely delayed 60+ minutes")
