import streamlit as st
import joblib, pickle
from pathlib import Path

st.set_page_config(page_title="Tweet Toxicity Predictor", layout="centered")

st.title("Tweet Toxicity Predictor")

MODEL_PATH = Path(__file__).with_name("dt_pipeline.pkl")

with open(MODEL_PATH, "rb") as f:
    try:
        model = joblib.load(f)
    except Exception:
        f.seek(0)
        model = pickle.load(f)

tweet = st.text_input("Enter Tweet")

if st.button("Predict"):
    if tweet.strip():
        result = model.predict([tweet])[0]
        if result == 0:
            st.success("Non-Toxic Tweet")
        else:
            st.err
