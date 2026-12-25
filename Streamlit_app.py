
import sys
import time
from pathlib import Path

import streamlit as st
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import train_and_benchmark, MODEL_PATH


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        train_and_benchmark()

    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="Multilingual Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Sentiment Analyzer")

st.write(
    "Analyse the sentiment of a text using a machine-learning model."
)

st.info(
    "Current demo model: English-only. "
    "Multilingual performance has not yet been validated."
)

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()

text = st.text_area(
    "Enter your review",
    placeholder="Example: The battery life is excellent!",
    height=150,
)

if st.button("Analyse Sentiment", type="primary"):
    if len(text.strip()) < 2:
        st.warning("Please enter at least two characters.")
    else:
        start_time = time.perf_counter()

        prediction = str(model.predict([text.strip()])[0])

        latency = (time.perf_counter() - start_time) * 1000

        st.subheader("Prediction")

        if prediction == "positive":
            st.success("😊 Positive sentiment")
        elif prediction == "negative":
            st.error("😞 Negative sentiment")
        else:
            st.warning("😐 Neutral sentiment")

        col1, col2 = st.columns(2)

        col1.metric("Predicted label", prediction.title())
        col2.metric("Inference latency", f"{latency:.3f} ms")

st.divider()

st.caption(
    "Built with Python, Streamlit, FastAPI and Scikit-learn."
)
