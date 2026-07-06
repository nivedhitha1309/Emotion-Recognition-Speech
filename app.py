# Streamlit app will be implemented here


import streamlit as st
import tempfile
import os
import pandas as pd

from src.predict import predict_emotion
from src.utils import load_label_encoder


# ---------------------------------------
# Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎤",
    layout="centered"
)

# ---------------------------------------
# Sidebar
# ---------------------------------------

st.sidebar.title("📌 About")

st.sidebar.write("""
### Speech Emotion Recognition

This application predicts the emotion present in a speech audio file using a Deep Learning model trained on the RAVDESS dataset.

**Dataset:** RAVDESS

**Model:** Neural Network

**Features:** 40 MFCCs
""")

# ---------------------------------------
# Main Title
# ---------------------------------------

st.title("🎤 Speech Emotion Recognition")

st.write(
    "Upload a **WAV audio file** and click **Predict Emotion**."
)

# ---------------------------------------
# Load Label Encoder
# ---------------------------------------

label_encoder = load_label_encoder("models/label_encoder.pkl")

# ---------------------------------------
# File Upload
# ---------------------------------------

uploaded_file = st.file_uploader(
    "Choose a WAV file",
    type=["wav"]
)

# ---------------------------------------
# Prediction
# ---------------------------------------

if uploaded_file is not None:

    st.audio(uploaded_file)

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:

        tmp.write(uploaded_file.read())

        temp_audio_path = tmp.name

    if st.button("Predict Emotion"):

        emotion, confidence, probabilities = predict_emotion(temp_audio_path)

        st.success(f"### 😊 Predicted Emotion: **{emotion.upper()}**")

        st.info(f"Confidence: **{confidence*100:.2f}%**")

        st.subheader("Prediction Probabilities")

        emotions = label_encoder.classes_

        df = pd.DataFrame({

            "Emotion": emotions,

            "Probability": probabilities

        })

        st.bar_chart(
            df.set_index("Emotion")
        )

        os.remove(temp_audio_path)