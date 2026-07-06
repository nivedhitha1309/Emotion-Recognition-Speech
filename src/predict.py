import numpy as np
from tensorflow.keras.models import load_model

from src.feature_extraction import extract_features
from src.utils import load_label_encoder


# Load model only once (faster)
model = load_model("models/emotion_model.keras")
label_encoder = load_label_encoder("models/label_encoder.pkl")


def predict_emotion(audio_path):
    """
    Predict emotion from an audio file.

    Returns:
        emotion (str)
        confidence (float)
        probabilities (numpy array)
    """

    # Extract MFCC features
    features = extract_features(audio_path)

    # Reshape for prediction
    features = np.expand_dims(features, axis=0)

    # Predict probabilities
    probabilities = model.predict(features, verbose=0)[0]

    # Get highest probability
    predicted_class = np.argmax(probabilities)

    # Convert class number to emotion name
    emotion = label_encoder.inverse_transform([predicted_class])[0]

    # Confidence score
    confidence = float(probabilities[predicted_class])

    return emotion, confidence, probabilities