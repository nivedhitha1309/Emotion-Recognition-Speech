import os
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data_loader import load_dataset
from src.model import build_model
from src.utils import save_label_encoder


# ==========================================================
# Dataset Path
# ==========================================================

DATA_PATH = r"D:\Internship_2\Emotion-Recognition-Speech\dataset\RAVDESS-Emotional-Speech-Audio"


# ==========================================================
# Load Dataset
# ==========================================================

X, y = load_dataset(DATA_PATH)

print("Samples:", len(X))


# ==========================================================
# Encode Labels
# ==========================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


# ==========================================================
# Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=0.2,
    random_state=42,
    stratify=y_encoded

)


# ==========================================================
# Build Model
# ==========================================================

model = build_model(len(label_encoder.classes_))


# ==========================================================
# Train Model
# ==========================================================

print("\nTraining model...\n")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_test, y_test),

    epochs=50,
    batch_size=32

)


# ==========================================================
# Evaluate
# ==========================================================

loss, accuracy = model.evaluate(X_test, y_test)

print(f"\nTest Accuracy: {accuracy:.4f}")


# ==========================================================
# Save Model
# ==========================================================

# ==========================================================
# 10. SAVE MODEL
# ==========================================================

os.makedirs("models", exist_ok=True)

model.save("models/emotion_model.keras")

with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("\nModel saved successfully!")

# ==========================================================
# Save Accuracy Graph
# ==========================================================

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy")

plt.legend()

plt.savefig("models/training_accuracy.png")

plt.close()

print("Training graph saved!")