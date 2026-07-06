import os
import numpy as np

from src.feature_extraction import extract_features


emotion_map = {

    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"

}


def load_dataset(data_path):

    X = []

    y = []

    print("Loading dataset...")

    for actor_folder in sorted(os.listdir(data_path)):

        actor_path = os.path.join(data_path, actor_folder)

        if not os.path.isdir(actor_path):
            continue

        for file in sorted(os.listdir(actor_path)):

            if file.endswith(".wav"):

                file_path = os.path.join(actor_path, file)

                emotion_code = file.split("-")[2]

                emotion = emotion_map[emotion_code]

                features = extract_features(file_path)

                X.append(features)

                y.append(emotion)

    print("Dataset loaded!")

    return np.array(X), np.array(y)