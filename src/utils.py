import pickle


def save_label_encoder(label_encoder, path):
    """
    Save LabelEncoder to disk.
    """
    with open(path, "wb") as file:
        pickle.dump(label_encoder, file)


def load_label_encoder(path):
    """
    Load LabelEncoder from disk.
    """
    with open(path, "rb") as file:
        return pickle.load(file)