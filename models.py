# models.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(input_shape, num_classes, dropout_rate=0.5):
    """
    Modèle CNN pour la classification d'expressions faciales RAF-DB.
    - input_shape : (H, W, C) -> par ex. (48, 48, 3) pour images en niveaux de gris
    - num_classes : nombre de classes (7 pour RAF-DB)
    - dropout_rate : taux de dropout dans la couche dense
    """

    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Bloc 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloc 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloc 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(dropout_rate),

        # Sortie softmax
        layers.Dense(num_classes, activation="softmax"),
    ])

    return model
