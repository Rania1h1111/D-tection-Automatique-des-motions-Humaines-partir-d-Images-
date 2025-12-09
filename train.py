# train.py
import os
import random
import collections

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from models import build_cnn_model   # 🔥 IMPORTANT : modèle séparé

# =====================================================
# 1. CHEMINS
# =====================================================

BASE_DIR = r"C:\Users\rania\OneDrive\M1IBD\Recherche BD\CNN_proj"

DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train_labels.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test_labels.csv")

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
SAVE_PATH  = os.path.join(MODELS_DIR, "cnn_rafce.keras")

IMG_HEIGHT = 48
IMG_WIDTH  = 48
BATCH_SIZE = 32
EPOCHS     = 120   

random.seed(42)
np.random.seed(42)

LABEL_TO_EMOTION = {
    "1": "Surprise",
    "2": "Peur",
    "3": "Dégoût",
    "4": "Joie",
    "5": "Tristesse",
    "6": "Colère",
    "7": "Neutre",
}

# =====================================================
# 2. SCAN DU DOSSIER DATASET ET MAPPAGE
# =====================================================
"""
    Cela permet :
    - de vérifier qu’une image existe réellement,
    - de retrouver rapidement chaque image via son nom dans le CSV.
"""
def build_image_mapping(root_dir):
    mapping = {}
    print("=== Construction du mapping images ===")

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                fullpath = os.path.join(dirpath, fname)
                mapping[fname] = fullpath

    print(f"[DEBUG] Nombre d'images valides trouvées : {len(mapping)}")
    return mapping


# =====================================================
# 3. CHARGEMENT CSV + AJOUT DU FILEPATH
# =====================================================
"""
    Charge train_labels.csv et test_labels.csv,
    puis remplace le "filename" par son chemin absolu grâce au mapping créé plus haut.
"""
def load_dataframes():
    print("=== Chargement des CSV ===")

    train_df = pd.read_csv(TRAIN_CSV, header=None, names=["filename", "label"])
    test_df  = pd.read_csv(TEST_CSV, header=None, names=["filename", "label"])

    train_df["label"] = train_df["label"].astype(str)
    test_df["label"]  = test_df["label"].astype(str)

    mapping = build_image_mapping(DATA_DIR)

    def add_paths(df, name):
        df["filepath"] = df["filename"].map(mapping)

        missing = df["filepath"].isna().sum()
        print(f"[DEBUG] {name} : {missing} introuvables")

        df = df[df["filepath"].notna()].reset_index(drop=True)
        return df

    train_df = add_paths(train_df, "train")
    test_df  = add_paths(test_df, "test")

    return train_df, test_df


# =====================================================
# 4. OVERSAMPLING
# =====================================================


def oversample_train_df(train_df):
    """
    Objectif : éviter que le modèle apprenne surtout les classes majoritaires.
    
    Technique :
    - Repérer combien d’images possède la classe majoritaire
    - Dupliquer les classes minoritaires jusqu'à atteindre ce niveau
    """

    counts = train_df["label"].value_counts()
    max_count = counts.max()

    dfs = []

    for label, count in counts.items():

        df_label = train_df[train_df["label"] == label]

        # Nombre de fois à répéter la classe minoritaire
        repeat = int(np.ceil(max_count / count))

        # Duplication des données
        dfs.append(pd.concat([df_label] * repeat, ignore_index=True))

    # On concatène toutes les classes rééquilibrées
    out = pd.concat(dfs, ignore_index=True)

    # Mélange aléatoire
    out = out.sample(frac=1.0, random_state=42).reset_index(drop=True)

    return out


# =====================================================
# 5. CRÉATION DES GÉNÉRATEURS KERAS + DATA AUGMENTATION
# =====================================================

def create_generators(train_df, test_df):
    """
    Génère les images directement depuis les chemins.
    Application de la Data Augmentation pour rendre le modèle plus robuste :
    - rotations légères
    - décalages horizontaux/verticaux
    - zoom
    - retournement horizontal
    """

    datagen = ImageDataGenerator(
        rescale=1/255.0,          # Normalisation des pixels [0-255] → [0-1]
        validation_split=0.1,     # 10% des images pour validation
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )

    # Générateur d’entraînement
    train_gen = datagen.flow_from_dataframe(
        train_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="rgb",         # Images couleurs
        class_mode="categorical", # One-hot encoding
        batch_size=BATCH_SIZE,
        subset="training",
        shuffle=True
    )

    # Générateur de validation
    val_gen = datagen.flow_from_dataframe(
        train_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="rgb",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        subset="validation",
        shuffle=False
    )

    # Générateur de test (aucune augmentation)
    test_datagen = ImageDataGenerator(rescale=1/255.0)
    test_gen = test_datagen.flow_from_dataframe(
        test_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="rgb",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_gen, val_gen, test_gen


# =====================================================
# 6. COURBES
# =====================================================

def plot_history(history):
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1,2,2)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.legend()
    plt.title("Accuracy")

    plt.show()


# =====================================================
# 7. MAIN TRAINING
# =====================================================

def main():
    # Étape 1 : Charger les CSV et vérifier les images
    train_df, test_df = load_dataframes()

    # Étape 2 : Oversampling pour équilibrer les classes
    train_df = oversample_train_df(train_df)

    # Étape 3 : Création des générateurs
    train_gen, val_gen, test_gen = create_generators(train_df, test_df)

    # Nombre de classes (7)
    num_classes = len(train_gen.class_indices)

    # Étape 4 : Calcul des weights pour compenser le déséquilibre
    class_weight = {
        cls: len(train_gen.classes) / (num_classes * count)
        for cls, count in collections.Counter(train_gen.classes).items()
    }

    # Étape 5 : Construction du modèle CNN
    model = build_cnn_model(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),  
        num_classes=num_classes,
    )

    # Compilation du modèle
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"]
    )

    # Callbacks :
    early = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )
    
    #diminue automatiquement le learning rate quand la validation stagne.
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        patience=4,
        factor=0.5
    )

    # Étape 6 : Entraînement
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[early, reduce_lr],
        class_weight=class_weight
    )

    # Affichage des courbes
    plot_history(history)

    # Étape 7 : Évaluation finale
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"Test accuracy = {test_acc:.4f}")

    # Étape 8 : Sauvegarde du modèle
    model.save(SAVE_PATH)
    print("Modèle sauvegardé :", SAVE_PATH)


if __name__ == "__main__":
    main()
