import os
import random
import collections

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, ParameterGrid

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =====================================================
# 1. CHEMINS ET PARAMÈTRES GLOBAUX
# =====================================================

BASE_DIR = r"C:\Users\rania\OneDrive\M1IBD\Recherche BD\CNN_proj"

DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train_labels.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test_labels.csv")

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
SAVE_PATH  = os.path.join(MODELS_DIR, "cnn_rafce_best.keras")

IMG_HEIGHT = 48
IMG_WIDTH  = 48
BATCH_SIZE = 32

EPOCHS_CV    = 20   # epochs max pendant la cross-val (pour limiter le temps)
EPOCHS_FINAL = 100   # epochs max pour le modèle final

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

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
# 2. MODELE CNN PARAMÉTRABLE
# =====================================================

def build_cnn_model(input_shape, num_classes, dropout_rate=0.5):
    """
    CNN 3 blocs conv + BatchNorm + MaxPool
    avec Dropout paramétrable.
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
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model

# =====================================================
# 3. MAPPING NOM FICHIER -> CHEMIN COMPLET (ROBUSTE)
# =====================================================

def build_image_mapping(root_dir):
    mapping = {}
    print("=== Construction du mapping images ===")
    print("[DEBUG] Recherche d'images dans :", root_dir)

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            lower = fname.lower()
            if lower.endswith((".jpg", ".jpeg", ".png", ".bmp")):
                fullpath = os.path.join(dirpath, fname)
                if os.path.exists(fullpath) and os.path.isfile(fullpath):
                    mapping[fname] = fullpath
    print(f"[DEBUG] Nombre d'images valides trouvées : {len(mapping)}")
    return mapping

# =====================================================
# 4. CHARGEMENT DES CSV + VÉRIFICATION STRICTE
# =====================================================

def load_dataframes():
    print("=== Chargement des CSV ===")
    print("[DEBUG] TRAIN_CSV :", TRAIN_CSV)
    print("[DEBUG] TEST_CSV  :", TEST_CSV)

    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"CSV train introuvable : {TRAIN_CSV}")
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f"CSV test introuvable : {TEST_CSV}")

    train_df = pd.read_csv(TRAIN_CSV, header=None, names=["filename", "label"])
    test_df  = pd.read_csv(TEST_CSV,  header=None, names=["filename", "label"])

    print(f"[DEBUG] Train : {len(train_df)} lignes dans le CSV")
    print(f"[DEBUG] Test  : {len(test_df)} lignes dans le CSV")

    train_df["label"] = train_df["label"].astype(str)
    test_df["label"]  = test_df["label"].astype(str)

    mapping = build_image_mapping(DATA_DIR)

    def add_filepaths(df, name):
        filepaths = []
        missing = []
        for fname in df["filename"]:
            fname_str = str(fname)
            path = mapping.get(fname_str)
            if path is None or (not os.path.exists(path)):
                missing.append(fname_str)
                filepaths.append(None)
            else:
                filepaths.append(path)
        df["filepath"] = filepaths

        print(f"\n[DEBUG] {name.upper()} :")
        print(f"  - Lignes CSV        : {len(df)}")
        print(f"  - Fichiers trouvés  : {len(df) - len(missing)}")
        print(f"  - Fichiers manquants: {len(missing)}")
        if missing:
            print(f"  - Exemples manquants: {missing[:5]}")

        df_valid = df[df["filepath"].notna()].reset_index(drop=True)
        return df_valid

    train_df = add_filepaths(train_df, "train")
    test_df  = add_filepaths(test_df, "test")

    if len(train_df) == 0:
        raise ValueError("Aucune image valide trouvée pour le train.")
    if len(test_df) == 0:
        raise ValueError("Aucune image valide trouvée pour le test.")

    return train_df, test_df

# =====================================================
# 5. OVERSAMPLING
# =====================================================

def oversample_train_df(train_df, min_count=None):
    counts = train_df["label"].value_counts()
    print("\n=== OVERSAMPLING ===")
    print("[DEBUG] Avant oversampling :")
    for label, count in sorted(counts.items()):
        emo = LABEL_TO_EMOTION.get(label, "Inconnu")
        print(f"  {emo:12s} (#{label}) : {count:5d}")

    if min_count is None:
        min_count = counts.max()

    dfs = []
    for label, count in counts.items():
        df_label = train_df[train_df["label"] == label]
        if count >= min_count:
            dfs.append(df_label)
        else:
            n_repeat = int(np.ceil(min_count / count))
            df_rep = pd.concat([df_label] * n_repeat, ignore_index=True)
            dfs.append(df_rep)

    new_train_df = pd.concat(dfs, ignore_index=True)
    new_train_df = new_train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    counts_after = new_train_df["label"].value_counts()
    print("\n[DEBUG] Après oversampling :")
    for label, count in sorted(counts_after.items()):
        emo = LABEL_TO_EMOTION.get(label, "Inconnu")
        print(f"  {emo:12s} (#{label}) : {count:5d}")

    return new_train_df

# =====================================================
# 6. GÉNÉRATEURS POUR K-FOLD (PAS DE validation_split)
# =====================================================

def make_generators_for_fold(train_df, val_df):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_gen = val_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    return train_gen, val_gen

# =====================================================
# 7. GÉNÉRATEURS FINAUX (AVEC validation_split)
# =====================================================

def create_final_generators(train_df, test_df):
    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.1,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )

    train_gen = datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=True,
        subset="training",
        seed=SEED,
    )

    val_gen = datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False,
        subset="validation",
        seed=SEED,
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_gen, val_gen, test_gen

# =====================================================
# 8. GRIDSEARCH 5-FOLD
# =====================================================

def gridsearch_5fold(train_df, num_classes):
    """
    GridSearch "maison" sur 5 folds avec quelques hyperparams :
    - learning_rate
    - dropout_rate
    - label_smoothing
    """
    param_grid = {
        "learning_rate":   [1e-3, 5e-4],
        "dropout_rate":    [0.5, 0.6],
        "label_smoothing": [0.0, 0.1],
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    best_score = -np.inf
    best_params = None

    for params in ParameterGrid(param_grid):

        fold_accuracies = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(train_df), start=1):
            print(f"\n--- Fold {fold}/5 ---")
            df_train_fold = train_df.iloc[train_idx].reset_index(drop=True)
            df_val_fold   = train_df.iloc[val_idx].reset_index(drop=True)

            train_gen, val_gen = make_generators_for_fold(df_train_fold, df_val_fold)
            model = build_cnn_model(
                input_shape=(IMG_HEIGHT, IMG_WIDTH, 1),
                num_classes=num_classes,
                dropout_rate=params["dropout_rate"],
            )

            loss_fn = keras.losses.CategoricalCrossentropy(
                label_smoothing=params["label_smoothing"]
            )

            model.compile(
                optimizer=keras.optimizers.Adam(params["learning_rate"]),
                loss=loss_fn,
                metrics=["accuracy"],
            )

            early = EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )

            model.fit(
                train_gen,
                epochs=EPOCHS_CV,
                validation_data=val_gen,
                callbacks=[early],
                verbose=1,
            )

            val_loss, val_acc = model.evaluate(val_gen, verbose=0)
            print(f"[Fold {fold}] val_accuracy = {val_acc:.4f}")
            fold_accuracies.append(val_acc)

        mean_acc = float(np.mean(fold_accuracies))
        print("\n>>> Moyenne 5-fold accuracy :", mean_acc)

        if mean_acc > best_score:
            best_score = mean_acc
            best_params = params

    print("\n========================")
    print("Meilleurs hyperparamètres : ", best_params)
    print("Score moyen (5 folds)    : ", best_score)
    print("========================\n")

    return best_params

# =====================================================
# 9. COURBES + EXEMPLES
# =====================================================

def plot_history(history, title_prefix=""):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title(f"{title_prefix} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title(f"{title_prefix} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.show()

# (tu peux réutiliser ton show_examples actuel si tu veux)

# =====================================================
# 10. MAIN
# =====================================================

def main():
    # 1) Charger dataframes
    train_df, test_df = load_dataframes()

    # 2) Oversampling
    train_df = oversample_train_df(train_df)

    # 3) Nombre de classes
    num_classes = len(sorted(train_df["label"].unique()))
    print(f"\nNombre de classes : {num_classes}")

    # 4) GridSearch 5-fold
    best_params = gridsearch_5fold(train_df, num_classes)

    # 5) Générateurs finaux (avec val_split=0.1)
    train_gen, val_gen, test_gen = create_final_generators(train_df, test_df)

    # 6) class_weight
    counter = collections.Counter(train_gen.classes)
    total = sum(counter.values())
    nb_classes = len(counter)

    class_weight = {
        cls_idx: total / (nb_classes * count)
        for cls_idx, count in counter.items()
    }

    print("\nClass weights :")
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    for cls_idx, weight in sorted(class_weight.items()):
        emo = LABEL_TO_EMOTION[idx_to_class[cls_idx]]
        print(f"  {emo:12s} : {weight:.3f}")

    # 7) Modèle final
    model = build_cnn_model(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 1),
        num_classes=num_classes,
        dropout_rate=best_params["dropout_rate"],
    )

    loss_fn = keras.losses.CategoricalCrossentropy(
        label_smoothing=best_params["label_smoothing"]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(best_params["learning_rate"]),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1,
    )

    print("=== Entraînement final avec les meilleurs hyperparamètres ===")
    history = model.fit(
        train_gen,
        epochs=EPOCHS_FINAL,
        validation_data=val_gen,
        callbacks=[early_stopping, reduce_lr],
        verbose=1,
        class_weight=class_weight,
    )

    plot_history(history, title_prefix="CNN RAF-CE (final)")

    print("=== Évaluation sur le test ===")
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    print(f"[TEST] accuracy = {test_acc:.4f}  |  loss = {test_loss:.4f}")

    model.save(SAVE_PATH)
    print(f"Modèle sauvegardé dans {SAVE_PATH}")


if __name__ == "__main__":
    main()
