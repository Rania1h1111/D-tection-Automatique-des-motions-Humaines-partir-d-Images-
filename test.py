import os
import cv2
import numpy as np
from tensorflow import keras

# =====================================================
# 1. CHEMINS ET PARAMÈTRES
# =====================================================

BASE_DIR = r"C:\Users\rania\OneDrive\M1IBD\Recherche BD\CNN_proj"

MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "cnn_rafce.keras")

# Chemin du fichier Haar Cascade pour la détection de visage
HAAR_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

IMG_HEIGHT = 48
IMG_WIDTH  = 48

# Même mapping que dans ton train
LABEL_TO_EMOTION = {
    "1": "Surprise",
    "2": "Peur",
    "3": "Degout",
    "4": "Joie",
    "5": "Tristesse",
    "6": "Colere",
    "7": "Neutre",
}

# Ordre des classes (Keras classe les labels par ordre alphabétique)
CLASS_IDS = ["1", "2", "3", "4", "5", "6", "7"]

# =====================================================
# 2. CHARGEMENT DU MODELE ET DU CLASSIFIEUR VISAGE
# =====================================================

print("Chargement du modèle :", MODEL_PATH)
model = keras.models.load_model(MODEL_PATH)
print("Modèle chargé")

if not os.path.exists(HAAR_PATH):
    raise FileNotFoundError(f"Fichier Haar Cascade introuvable : {HAAR_PATH}")

face_cascade = cv2.CascadeClassifier(HAAR_PATH)
print("Classifieur de visage chargé")

# =====================================================
# 3. FONCTION DE PRÉDICTION SUR UNE IMAGE DE VISAGE
# =====================================================

def predict_emotion_from_face(face_gray):


    # Redimensionner à 48x48 comme dans le train
    face_resized = cv2.resize(face_gray, (IMG_WIDTH, IMG_HEIGHT))

    # Normalisation [0,1]
    face_resized = face_resized.astype("float32") / 255.0

    # Ajouter les dimensions (batch, h, w, c)
    face_resized = np.expand_dims(face_resized, axis=-1)   # (48,48) -> (48,48,1)
    face_resized = np.expand_dims(face_resized, axis=0)    # -> (1,48,48,1)

    # Prédiction
    probs = model.predict(face_resized, verbose=0)[0]  # vecteur de taille 7
    pred_idx = int(np.argmax(probs))
    prob_max = float(probs[pred_idx])

    label_str = CLASS_IDS[pred_idx]
    emotion_str = LABEL_TO_EMOTION.get(label_str, "Inconnu")

    return emotion_str, prob_max, probs

# =====================================================
# 4. BOUCLE PRINCIPALE WEBCAM
# =====================================================

def main():
    # Ouvrir la webcam (0 = webcam par défaut)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam")
        return

    print("Webcam ouverte. Appuie sur 'q' pour quitter.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Impossible de lire une image de la webcam")
            break

        # Conversion en niveaux de gris pour la détection de visage
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection de visages
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # Pour chaque visage détecté
        for (x, y, w, h) in faces:
            face_gray = gray[y:y+h, x:x+w]

            emotion_str, prob_max, probs = predict_emotion_from_face(face_gray)

            # Dessiner le rectangle autour du visage
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Texte de l'émotion + confiance
            text = f"{emotion_str} ({prob_max*100:.1f}%)"
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2, cv2.LINE_AA)

        # Afficher l'image
        cv2.imshow("Détection d'émotion (RAF-CE)", frame)

        # Quitter avec la touche 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Libérer la webcam et fermer les fenêtres
    cap.release()
    cv2.destroyAllWindows()
    print("Fin du programme.")

if __name__ == "__main__":
    main()
