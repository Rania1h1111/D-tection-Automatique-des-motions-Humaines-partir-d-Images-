Reconnaissance d'Émotions avec CNN (RAF-DB) + Webcam


Deep Learning – Classification des expressions faciales
 1. Description du projet

Ce projet consiste à entraîner un modèle de Deep Learning (CNN) capable de reconnaître 7 émotions humaines à partir d’images de visages issues du dataset RAF-DB :

 SurprisE
 Peur
 Dégoût
 Joie
 Tristesse
 Colère
 Neutre

Le modèle a été entraîné from scratch, avec :

un CNN à 3 blocs convolutionnels,

une gestion avancée du dataset (oversampling, data augmentation),

un entraînement robuste (ReduceLROnPlateau, EarlyStopping),

une structure de projet modulaire (models.py, train_rafce.py, test.py).

Une démonstration en temps réel avec webcam est aussi fournie pour prédire l'émotion d’un utilisateur.

 2. Architecture du projet
CNN_proj/
│
├── data/
│   ├── train_labels.csv
│   ├── test_labels.csv
│   ├── DATASET/
│       ├── train/
│       │   ├── 1/
│       │   ├── 2/
│       │   └── ...
│       └── test/
│           ├── 1/
│           ├── 2/
│           └── ...
│
├── models/
│   └── cnn_rafce.keras     ← modèle sauvegardé
│
├── models.py               ← définition du CNN
├── train_rafce.py          ← script d’entraînement
├── test.py                 ← script webcam
├── README.md               ← documentation
└── haarcascade_frontalface_default.xml ← détecteur de visage

 3. Installation
 1) Installer Python 3.9+

On recommande Anaconda.

 2) Installer les dépendances
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn

 OpenCV (cv2) doit absolument être installé

Si erreur :

pip install opencv-python-headless

 4. Entraîner le modèle

Lancer :

python train_rafce.py


Ce script :

 charge et vérifie les CSV
 construit un mapping robuste image → chemin
 applique un oversampling des classes minoritaires
 crée les générateurs d’images (data augmentation)
 entraîne le modèle CNN
 applique EarlyStopping + ReduceLROnPlateau
 sauvegarde le modèle dans models/cnn_rafce.keras

 5. Architecture du modèle (CNN)

Le modèle est défini dans models.py :

3 blocs Conv2D + BatchNorm + MaxPooling

Flatten

Dense(256) + Dropout(0.5)

Dense(num_classes) + Softmax

Schéma simplifié :
Entrée (64x64x1)
│
├─ Conv2D(32) → BatchNorm → MaxPool
├─ Conv2D(64) → BatchNorm → MaxPool
├─ Conv2D(128) → BatchNorm → MaxPool
│
├─ Flatten
├─ Dense(256) + ReLU
├─ Dropout(0.5)
│
└─ Dense(7) + Softmax

 6. Tester le modèle en temps réel (webcam)

Lancer :

python test.py


Le script :

 charge le modèle entraîné
 ouvre la webcam
 détecte le visage avec Haar Cascade
 applique la prédiction
 affiche :

l’image en temps réel

l’émotion prédite

le pourcentage de confiance


 8. Points clés & choix techniques
 Choice 1 : CNN from scratch

Permet de comprendre et contrôler toute l’architecture

Bon entraînement pédagogique

Meilleure maîtrise des équilibres du dataset

 Choice 2 : Oversampling manuel

Le dataset RAF-DB est très déséquilibré

Oversampling = amélioration majeure de la stabilisation du modèle

Sans oversampling → modèle biaisé vers les classes majoritaires ("joie", "neutre")

 Choice 3 : Data augmentation

rotation

zoom

shift

flip

Améliore la robustesse + évite l’overfitting.

 Choice 4 : ReduceLROnPlateau

baisse automatiquement le learning rate quand la validation stagne

stabilise l’apprentissage

empêche la divergence après 50+ époques

 Choice 5 : EarlyStopping

évite d'entraîner plus que nécessaire

garde les meilleurs poids

économie de temps (important dans ton cas)

 9. Perspectives d'amélioration
1️ Transfer Learning (fortement recommandé)

→ Peut monter au-dessus de 95% en précision.

Modèles recommandés :

MobileNetV2

EfficientNet-B0

ResNet50

VGG16 (plus lourd mais performant)

Pourquoi c’est mieux ?

modèles déjà entraînés sur des millions d’images

meilleures représentations des textures et traits du visage

besoin de très peu de données pour un bon résultat

 10. Bibliographie & Ressources
 Articles et documentation CNN

Goodfellow et al., Deep Learning — Chapitre CNN
https://www.deeplearningbook.org/

TensorFlow CNN Guide
https://www.tensorflow.org/tutorials/images/cnn

Understanding CNN visually
https://poloclub.github.io/cnn-explainer/

 Vidéos pédagogiques

CNN Explained — 3Blue1Brown
https://www.youtube.com/watch?v=IaFJvI4pCqk

Convolution Neural Networks – Stanford CS231n
https://www.youtube.com/watch?v=bNb2fEVKeEo

RAF-DB Emotion Recognition Tutorial
(exemples de projets similaires)
https://www.youtube.com/watch?v=Jqvj9sZar5w

 Transfer Learning

TensorFlow Transfer Learning Guide
https://www.tensorflow.org/tutorials/images/transfer_learning

MobileNetV2 Paper
https://arxiv.org/abs/1801.04381

EfficientNet Paper
https://arxiv.org/abs/1905.11946

 GitHub – Projets similaires

CNN RAF-DB Implementation
https://github.com/strongio/raf-db

Facial Expression Recognition CNN
https://github.com/oarriaga/face_classification

Real-time Emotion Recognition with Webcam
https://github.com/omar178/Emotion-recognition


 Auteur

Rania MOULAI HACENE
Master M1 BD – Projet Deep Learning
Modèle CNN entraîné sur RAF-DB avec implémentation Webcam