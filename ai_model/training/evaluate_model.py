"""
Évaluation complète du modèle entraîné
"""
import os
import numpy as np
import cv2
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf

print("Chargement du modèle...")
OUTPUT_DIR = Path("/app/ai_models")
model = tf.keras.models.load_model(str(OUTPUT_DIR / 'mobilenet_age_gender.h5'))

IMG_SIZE = 64
DATA_DIR = Path("/app/ai_model/data/raw/UTKFace")

AGE_GROUPS = [
    (0,  10, '0-10'),
    (11, 20, '11-20'),
    (21, 30, '21-30'),
    (31, 40, '31-40'),
    (41, 50, '41-50'),
    (51, 60, '51-60'),
    (61, 116,'61+'),
]
NUM_AGE_CLASSES = len(AGE_GROUPS)

def age_to_class(age):
    for idx, (lo, hi, _) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return idx
    return len(AGE_GROUPS) - 1

def parse_filename(filename):
    name = filename
    for ext in ['.jpg.chip.jpg', '.chip.jpg', '.jpg']:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    parts = name.split('_')
    if len(parts) < 2:
        return None, None
    try:
        age    = int(parts[0])
        gender = int(parts[1])
        if age < 0 or age > 116 or gender not in (0, 1):
            return None, None
        return age, gender
    except ValueError:
        return None, None

# Scanner les fichiers
print("Scan des fichiers...")
all_files   = list(DATA_DIR.glob("*"))
image_files = [f for f in all_files if f.name.endswith('.jpg')]

file_paths, age_labels, gender_labels = [], [], []
for f in image_files:
    age, gender = parse_filename(f.name)
    if age is not None:
        file_paths.append(str(f))
        age_labels.append(age_to_class(age))
        gender_labels.append(gender)

file_paths    = np.array(file_paths)
age_labels    = np.array(age_labels,    dtype=np.int32)
gender_labels = np.array(gender_labels, dtype=np.int32)

# Récupérer le jeu de test (même seed que l'entraînement)
idx = np.arange(len(file_paths))
idx_train, idx_test = train_test_split(
    idx, test_size=0.15, random_state=42, stratify=age_labels
)
print(f"Jeu de test : {len(idx_test)} images")

# Charger uniquement les images de test
print("Chargement des images de test...")
X_test, y_age_test, y_gender_test = [], [], []
for i in idx_test:
    img = cv2.imread(file_paths[i])
    if img is None:
        continue
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    X_test.append(img.astype(np.float32) / 255.0)
    y_age_test.append(age_labels[i])
    y_gender_test.append(gender_labels[i])

X_test        = np.array(X_test)
y_age_test    = np.array(y_age_test)
y_gender_test = np.array(y_gender_test)
print(f"✅ {len(X_test)} images de test chargées")

# Prédictions
print("\nPrédictions en cours...")
preds = model.predict(X_test, batch_size=32, verbose=1)
age_preds    = np.argmax(preds[0], axis=1)
gender_preds = (preds[1].squeeze() > 0.5).astype(int)

# ─── RÉSULTATS ───────────────────────────────────────────────
age_acc    = np.mean(age_preds    == y_age_test)
gender_acc = np.mean(gender_preds == y_gender_test)

print("\n" + "="*50)
print("       RÉSULTATS FINAUX DU MODÈLE")
print("="*50)
print(f"\n✅ Accuracy GENRE  : {gender_acc*100:.2f}%")
print(f"✅ Accuracy ÂGE    : {age_acc*100:.2f}%")
print(f"   (7 classes — hasard = 14.3%)")

print("\n─── Détail par tranche d'âge ───")
age_names = [g[2] for g in AGE_GROUPS]
for i, name in enumerate(age_names):
    mask  = y_age_test == i
    if mask.sum() == 0:
        continue
    acc_i = np.mean(age_preds[mask] == i)
    print(f"   {name:8s} : {acc_i*100:.1f}%  ({mask.sum()} images)")

print("\n─── Détail genre ───")
male_mask   = y_gender_test == 0
female_mask = y_gender_test == 1
male_acc    = np.mean(gender_preds[male_mask]   == 0)
female_acc  = np.mean(gender_preds[female_mask] == 1)
print(f"   Masculin : {male_acc*100:.1f}%  ({male_mask.sum()} images)")
print(f"   Féminin  : {female_acc*100:.1f}%  ({female_mask.sum()} images)")

print("\n─── Matrice de confusion âge ───")
cm = confusion_matrix(y_age_test, age_preds)
print("       " + "  ".join(f"{n:5s}" for n in age_names))
for i, row in enumerate(cm):
    print(f"  {age_names[i]:5s}  " + "  ".join(f"{v:5d}" for v in row))

# Sauvegarde
metrics = {
    'gender_accuracy': float(gender_acc),
    'age_accuracy':    float(age_acc),
    'age_per_class':   {age_names[i]: float(np.mean(age_preds[y_age_test==i]==i))
                        for i in range(NUM_AGE_CLASSES) if (y_age_test==i).sum() > 0},
    'gender_male_acc':   float(male_acc),
    'gender_female_acc': float(female_acc),
    'test_size': len(X_test),
}
with open(str(OUTPUT_DIR / 'evaluation_results.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("\n💾 Résultats sauvegardés dans evaluation_results.json")
print("="*50)