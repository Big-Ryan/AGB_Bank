"""
AgeGender Banking — Script d'entraînement avec générateur
Charge les images par batch pour économiser la RAM
"""
import os
import time
import numpy as np
import cv2
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import MobileNetV2

print(f"TensorFlow {tf.__version__} — CPU uniquement")

# ─── CONFIGURATION ───────────────────────────────────────────
IMG_SIZE      = 64       # Réduit à 64 pour économiser RAM
BATCH_SIZE    = 16
EPOCHS_HEAD   = 15
EPOCHS_FINE   = 15
LEARNING_RATE = 1e-3
FINE_LR       = 1e-4

DATA_DIR   = Path("/app/ai_model/data/raw/UTKFace")
OUTPUT_DIR = Path("/app/ai_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

# ─── SCAN DES FICHIERS (sans charger les images) ─────────────
print(f"\n📂 Scan du dataset...")
all_files  = list(DATA_DIR.glob("*"))
image_files = [f for f in all_files if f.name.endswith('.jpg')]
print(f"   {len(image_files)} fichiers trouvés")

# Extraire labels sans charger les images
file_paths, age_labels, gender_labels = [], [], []
for f in image_files:
    age, gender = parse_filename(f.name)
    if age is not None:
        file_paths.append(str(f))
        age_labels.append(age_to_class(age))
        gender_labels.append(gender)

file_paths   = np.array(file_paths)
age_labels   = np.array(age_labels,    dtype=np.int32)
gender_labels = np.array(gender_labels, dtype=np.int32)
print(f"   ✅ {len(file_paths)} fichiers valides")
print(f"   Genre — Male: {np.sum(gender_labels==0)} | Female: {np.sum(gender_labels==1)}")

# ─── SPLIT ───────────────────────────────────────────────────
idx = np.arange(len(file_paths))
idx_train, idx_test = train_test_split(idx, test_size=0.15, random_state=42, stratify=age_labels)
idx_train, idx_val  = train_test_split(idx_train, test_size=0.15, random_state=42, stratify=age_labels[idx_train])

print(f"   Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# ─── GÉNÉRATEUR DE DONNÉES ───────────────────────────────────
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, indices, file_paths, age_labels, gender_labels,
                 batch_size=16, img_size=64, augment=False):
        self.indices       = indices
        self.file_paths    = file_paths
        self.age_labels    = age_labels
        self.gender_labels = gender_labels
        self.batch_size    = batch_size
        self.img_size      = img_size
        self.augment       = augment

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        X, y_age, y_gender = [], [], []

        for i in batch_idx:
            img = cv2.imread(self.file_paths[i])
            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            img = cv2.resize(img, (self.img_size, self.img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.augment:
                # Flip horizontal aléatoire
                if np.random.random() > 0.5:
                    img = cv2.flip(img, 1)
                # Variation luminosité légère
                factor = np.random.uniform(0.8, 1.2)
                img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

            X.append(img.astype(np.float32) / 255.0)
            y_age.append(self.age_labels[i])
            y_gender.append(self.gender_labels[i])

        y_age_oh = tf.keras.utils.to_categorical(y_age, NUM_AGE_CLASSES)
        return np.array(X), {'age': y_age_oh, 'gender': np.array(y_gender)}

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

train_gen = DataGenerator(idx_train, file_paths, age_labels, gender_labels,
                          batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=True)
val_gen   = DataGenerator(idx_val,   file_paths, age_labels, gender_labels,
                          batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False)
test_gen  = DataGenerator(idx_test,  file_paths, age_labels, gender_labels,
                          batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False)

# ─── MODÈLE ──────────────────────────────────────────────────
print("\n🏗️  Construction du modèle MobileNetV2...")

base = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    alpha=0.5   # version ultra-légère
)
base.trainable = False

inputs     = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x          = base(inputs, training=False)
x          = layers.GlobalAveragePooling2D()(x)
x          = layers.Dense(128, activation='relu')(x)
x          = layers.BatchNormalization()(x)
x          = layers.Dropout(0.4)(x)

age_out    = layers.Dense(NUM_AGE_CLASSES, activation='softmax', name='age')(x)
gender_out = layers.Dense(1, activation='sigmoid', name='gender')(x)

model = tf.keras.Model(inputs, [age_out, gender_out])
print(f"   Paramètres entraînables : {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")

# ─── PHASE 1 ─────────────────────────────────────────────────
print(f"\n🚀 Phase 1 — Couches de sortie ({EPOCHS_HEAD} epochs max)...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

cb = [
    callbacks.EarlyStopping(monitor='val_loss', patience=5,
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                patience=3, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(str(OUTPUT_DIR/'best_model.h5'),
                              monitor='val_loss', save_best_only=True, verbose=1),
]

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_HEAD, callbacks=cb, verbose=1)

# ─── PHASE 2 ─────────────────────────────────────────────────
print(f"\n🔧 Phase 2 — Fine-tuning ({EPOCHS_FINE} epochs max)...")

base.trainable = True
for layer in base.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(FINE_LR),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_FINE, callbacks=cb, verbose=1)

# ─── ÉVALUATION ──────────────────────────────────────────────
print("\n📈 Évaluation finale...")
results = model.evaluate(test_gen, verbose=0)
print(f"   Accuracy âge   : {results[3]*100:.2f}%")
print(f"   Accuracy genre : {results[5]*100:.2f}%")

# ─── SAUVEGARDE ──────────────────────────────────────────────
model.save(str(OUTPUT_DIR / 'mobilenet_age_gender.h5'))
print(f"\n💾 Modèle sauvegardé !")

metrics = {
    'test_age_accuracy':    float(results[3]),
    'test_gender_accuracy': float(results[5]),
    'img_size':             IMG_SIZE,
    'age_groups':           [g[2] for g in AGE_GROUPS],
    'num_age_classes':      NUM_AGE_CLASSES,
}
with open(str(OUTPUT_DIR / 'training_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("✅ Entraînement terminé !")