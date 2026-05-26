"""
AgeGender Banking — Entraînement V4 COMBINÉ
UTKFace (23k) + FairFace (86k) = ~109k images
FairFace apporte une diversité raciale équilibrée (dont Noir africain bien représenté)
Approche : Cross-Entropy + Label Smoothing (stable, prouvé en V3)
"""
import os
import time
import numpy as np
import cv2
import json
import csv
from pathlib import Path
from sklearn.model_selection import train_test_split

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import MobileNetV2

print(f"TensorFlow {tf.__version__} — Entraînement V4 COMBINÉ UTKFace + FairFace")

IMG_SIZE      = 96
BATCH_SIZE    = 16
EPOCHS_HEAD   = 20
EPOCHS_FINE   = 30
LEARNING_RATE = 1e-3
FINE_LR       = 1e-4

UTKFACE_DIR  = Path("/app/ai_model/data/raw/UTKFace")
FAIRFACE_DIR = Path("/app/ai_model/data/raw/FairFace")
OUTPUT_DIR   = Path("/app/ai_models")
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

def age_to_class(age: int) -> int:
    for idx, (lo, hi, _) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return idx
    return len(AGE_GROUPS) - 1

# MAPPING FAIRFACE AGE → NOS CLASSES 
FAIRFACE_AGE_MAP = {
    '0-2':          0,   # → 0-10
    '3-9':          0,   # → 0-10
    '10-19':        1,   # → 11-20
    '20-29':        2,   # → 21-30
    '30-39':        3,   # → 31-40
    '40-49':        4,   # → 41-50
    '50-59':        5,   # → 51-60
    '60-69':        6,   # → 61+
    'more than 70': 6,   # → 61+
}

def parse_utkface(filename: str):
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
        return age_to_class(age), gender
    except ValueError:
        return None, None

# CHARGEMENT UTKFACE
print("\n📂 Chargement UTKFace...")
utk_files = [f for f in UTKFACE_DIR.glob("*") if f.name.endswith('.jpg')]
print(f"   {len(utk_files)} fichiers trouvés")

file_paths, age_labels, gender_labels = [], [], []
for f in utk_files:
    age_cls, gender = parse_utkface(f.name)
    if age_cls is not None:
        file_paths.append(str(f))
        age_labels.append(age_cls)
        gender_labels.append(gender)

print(f"   ✅ {len(file_paths)} images UTKFace valides")

# CHARGEMENT FAIRFACE 
ff_loaded = 0
ff_skipped = 0

for split in ['train', 'val']:
    csv_path = FAIRFACE_DIR / f'fairface_label_{split}.csv'
    if not csv_path.exists():
        print(f"   ⚠️  CSV non trouvé : {csv_path}")
        continue

    print(f"\n📂 Chargement FairFace {split}...")
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # Chemin image : train/1.jpg ou val/1.jpg
                img_rel  = row['file']                    # ex: "train/1.jpg"
                img_path = FAIRFACE_DIR / img_rel
                age_str  = row['age'].strip()
                gender_s = row['gender'].strip()

                if not img_path.exists():
                    ff_skipped += 1
                    continue

                age_cls = FAIRFACE_AGE_MAP.get(age_str)
                if age_cls is None:
                    ff_skipped += 1
                    continue

                gender = 0 if gender_s == 'Male' else 1

                file_paths.append(str(img_path))
                age_labels.append(age_cls)
                gender_labels.append(gender)
                ff_loaded += 1

            except Exception:
                ff_skipped += 1

    print(f"   ✅ {ff_loaded} images FairFace chargées ({ff_skipped} ignorées)")

file_paths    = np.array(file_paths)
age_labels    = np.array(age_labels,    dtype=np.int32)
gender_labels = np.array(gender_labels, dtype=np.int32)

print(f"\n📊 Dataset combiné total : {len(file_paths)} images")
print(f"   Genre — Male: {np.sum(gender_labels==0)} | Female: {np.sum(gender_labels==1)}")
for i, (_, _, label) in enumerate(AGE_GROUPS):
    print(f"   {label:8s} : {np.sum(age_labels==i)}")

# SPLIT 
idx = np.arange(len(file_paths))
idx_train, idx_test = train_test_split(
    idx, test_size=0.12, random_state=42, stratify=age_labels
)
idx_train, idx_val = train_test_split(
    idx_train, test_size=0.12, random_state=42, stratify=age_labels[idx_train]
)
print(f"\n📐 Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# GÉNÉRATEUR 
class CombinedDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, indices, file_paths, age_labels, gender_labels,
                 batch_size=16, img_size=96, augment=False):
        self.indices       = indices.copy()
        self.file_paths    = file_paths
        self.age_labels    = age_labels
        self.gender_labels = gender_labels
        self.batch_size    = batch_size
        self.img_size      = img_size
        self.augment       = augment

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def _load(self, i):
        img = cv2.imread(self.file_paths[i])
        if img is None:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.augment:
            # Flip horizontal
            if np.random.random() > 0.5:
                img = cv2.flip(img, 1)

            # Rotation ±15°
            if np.random.random() > 0.4:
                angle = np.random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D(
                    (self.img_size//2, self.img_size//2), angle, 1.0
                )
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size),
                                      borderMode=cv2.BORDER_REFLECT)

            # Brightness ±20%
            if np.random.random() > 0.4:
                img = np.clip(
                    img.astype(np.float32) * np.random.uniform(0.8, 1.2),
                    0, 255
                ).astype(np.uint8)

            # Saturation HSV modérée
            if np.random.random() > 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:,:,1] = np.clip(hsv[:,:,1] * np.random.uniform(0.8, 1.2), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

            # Random crop léger
            if np.random.random() > 0.6:
                c   = np.random.randint(0, self.img_size // 10)
                img = img[c:self.img_size-c, c:self.img_size-c]
                img = cv2.resize(img, (self.img_size, self.img_size))

        return img.astype(np.float32) / 255.0

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx+1) * self.batch_size]
        X, y_age, y_gender = [], [], []
        for i in batch_idx:
            X.append(self._load(i))
            y_age.append(self.age_labels[i])
            y_gender.append(self.gender_labels[i])

        y_age_oh = tf.keras.utils.to_categorical(y_age, NUM_AGE_CLASSES)
        # Label smoothing 0.1
        y_age_oh = y_age_oh * 0.9 + 0.1 / NUM_AGE_CLASSES

        return (
            np.array(X),
            {'age': y_age_oh, 'gender': np.array(y_gender, dtype=np.float32)}
        )

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

train_gen = CombinedDataGenerator(
    idx_train, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=True
)
val_gen = CombinedDataGenerator(
    idx_val, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)
test_gen = CombinedDataGenerator(
    idx_test, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)

# MODÈLE
print("\n🏗️  Construction MobileNetV2 alpha=1.0, 96x96...")

base = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    alpha=1.0
)
base.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x      = base(inputs, training=False)
x      = layers.GlobalAveragePooling2D()(x)
x      = layers.Dense(512, activation='relu')(x)
x      = layers.BatchNormalization()(x)
x      = layers.Dropout(0.4)(x)
x      = layers.Dense(256, activation='relu')(x)
x      = layers.BatchNormalization()(x)
x      = layers.Dropout(0.3)(x)
age_out    = layers.Dense(NUM_AGE_CLASSES, activation='softmax', name='age')(x)
gender_out = layers.Dense(1, activation='sigmoid', name='gender')(x)
model      = tf.keras.Model(inputs, [age_out, gender_out])
print(f"   Paramètres : {model.count_params():,}")

cb_head = [
    callbacks.EarlyStopping(
        monitor='val_age_accuracy', patience=6,
        restore_best_weights=True, verbose=1, mode='max'
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'best_model_v4.h5'),
        monitor='val_age_accuracy', save_best_only=True,
        verbose=1, mode='max'
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    ),
]

# PHASE 1 
print(f"\n🚀 Phase 1 — Entraînement tête ({EPOCHS_HEAD} epochs max)...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_HEAD, callbacks=cb_head, verbose=1)

# PHASE 2 
print(f"\n🔧 Phase 2 — Fine-tuning 40 couches ({EPOCHS_FINE} epochs max)...")
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False

cb_fine = [
    callbacks.EarlyStopping(
        monitor='val_age_accuracy', patience=8,
        restore_best_weights=True, verbose=1, mode='max'
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'best_model_v4.h5'),
        monitor='val_age_accuracy', save_best_only=True,
        verbose=1, mode='max'
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=4, min_lr=1e-7, verbose=1
    ),
]

model.compile(
    optimizer=tf.keras.optimizers.Adam(FINE_LR),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_FINE, callbacks=cb_fine, verbose=1)

# ÉVALUATION 
print("\n📈 Évaluation finale...")
best_model = tf.keras.models.load_model(str(OUTPUT_DIR / 'best_model_v4.h5'))
results    = best_model.evaluate(test_gen, verbose=0)

print(f"\n{'='*50}")
print(f"  RÉSULTATS V4 (UTKFace + FairFace)")
print(f"{'='*50}")
print(f"  Accuracy âge   : {results[3]*100:.2f}%")
print(f"  Accuracy genre : {results[4]*100:.2f}%")

# Détail par tranche
all_age_preds, all_age_true = [], []
all_gen_preds, all_gen_true = [], []
for i in range(len(test_gen)):
    X_b, y_b = test_gen[i]
    preds = best_model.predict(X_b, verbose=0)
    all_age_preds.extend(np.argmax(preds[0], axis=1))
    all_age_true.extend(np.argmax(y_b['age'], axis=1))
    all_gen_preds.extend((preds[1].squeeze() > 0.5).astype(int))
    all_gen_true.extend(y_b['gender'].astype(int))

all_age_preds = np.array(all_age_preds)
all_age_true  = np.array(all_age_true)
all_gen_preds = np.array(all_gen_preds)
all_gen_true  = np.array(all_gen_true)

print("\n─── Détail par tranche d'âge ───")
for i, (_, _, label) in enumerate(AGE_GROUPS):
    mask = all_age_true == i
    if mask.sum() == 0:
        continue
    acc = np.mean(all_age_preds[mask] == i)
    print(f"   {label:8s} : {acc*100:.1f}%  ({mask.sum()} images)")

print("\n─── Détail genre ───")
male_m   = all_gen_true == 0
female_m = all_gen_true == 1
print(f"   Masculin : {np.mean(all_gen_preds[male_m]==0)*100:.1f}%")
print(f"   Féminin  : {np.mean(all_gen_preds[female_m]==1)*100:.1f}%")
print(f"{'='*50}")

# SAUVEGARDE
import shutil
model_path = str(OUTPUT_DIR / 'mobilenet_age_gender_v4.h5')
best_model.save(model_path)
shutil.copy(model_path, str(OUTPUT_DIR / 'mobilenet_age_gender.h5'))
print(f"\n💾 Modèle V4 sauvegardé et défini comme modèle principal")

with open(str(OUTPUT_DIR / 'training_metrics_v4.json'), 'w') as f:
    json.dump({
        'version': 'v4',
        'datasets': ['UTKFace', 'FairFace'],
        'total_samples': len(file_paths),
        'test_age_accuracy':    float(results[3]),
        'test_gender_accuracy': float(results[4]),
        'img_size': IMG_SIZE,
        'age_groups': [g[2] for g in AGE_GROUPS],
    }, f, indent=2)

print("\n✅ Entraînement V4 terminé !")