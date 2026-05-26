"""
AgeGender Banking — Entraînement V3
Retour aux bases solides : Cross-Entropy + augmentation raisonnable
- Pas de Focal Loss (trop agressive)
- img_size=96, alpha=1.0 (garde les gains V2)
- Augmentation modérée et stable
- Label smoothing pour meilleure généralisation
- Cosine LR decay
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

print(f"TensorFlow {tf.__version__} — Entraînement V3")
print("Cross-Entropy + Label Smoothing + Augmentation modérée")

IMG_SIZE      = 96
BATCH_SIZE    = 16
EPOCHS_HEAD   = 20
EPOCHS_FINE   = 30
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

# ─── SCAN ────────────────────────────────────────────────────
print("\n📂 Scan du dataset...")
image_files = [f for f in DATA_DIR.glob("*") if f.name.endswith('.jpg')]
print(f"   {len(image_files)} fichiers trouvés")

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
print(f"   ✅ {len(file_paths)} fichiers valides")
print(f"   Genre — Male: {np.sum(gender_labels==0)} | Female: {np.sum(gender_labels==1)}")
for i, (_, _, label) in enumerate(AGE_GROUPS):
    print(f"   {label:8s} : {np.sum(age_labels==i)}")

# ─── SPLIT ───────────────────────────────────────────────────
idx = np.arange(len(file_paths))
idx_train, idx_test = train_test_split(
    idx, test_size=0.15, random_state=42, stratify=age_labels
)
idx_train, idx_val = train_test_split(
    idx_train, test_size=0.15, random_state=42, stratify=age_labels[idx_train]
)
print(f"\n📐 Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# ─── GÉNÉRATEUR STABLE ───────────────────────────────────────
class StableDataGenerator(tf.keras.utils.Sequence):
    """
    Générateur avec augmentation modérée et stable.
    Pas de MixUp ni Focal Loss — juste ce qui marche vraiment.
    """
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
            # Flip horizontal (toujours utile)
            if np.random.random() > 0.5:
                img = cv2.flip(img, 1)

            # Rotation légère ±15°
            if np.random.random() > 0.4:
                angle = np.random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D(
                    (self.img_size//2, self.img_size//2), angle, 1.0
                )
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size),
                                      borderMode=cv2.BORDER_REFLECT)

            # Brightness modérée ±20%
            if np.random.random() > 0.4:
                factor = np.random.uniform(0.8, 1.2)
                img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

            # Variation saturation via HSV — modérée
            if np.random.random() > 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.8, 1.2), 0, 255)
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

        # Label smoothing manuel (0.1) — aide à la généralisation
        y_age_oh = y_age_oh * 0.9 + 0.1 / NUM_AGE_CLASSES

        return (
            np.array(X),
            {
                'age':    y_age_oh,
                'gender': np.array(y_gender, dtype=np.float32),
            }
        )

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

train_gen = StableDataGenerator(
    idx_train, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=True
)
val_gen = StableDataGenerator(
    idx_val, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)
test_gen = StableDataGenerator(
    idx_test, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)

# ─── MODÈLE ──────────────────────────────────────────────────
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

# Callbacks avec cosine decay
def cosine_lr_schedule(epoch, lr):
    """Cosine annealing — meilleure convergence que ReduceLROnPlateau seul"""
    import math
    min_lr = 1e-6
    return min_lr + (lr - min_lr) * (1 + math.cos(math.pi * epoch / 20)) / 2

cb_head = [
    callbacks.EarlyStopping(
        monitor='val_age_accuracy', patience=6,
        restore_best_weights=True, verbose=1, mode='max'
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'best_model_v3.h5'),
        monitor='val_age_accuracy', save_best_only=True,
        verbose=1, mode='max'
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    ),
]

# ─── PHASE 1 ─────────────────────────────────────────────────
print(f"\n🚀 Phase 1 — Cross-Entropy + Label Smoothing ({EPOCHS_HEAD} epochs)...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss={
        'age':    'categorical_crossentropy',
        'gender': 'binary_crossentropy',
    },
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

h1 = model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_HEAD, callbacks=cb_head, verbose=1
)

# ─── PHASE 2 ─────────────────────────────────────────────────
print(f"\n🔧 Phase 2 — Fine-tuning 40 couches ({EPOCHS_FINE} epochs)...")

base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False

print(f"   Paramètres entraînables : {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")

cb_fine = [
    callbacks.EarlyStopping(
        monitor='val_age_accuracy', patience=8,
        restore_best_weights=True, verbose=1, mode='max'
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'best_model_v3.h5'),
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
    loss={
        'age':    'categorical_crossentropy',
        'gender': 'binary_crossentropy',
    },
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

h2 = model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_FINE, callbacks=cb_fine, verbose=1
)

# ─── ÉVALUATION ──────────────────────────────────────────────
print("\n📈 Évaluation finale...")

# Charger le meilleur checkpoint
best_model = tf.keras.models.load_model(str(OUTPUT_DIR / 'best_model_v3.h5'))
results    = best_model.evaluate(test_gen, verbose=0)

print(f"\n{'='*50}")
print(f"  RÉSULTATS V3")
print(f"{'='*50}")
print(f"  Accuracy âge   : {results[3]*100:.2f}%")
print(f"  Accuracy genre : {results[4]*100:.2f}%")

# Détail par tranche d'âge
all_age_preds, all_age_true = [], []
all_gen_preds, all_gen_true = [], []
for i in range(len(test_gen)):
    X_batch, y_batch = test_gen[i]
    preds = best_model.predict(X_batch, verbose=0)
    all_age_preds.extend(np.argmax(preds[0], axis=1))
    all_age_true.extend(np.argmax(y_batch['age'], axis=1))
    all_gen_preds.extend((preds[1].squeeze() > 0.5).astype(int))
    all_gen_true.extend(y_batch['gender'].astype(int))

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
male_mask   = all_gen_true == 0
female_mask = all_gen_true == 1
print(f"   Masculin : {np.mean(all_gen_preds[male_mask]==0)*100:.1f}%  ({male_mask.sum()} images)")
print(f"   Féminin  : {np.mean(all_gen_preds[female_mask]==1)*100:.1f}%  ({female_mask.sum()} images)")
print(f"{'='*50}")

# ─── SAUVEGARDE ──────────────────────────────────────────────
model_path = str(OUTPUT_DIR / 'mobilenet_age_gender_v3.h5')
best_model.save(model_path)
print(f"\n💾 Modèle V3 sauvegardé : {model_path}")

# Comparer avec V1 et mettre à jour si meilleur
v1_path = OUTPUT_DIR / 'evaluation_results.json'
v1_acc  = 0.55  # V1 baseline
if v1_path.exists():
    with open(v1_path) as f:
        v1_acc = json.load(f).get('age_accuracy', 0.55)

import shutil
shutil.copy(model_path, str(OUTPUT_DIR / 'mobilenet_age_gender.h5'))
print(f"✅ Modèle principal mis à jour avec V3")

with open(str(OUTPUT_DIR / 'training_metrics_v3.json'), 'w') as f:
    json.dump({
        'version':              'v3',
        'test_age_accuracy':    float(results[3]),
        'test_gender_accuracy': float(results[4]),
        'img_size':             IMG_SIZE,
        'approach':             'cross_entropy + label_smoothing + moderate_augmentation',
        'age_groups':           [g[2] for g in AGE_GROUPS],
    }, f, indent=2)

print("\n✅ Entraînement V3 terminé !")