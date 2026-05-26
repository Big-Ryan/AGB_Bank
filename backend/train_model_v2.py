"""
AgeGender Banking — Entraînement V2
Focal Loss + MixUp + Color Jitter + Class Weights manuels
"""
import os
import time
import numpy as np
import cv2
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import MobileNetV2

print(f"TensorFlow {tf.__version__} — Entraînement V2")

IMG_SIZE      = 96
BATCH_SIZE    = 16
EPOCHS_HEAD   = 20
EPOCHS_FINE   = 25
LEARNING_RATE = 1e-3
FINE_LR       = 5e-5
MIXUP_ALPHA   = 0.2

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

# ─── CLASS WEIGHTS (intégrés dans le générateur) ─────────────
print("\n⚖️  Calcul des class weights...")
age_weights_arr = compute_class_weight(
    'balanced', classes=np.unique(age_labels), y=age_labels
)
# Vecteur de poids par sample (un poids par image selon sa classe d'âge)
sample_weights = np.array([age_weights_arr[a] for a in age_labels])
print("   Poids par tranche d'âge :")
for i, (_, _, label) in enumerate(AGE_GROUPS):
    print(f"   {label:8s} : {age_weights_arr[i]:.3f}")

# ─── SPLIT ───────────────────────────────────────────────────
idx = np.arange(len(file_paths))
idx_train, idx_test = train_test_split(
    idx, test_size=0.15, random_state=42, stratify=age_labels
)
idx_train, idx_val = train_test_split(
    idx_train, test_size=0.15, random_state=42, stratify=age_labels[idx_train]
)
print(f"\n📐 Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# ─── GÉNÉRATEUR AVANCÉ ───────────────────────────────────────
class AdvancedDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, indices, file_paths, age_labels, gender_labels,
                 sample_weights=None, batch_size=16, img_size=96,
                 augment=False, mixup=False):
        self.indices        = indices.copy()
        self.file_paths     = file_paths
        self.age_labels     = age_labels
        self.gender_labels  = gender_labels
        self.sample_weights = sample_weights
        self.batch_size     = batch_size
        self.img_size       = img_size
        self.augment        = augment
        self.mixup          = mixup

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def _load(self, i):
        img = cv2.imread(self.file_paths[i])
        if img is None:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.augment:
            # Flip
            if np.random.random() > 0.5:
                img = cv2.flip(img, 1)

            # Rotation ±20°
            angle = np.random.uniform(-20, 20)
            M     = cv2.getRotationMatrix2D(
                (self.img_size // 2, self.img_size // 2), angle, 1.0
            )
            img = cv2.warpAffine(img, M, (self.img_size, self.img_size),
                                  borderMode=cv2.BORDER_REFLECT)

            # Brightness
            img = np.clip(
                img.astype(np.float32) * np.random.uniform(0.6, 1.4), 0, 255
            ).astype(np.uint8)

            # Contrast
            mean  = np.mean(img)
            img   = np.clip(
                (img.astype(np.float32) - mean) * np.random.uniform(0.7, 1.3) + mean,
                0, 255
            ).astype(np.uint8)

            # Saturation + Valeur HSV (clé pour peaux foncées)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.6, 1.4), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * np.random.uniform(0.7, 1.3), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

            # Random crop
            if np.random.random() > 0.5:
                c   = np.random.randint(0, self.img_size // 8)
                img = img[c:self.img_size - c, c:self.img_size - c]
                img = cv2.resize(img, (self.img_size, self.img_size))

        return img.astype(np.float32) / 255.0

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        X, y_age, y_gender, sw = [], [], [], []

        for i in batch_idx:
            X.append(self._load(i))
            y_age.append(self.age_labels[i])
            y_gender.append(self.gender_labels[i])
            if self.sample_weights is not None:
                sw.append(self.sample_weights[i])

        X        = np.array(X)
        y_age    = np.array(y_age)
        y_gender = np.array(y_gender, dtype=np.float32)

        # MixUp
        if self.mixup and self.augment and np.random.random() > 0.5:
            lam  = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
            perm = np.random.permutation(len(X))
            X    = lam * X + (1 - lam) * X[perm]
            y_age_oh    = tf.keras.utils.to_categorical(y_age,    NUM_AGE_CLASSES)
            y_age_oh    = lam * y_age_oh + (1 - lam) * y_age_oh[perm]
            y_gender    = lam * y_gender + (1 - lam) * y_gender[perm]
        else:
            y_age_oh = tf.keras.utils.to_categorical(y_age, NUM_AGE_CLASSES)

        if self.sample_weights is not None:
            return X, {'age': y_age_oh, 'gender': y_gender}, np.array(sw)
        return X, {'age': y_age_oh, 'gender': y_gender}

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

# ─── FOCAL LOSS ───────────────────────────────────────────────
def focal_loss(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce     = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.pow(1.0 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * ce, axis=-1))
    return loss_fn

def focal_loss_binary(gamma=2.0):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        y_true = tf.cast(y_true, tf.float32)
        bce    = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        pt     = tf.where(tf.cast(y_true, tf.bool), y_pred, 1 - y_pred)
        return tf.reduce_mean(tf.pow(1.0 - pt, gamma) * bce)
    return loss_fn

# ─── GÉNÉRATEURS ─────────────────────────────────────────────
train_gen = AdvancedDataGenerator(
    idx_train, file_paths, age_labels, gender_labels,
    sample_weights=sample_weights,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=True, mixup=True
)
val_gen = AdvancedDataGenerator(
    idx_val, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)
test_gen = AdvancedDataGenerator(
    idx_test, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)

# ─── MODÈLE ──────────────────────────────────────────────────
print("\n🏗️  Construction MobileNetV2 alpha=1.0 96x96...")

base = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    alpha=1.0
)
base.trainable = False

inputs     = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x          = base(inputs, training=False)
x          = layers.GlobalAveragePooling2D()(x)
x          = layers.Dense(512, activation='relu')(x)
x          = layers.BatchNormalization()(x)
x          = layers.Dropout(0.5)(x)
x          = layers.Dense(256, activation='relu')(x)
x          = layers.BatchNormalization()(x)
x          = layers.Dropout(0.3)(x)
age_out    = layers.Dense(NUM_AGE_CLASSES, activation='softmax', name='age')(x)
gender_out = layers.Dense(1, activation='sigmoid', name='gender')(x)
model      = tf.keras.Model(inputs, [age_out, gender_out])
print(f"   Paramètres : {model.count_params():,}")

cb = [
    callbacks.EarlyStopping(
        monitor='val_loss', patience=7,
        restore_best_weights=True, verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.4,
        patience=4, min_lr=1e-7, verbose=1
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'best_model_v2.h5'),
        monitor='val_loss', save_best_only=True, verbose=1
    ),
]

# ─── PHASE 1 ─────────────────────────────────────────────────
print(f"\n🚀 Phase 1 ({EPOCHS_HEAD} epochs max)...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss={'age': focal_loss(gamma=2.0), 'gender': focal_loss_binary(gamma=2.0)},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_HEAD, callbacks=cb, verbose=1)

# ─── PHASE 2 ─────────────────────────────────────────────────
print(f"\n🔧 Phase 2 — Fine-tuning 50 couches ({EPOCHS_FINE} epochs max)...")
base.trainable = True
for layer in base.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(FINE_LR),
    loss={'age': focal_loss(gamma=2.0), 'gender': focal_loss_binary(gamma=2.0)},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_FINE, callbacks=cb, verbose=1)

# ─── ÉVALUATION ──────────────────────────────────────────────
print("\n📈 Évaluation finale...")
results = model.evaluate(test_gen, verbose=0)
print(f"\n{'='*50}")
print(f"  RÉSULTATS V2")
print(f"{'='*50}")
print(f"  Accuracy âge   : {results[3]*100:.2f}%")
print(f"  Accuracy genre : {results[4]*100:.2f}%")
print(f"{'='*50}")

# ─── SAUVEGARDE ──────────────────────────────────────────────
model_path = str(OUTPUT_DIR / 'mobilenet_age_gender_v2.h5')
model.save(model_path)
print(f"\n💾 Modèle V2 sauvegardé : {model_path}")

import shutil
v1_path = OUTPUT_DIR / 'evaluation_results.json'
v1_acc  = 0.0
if v1_path.exists():
    with open(v1_path) as f:
        v1_acc = json.load(f).get('age_accuracy', 0)

if results[3] > v1_acc:
    shutil.copy(model_path, str(OUTPUT_DIR / 'mobilenet_age_gender.h5'))
    print(f"✅ V2 meilleur ({results[3]*100:.1f}% > {v1_acc*100:.1f}%) — modèle principal mis à jour !")
else:
    print(f"⚠️  V1 reste meilleur ({v1_acc*100:.1f}%) — principal conservé")

with open(str(OUTPUT_DIR / 'training_metrics_v2.json'), 'w') as f:
    json.dump({
        'version': 'v2',
        'test_age_accuracy':    float(results[3]),
        'test_gender_accuracy': float(results[4]),
        'img_size': IMG_SIZE,
        'improvements': ['focal_loss','mixup','color_jitter_hsv','class_weights','alpha_1.0','96x96'],
        'age_groups': [g[2] for g in AGE_GROUPS],
    }, f, indent=2)

print("\n✅ Entraînement V2 terminé !")