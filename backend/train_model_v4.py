"""
AgeGender Banking — Entraînement V4 FINAL OPTIMISÉ
UTKFace (23k) + FairFace (86k train + 10k val) = ~121k images

Optimisations clés vs versions précédentes :
1. batch_size=32 → 2x moins d'étapes par epoch → 2x plus rapide
2. Sample weights intégrés dans le générateur → compense déséquilibre sans bug multi-output
3. Fine-tuning ULTRA prudent (LR=2e-6, 15 couches) → évite catastrophic forgetting
4. Sauvegarde Phase 1 → fallback automatique si Phase 2 dégrade
5. EfficientNetB0 en option si MobileNetV2 sature (commenté)
"""
import os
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

print(f"TensorFlow {tf.__version__} — V4 FINAL OPTIMISÉ")
print(f"GPUs disponibles : {tf.config.list_physical_devices('GPU')}")

# ─── CONFIGURATION ───────────────────────────────────────────
IMG_SIZE      = 96
BATCH_SIZE    = 32    # 2x plus rapide que 16 !
EPOCHS_HEAD   = 15    # Suffisant avec 94k train samples
EPOCHS_FINE   = 10    # Court mais avec LR très bas = stable
LR_HEAD       = 1e-3
LR_FINE       = 2e-6  # Ultra bas — évite catastrophic forgetting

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

# Poids par classe calculés sur la distribution réelle du dataset
# max_count / class_count — compense le déséquilibre 21-30 surreprésenté
AGE_SAMPLE_WEIGHTS = {
    0: 2.161,   # 0-10
    1: 3.071,   # 11-20
    2: 1.000,   # 21-30 (classe majoritaire = poids 1)
    3: 1.415,   # 31-40
    4: 2.584,   # 41-50
    5: 3.972,   # 51-60
    6: 5.681,   # 61+ (le plus rare)
}

FAIRFACE_AGE_MAP = {
    '0-2': 0, '3-9': 0, '10-19': 1,
    '20-29': 2, '30-39': 3, '40-49': 4,
    '50-59': 5, '60-69': 6, 'more than 70': 6,
}

def age_to_class(age):
    for idx, (lo, hi, _) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return idx
    return len(AGE_GROUPS) - 1

def parse_utkface(filename):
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

# ─── CHARGEMENT DONNÉES ──────────────────────────────────────
print("\n📂 Chargement UTKFace...")
utk_files = [f for f in UTKFACE_DIR.glob("*") if f.name.endswith('.jpg')]
file_paths, age_labels, gender_labels = [], [], []

for f in utk_files:
    age_cls, gender = parse_utkface(f.name)
    if age_cls is not None:
        file_paths.append(str(f))
        age_labels.append(age_cls)
        gender_labels.append(gender)
print(f"   ✅ {len(file_paths)} images UTKFace valides")

print("\n📂 Chargement FairFace...")
ff_count = 0
ff_skip  = 0
for split in ['train', 'val']:
    csv_path = FAIRFACE_DIR / f'fairface_label_{split}.csv'
    if not csv_path.exists():
        print(f"   ⚠️  CSV manquant : {csv_path}")
        continue
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                img_path = FAIRFACE_DIR / row['file'].strip()
                age_str  = row['age'].strip()
                gender_s = row['gender'].strip()
                if not img_path.exists():
                    ff_skip += 1
                    continue
                age_cls = FAIRFACE_AGE_MAP.get(age_str)
                if age_cls is None:
                    ff_skip += 1
                    continue
                gender = 0 if gender_s == 'Male' else 1
                file_paths.append(str(img_path))
                age_labels.append(age_cls)
                gender_labels.append(gender)
                ff_count += 1
            except Exception:
                ff_skip += 1

print(f"   ✅ {ff_count} images FairFace ({ff_skip} ignorées)")

file_paths    = np.array(file_paths)
age_labels    = np.array(age_labels,    dtype=np.int32)
gender_labels = np.array(gender_labels, dtype=np.int32)

# Sample weights par image selon la classe d'âge
sample_weights = np.array([AGE_SAMPLE_WEIGHTS[a] for a in age_labels], dtype=np.float32)

print(f"\n📊 Dataset total : {len(file_paths)} images")
total = len(file_paths)
for i, (_, _, label) in enumerate(AGE_GROUPS):
    n = np.sum(age_labels == i)
    print(f"   {label:8s} : {n:6d} ({n/total*100:.1f}%) — poids {AGE_SAMPLE_WEIGHTS[i]:.3f}")

# ─── SPLIT STRATIFIÉ ─────────────────────────────────────────
idx = np.arange(total)
idx_train, idx_test = train_test_split(
    idx, test_size=0.12, random_state=42, stratify=age_labels
)
idx_train, idx_val = train_test_split(
    idx_train, test_size=0.12, random_state=42, stratify=age_labels[idx_train]
)
print(f"\n📐 Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# ─── GÉNÉRATEUR OPTIMISÉ ─────────────────────────────────────
class OptimizedDataGen(tf.keras.utils.Sequence):
    """
    Générateur avec :
    - Sample weights intégrés (3e élément du tuple)
    - Augmentation modérée et stable
    - Label smoothing 0.1
    """
    def __init__(self, indices, file_paths, age_labels, gender_labels,
                 sample_weights=None, batch_size=32, img_size=96, augment=False):
        self.indices        = indices.copy()
        self.file_paths     = file_paths
        self.age_labels     = age_labels
        self.gender_labels  = gender_labels
        self.sample_weights = sample_weights
        self.batch_size     = batch_size
        self.img_size       = img_size
        self.augment        = augment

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
            # Rotation légère ±12°
            if np.random.random() > 0.4:
                angle = np.random.uniform(-12, 12)
                M = cv2.getRotationMatrix2D(
                    (self.img_size//2, self.img_size//2), angle, 1.0)
                img = cv2.warpAffine(img, M, (self.img_size, self.img_size),
                                      borderMode=cv2.BORDER_REFLECT)
            # Brightness ±15%
            if np.random.random() > 0.4:
                img = np.clip(
                    img.astype(np.float32) * np.random.uniform(0.85, 1.15),
                    0, 255).astype(np.uint8)
            # Saturation HSV légère
            if np.random.random() > 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:,:,1] = np.clip(
                    hsv[:,:,1] * np.random.uniform(0.85, 1.15), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        return img.astype(np.float32) / 255.0

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx+1) * self.batch_size]
        X, y_age, y_gender, sw = [], [], [], []

        for i in batch_idx:
            X.append(self._load(i))
            y_age.append(self.age_labels[i])
            y_gender.append(self.gender_labels[i])
            if self.sample_weights is not None:
                sw.append(self.sample_weights[i])

        y_age_oh = tf.keras.utils.to_categorical(y_age, NUM_AGE_CLASSES)
        # Label smoothing 0.1
        y_age_oh = y_age_oh * 0.9 + 0.1 / NUM_AGE_CLASSES

        X_arr = np.array(X)
        y     = {'age': y_age_oh, 'gender': np.array(y_gender, dtype=np.float32)}

        if self.sample_weights is not None:
            return X_arr, y, np.array(sw, dtype=np.float32)
        return X_arr, y

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

train_gen = OptimizedDataGen(
    idx_train, file_paths, age_labels, gender_labels,
    sample_weights=sample_weights,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=True
)
val_gen = OptimizedDataGen(
    idx_val, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)
test_gen = OptimizedDataGen(
    idx_test, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)

# ─── MODÈLE ──────────────────────────────────────────────────
print("\n🏗️  Construction MobileNetV2 alpha=1.0 96x96...")

base = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False, weights='imagenet', alpha=1.0
)
base.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x      = base(inputs, training=False)
x      = layers.GlobalAveragePooling2D()(x)
x      = layers.Dense(512, activation='relu',
                       kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x      = layers.BatchNormalization()(x)
x      = layers.Dropout(0.4)(x)
x      = layers.Dense(256, activation='relu',
                       kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x      = layers.BatchNormalization()(x)
x      = layers.Dropout(0.3)(x)

age_out    = layers.Dense(NUM_AGE_CLASSES, activation='softmax', name='age')(x)
gender_out = layers.Dense(1, activation='sigmoid', name='gender')(x)
model      = tf.keras.Model(inputs, [age_out, gender_out])
print(f"   Paramètres totaux : {model.count_params():,}")

# ─── PHASE 1 : TÊTE SEULEMENT ────────────────────────────────
print(f"\n🚀 Phase 1 — Entraînement tête ({EPOCHS_HEAD} epochs, batch={BATCH_SIZE})...")
print(f"   ~{len(idx_train)//BATCH_SIZE} steps/epoch — bien plus rapide !")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_HEAD),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

cb1 = [
    callbacks.EarlyStopping(
        monitor='val_age_accuracy', patience=5,
        restore_best_weights=True, verbose=1, mode='max'
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'v4_phase1_best.h5'),
        monitor='val_age_accuracy', save_best_only=True,
        verbose=1, mode='max'
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    ),
]

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_HEAD, callbacks=cb1, verbose=1)

# Évaluer Phase 1
model_p1    = tf.keras.models.load_model(str(OUTPUT_DIR / 'v4_phase1_best.h5'))
res_p1      = model_p1.evaluate(val_gen, verbose=0)
p1_age_acc  = res_p1[3]
p1_gen_acc  = res_p1[4]
print(f"\n✅ Phase 1 — age: {p1_age_acc*100:.2f}% | genre: {p1_gen_acc*100:.2f}%")

# ─── PHASE 2 : FINE-TUNING ULTRA PRUDENT ─────────────────────
print(f"\n🔧 Phase 2 — Fine-tuning ultra prudent ({EPOCHS_FINE} epochs, LR={LR_FINE})...")

# Repartir du meilleur modèle Phase 1
model = tf.keras.models.load_model(str(OUTPUT_DIR / 'v4_phase1_best.h5'))

# Dégeler seulement les 15 dernières couches de la base
for layer in model.layers:
    if hasattr(layer, 'layers'):
        n = len(layer.layers)
        for i, l in enumerate(layer.layers):
            l.trainable = (i >= n - 15)
        print(f"   {sum(1 for l in layer.layers if l.trainable)} couches dégelées sur {n}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_FINE),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

cb2 = [
    callbacks.EarlyStopping(
        monitor='val_age_accuracy', patience=5,
        restore_best_weights=True, verbose=1, mode='max'
    ),
    callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / 'v4_phase2_best.h5'),
        monitor='val_age_accuracy', save_best_only=True,
        verbose=1, mode='max'
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-8, verbose=1
    ),
]

model.fit(train_gen, validation_data=val_gen,
          epochs=EPOCHS_FINE, callbacks=cb2, verbose=1)

# ─── SÉLECTION AUTOMATIQUE DU MEILLEUR MODÈLE ────────────────
print("\n📊 Sélection du meilleur modèle...")
model_p2   = tf.keras.models.load_model(str(OUTPUT_DIR / 'v4_phase2_best.h5'))
res_p2     = model_p2.evaluate(val_gen, verbose=0)
p2_age_acc = res_p2[3]

print(f"   Phase 1 : age={p1_age_acc*100:.2f}%")
print(f"   Phase 2 : age={p2_age_acc*100:.2f}%")

if p2_age_acc >= p1_age_acc:
    best_model = model_p2
    print("   ✅ Phase 2 retenue")
else:
    best_model = model_p1
    print("   ⚠️  Phase 2 dégradée → Phase 1 retenue automatiquement")

# ─── ÉVALUATION FINALE ───────────────────────────────────────
print("\n📈 Évaluation finale sur jeu de test...")
results = best_model.evaluate(test_gen, verbose=0)

print(f"\n{'='*55}")
print(f"  RÉSULTATS V4 FINAL (UTKFace + FairFace)")
print(f"{'='*55}")
print(f"  Accuracy âge   : {results[3]*100:.2f}%")
print(f"  Accuracy genre : {results[4]*100:.2f}%")

# Détail complet
all_ap, all_at, all_gp, all_gt = [], [], [], []
for i in range(len(test_gen)):
    X_b, y_b = test_gen[i]
    preds = best_model.predict(X_b, verbose=0)
    all_ap.extend(np.argmax(preds[0], axis=1))
    all_at.extend(np.argmax(y_b['age'], axis=1))
    all_gp.extend((preds[1].squeeze() > 0.5).astype(int))
    all_gt.extend(y_b['gender'].astype(int))

all_ap = np.array(all_ap); all_at = np.array(all_at)
all_gp = np.array(all_gp); all_gt = np.array(all_gt)

print("\n─── Détail par tranche d'âge ───")
for i, (_, _, label) in enumerate(AGE_GROUPS):
    mask = all_at == i
    if mask.sum() == 0:
        continue
    acc = np.mean(all_ap[mask] == i)
    print(f"   {label:8s} : {acc*100:.1f}%  ({mask.sum()} images)")

print("\n─── Détail genre ───")
print(f"   Masculin : {np.mean(all_gp[all_gt==0]==0)*100:.1f}%  ({(all_gt==0).sum()} images)")
print(f"   Féminin  : {np.mean(all_gp[all_gt==1]==1)*100:.1f}%  ({(all_gt==1).sum()} images)")
print(f"{'='*55}")

# ─── SAUVEGARDE ──────────────────────────────────────────────
import shutil
model_path = str(OUTPUT_DIR / 'mobilenet_age_gender_v4.h5')
best_model.save(model_path)
shutil.copy(model_path, str(OUTPUT_DIR / 'mobilenet_age_gender.h5'))
print(f"\n💾 Modèle V4 final sauvegardé comme modèle principal")

with open(str(OUTPUT_DIR / 'training_metrics_v4.json'), 'w') as f:
    json.dump({
        'version': 'v4_final',
        'datasets': ['UTKFace', 'FairFace'],
        'total_samples': int(total),
        'test_age_accuracy':    float(results[3]),
        'test_gender_accuracy': float(results[4]),
        'img_size': IMG_SIZE,
        'batch_size': BATCH_SIZE,
    }, f, indent=2)

print("✅ Entraînement V4 FINAL terminé !")