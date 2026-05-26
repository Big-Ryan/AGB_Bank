"""
AgeGender Banking — Entraînement V5 : Transfer Learning EfficientNetV2B0
==========================================================================
Pourquoi EfficientNetV2B0 ?
  - Pré-entraîné sur ImageNet-21k → représentations bien plus riches que MobileNetV2
  - EfficientNetV2 entraîné nativement avec des images 96-224px → idéal pour nos visages
  - ~5.9M params seulement, compatible CPU (même si plus lent que MobileNetV2)
  - Nativement supporté par TF 2.x → 0 problème de compatibilité Keras

Stratégie 3 phases :
  Phase 1 — Tête seulement       (base gelée, LR=1e-3, 20 epochs)
  Phase 2 — Unfreeze top 30%     (LR=5e-5,  15 epochs)
  Phase 3 — Unfreeze top 60%     (LR=1e-5,  10 epochs) — fine-tuning profond

Dataset : UTKFace uniquement (~23k images)
"""

import os, json, shutil
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras import layers, callbacks, regularizers
from tensorflow.keras.applications import EfficientNetV2B0

print(f"TensorFlow {tf.__version__} — V5 Transfer Learning EfficientNetV2B0")
print(f"GPUs disponibles : {tf.config.list_physical_devices('GPU')}")

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════
IMG_SIZE    = 128      # EfficientNetV2B0 est optimisé pour 96-260px (128 bon compromis)
BATCH_SIZE  = 32
LR_HEAD     = 1e-3     # Phase 1
LR_FINE1    = 5e-5     # Phase 2 — unfreeze partiel
LR_FINE2    = 1e-5     # Phase 3 — unfreeze profond

EPOCHS_HEAD  = 20
EPOCHS_FINE1 = 15
EPOCHS_FINE2 = 10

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
    (61, 116, '61+'),
]
NUM_AGE_CLASSES = len(AGE_GROUPS)

# Poids pour compenser le déséquilibre UTKFace (21-30 surreprésenté)
AGE_WEIGHTS = {0: 2.16, 1: 3.07, 2: 1.00, 3: 1.42, 4: 2.58, 5: 3.97, 6: 5.68}

def age_to_class(age):
    for idx, (lo, hi, _) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return idx
    return NUM_AGE_CLASSES - 1

def parse_filename(filename):
    """Extrait (age_class, gender) depuis le nom de fichier UTKFace."""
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
        if not (0 <= age <= 116) or gender not in (0, 1):
            return None, None
        return age_to_class(age), gender
    except ValueError:
        return None, None

# ═══════════════════════════════════════════════════════════════════════
# CHARGEMENT DU DATASET
# ═══════════════════════════════════════════════════════════════════════
print(f"\n📂 Scan UTKFace : {DATA_DIR}")
image_files = [f for f in DATA_DIR.glob("*") if f.name.endswith('.jpg')]
print(f"   {len(image_files)} fichiers trouvés")

file_paths, age_labels, gender_labels = [], [], []
for f in image_files:
    age_cls, gender = parse_filename(f.name)
    if age_cls is not None:
        file_paths.append(str(f))
        age_labels.append(age_cls)
        gender_labels.append(gender)

file_paths    = np.array(file_paths)
age_labels    = np.array(age_labels,    dtype=np.int32)
gender_labels = np.array(gender_labels, dtype=np.int32)
sample_weights = np.array([AGE_WEIGHTS[a] for a in age_labels], dtype=np.float32)

print(f"   ✅ {len(file_paths)} images valides")
print(f"   Genre — Male: {np.sum(gender_labels==0)} | Female: {np.sum(gender_labels==1)}")
total = len(file_paths)
for i, (_, _, label) in enumerate(AGE_GROUPS):
    n = np.sum(age_labels == i)
    print(f"   {label:8s} : {n:5d} ({n/total*100:.1f}%)")

# ═══════════════════════════════════════════════════════════════════════
# SPLIT STRATIFIÉ
# ═══════════════════════════════════════════════════════════════════════
idx = np.arange(total)
idx_train, idx_test = train_test_split(
    idx, test_size=0.15, random_state=42, stratify=age_labels
)
idx_train, idx_val = train_test_split(
    idx_train, test_size=0.15, random_state=42, stratify=age_labels[idx_train]
)
print(f"\n📐 Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")

# ═══════════════════════════════════════════════════════════════════════
# GÉNÉRATEUR DE DONNÉES
# ═══════════════════════════════════════════════════════════════════════
class AgeGenderGenerator(tf.keras.utils.Sequence):
    """
    Générateur optimisé pour EfficientNetV2B0.
    
    Points clés :
    - Preprocessing EfficientNetV2 intégré (rescale [-1, 1] via include_preprocessing)
      → On passe donc les pixels RAW [0-255] normalisés en [0,1]
    - Augmentation enrichie (cutout, perspective légère)
    - Label smoothing 0.1
    - Sample weights pour compenser le déséquilibre
    """
    def __init__(self, indices, file_paths, age_labels, gender_labels,
                 sample_weights=None, batch_size=32, img_size=128, augment=False):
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

    def _augment(self, img):
        """Augmentation modérée et stable — testé sur V3/V4."""
        # Flip horizontal
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1)

        # Rotation ±12°
        if np.random.random() > 0.4:
            angle = np.random.uniform(-12, 12)
            M = cv2.getRotationMatrix2D(
                (self.img_size // 2, self.img_size // 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (self.img_size, self.img_size),
                                  borderMode=cv2.BORDER_REFLECT)

        # Brightness ±20%
        if np.random.random() > 0.4:
            img = np.clip(
                img.astype(np.float32) * np.random.uniform(0.8, 1.2),
                0, 255
            ).astype(np.uint8)

        # Saturation HSV
        if np.random.random() > 0.5:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(
                hsv[:, :, 1] * np.random.uniform(0.8, 1.2), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Cutout léger — masque 10-15% de l'image
        if np.random.random() > 0.6:
            cw = ch = int(self.img_size * np.random.uniform(0.1, 0.15))
            cx = np.random.randint(0, self.img_size - cw)
            cy = np.random.randint(0, self.img_size - ch)
            img[cy:cy+ch, cx:cx+cw] = 128  # Gris neutre

        # Random crop léger (5% max)
        if np.random.random() > 0.6:
            c   = np.random.randint(0, max(1, self.img_size // 20))
            img = img[c:self.img_size - c, c:self.img_size - c]
            img = cv2.resize(img, (self.img_size, self.img_size))

        return img

    def _load(self, i):
        img = cv2.imread(self.file_paths[i])
        if img is None:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.augment:
            img = self._augment(img)

        # Normalisation [0, 1] — EfficientNetV2B0 avec include_preprocessing=True
        # gère lui-même la normalisation interne → on passe [0, 1]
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

        # One-hot + label smoothing 0.1
        y_age_oh = tf.keras.utils.to_categorical(y_age, NUM_AGE_CLASSES)
        y_age_oh = y_age_oh * 0.9 + 0.1 / NUM_AGE_CLASSES

        X_arr = np.array(X)
        y = {
            'age':    y_age_oh,
            'gender': np.array(y_gender, dtype=np.float32),
        }

        if self.sample_weights is not None:
            return X_arr, y, np.array(sw, dtype=np.float32)
        return X_arr, y

    def on_epoch_end(self):
        np.random.shuffle(self.indices)


train_gen = AgeGenderGenerator(
    idx_train, file_paths, age_labels, gender_labels,
    sample_weights=sample_weights,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=True
)
val_gen = AgeGenderGenerator(
    idx_val, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)
test_gen = AgeGenderGenerator(
    idx_test, file_paths, age_labels, gender_labels,
    batch_size=BATCH_SIZE, img_size=IMG_SIZE, augment=False
)

# ═══════════════════════════════════════════════════════════════════════
# CONSTRUCTION DU MODÈLE — EfficientNetV2B0
# ═══════════════════════════════════════════════════════════════════════
print(f"\n🏗️  Construction EfficientNetV2B0 ({IMG_SIZE}x{IMG_SIZE})...")
print("   Téléchargement des poids ImageNet si nécessaire...")

# include_preprocessing=True → EfficientNetV2 normalise lui-même les entrées
# weights='imagenet' → poids pré-entraînés sur ImageNet-1k (1.2M images, 1000 classes)
base = EfficientNetV2B0(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    include_preprocessing=True   # ← Clé : gère la normalisation interne
)
base.trainable = False
print(f"   Couches base : {len(base.layers)}")
print(f"   Params base  : {base.count_params():,}")

# Tête de classification — plus riche que V4 grâce à la base plus puissante
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x      = base(inputs, training=False)
x      = layers.GlobalAveragePooling2D()(x)

# Branche partagée
x = layers.Dense(512, activation='relu',
                  kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation='relu',
                  kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)

# Sorties
age_out    = layers.Dense(NUM_AGE_CLASSES, activation='softmax', name='age')(x)
gender_out = layers.Dense(1, activation='sigmoid', name='gender')(x)

model = tf.keras.Model(inputs, [age_out, gender_out])
print(f"   Params totaux      : {model.count_params():,}")
print(f"   Params entraînables: {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")


def make_callbacks(monitor, save_path, patience_es=6, patience_lr=3):
    """Factory de callbacks réutilisables pour chaque phase."""
    return [
        callbacks.EarlyStopping(
            monitor=monitor, patience=patience_es,
            restore_best_weights=True, verbose=1, mode='max'
        ),
        callbacks.ModelCheckpoint(
            save_path, monitor=monitor,
            save_best_only=True, verbose=1, mode='max'
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=patience_lr, min_lr=1e-8, verbose=1
        ),
    ]


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — TÊTE SEULEMENT (base 100% gelée)
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"🚀 PHASE 1 — Tête seulement (base gelée)")
print(f"   LR={LR_HEAD} | {EPOCHS_HEAD} epochs | batch={BATCH_SIZE}")
print(f"   ~{len(idx_train)//BATCH_SIZE} steps/epoch")
print(f"{'='*60}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_HEAD),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_HEAD,
    callbacks=make_callbacks(
        'val_age_accuracy',
        str(OUTPUT_DIR / 'v5_phase1_best.h5'),
        patience_es=6, patience_lr=3
    ),
    verbose=1
)

model_p1   = tf.keras.models.load_model(str(OUTPUT_DIR / 'v5_phase1_best.h5'))
res_p1     = model_p1.evaluate(val_gen, verbose=0)
p1_age_acc = res_p1[3]
print(f"\n✅ Phase 1 terminée → âge: {p1_age_acc*100:.2f}% | genre: {res_p1[4]*100:.2f}%")

# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — UNFREEZE 30% DES COUCHES (fine-tuning léger)
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"🔧 PHASE 2 — Unfreeze 30% couches (fine-tuning léger)")
print(f"   LR={LR_FINE1} | {EPOCHS_FINE1} epochs")
print(f"{'='*60}")

# Repartir du meilleur Phase 1
model = tf.keras.models.load_model(str(OUTPUT_DIR / 'v5_phase1_best.h5'))

# Trouver la base EfficientNetV2B0 dans le modèle
base_layer = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and 'efficientnet' in layer.name.lower():
        base_layer = layer
        break

if base_layer is not None:
    n_layers = len(base_layer.layers)
    # Geler les 70% premières couches, dégeler les 30% dernières
    freeze_until = int(n_layers * 0.70)
    base_layer.trainable = True
    for i, layer in enumerate(base_layer.layers):
        layer.trainable = (i >= freeze_until)
    n_trainable = sum(1 for l in base_layer.layers if l.trainable)
    print(f"   {n_trainable}/{n_layers} couches dégelées dans EfficientNetV2B0")
else:
    print("   ⚠️  Base non trouvée, dégel des 30% dernières couches du modèle global")
    n = len(model.layers)
    for i, layer in enumerate(model.layers):
        layer.trainable = (i >= int(n * 0.70))

print(f"   Params entraînables : {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_FINE1),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_FINE1,
    callbacks=make_callbacks(
        'val_age_accuracy',
        str(OUTPUT_DIR / 'v5_phase2_best.h5'),
        patience_es=6, patience_lr=3
    ),
    verbose=1
)

model_p2   = tf.keras.models.load_model(str(OUTPUT_DIR / 'v5_phase2_best.h5'))
res_p2     = model_p2.evaluate(val_gen, verbose=0)
p2_age_acc = res_p2[3]
print(f"\n✅ Phase 2 terminée → âge: {p2_age_acc*100:.2f}% | genre: {res_p2[4]*100:.2f}%")

# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — UNFREEZE 60% (fine-tuning profond)
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"🔬 PHASE 3 — Unfreeze 60% couches (fine-tuning profond)")
print(f"   LR={LR_FINE2} | {EPOCHS_FINE2} epochs")
print(f"{'='*60}")

# Repartir du meilleur modèle jusqu'ici
best_so_far_path = str(OUTPUT_DIR / 'v5_phase2_best.h5')
if p1_age_acc > p2_age_acc:
    print("   ⚠️  Phase 2 n'a pas amélioré → reprise depuis Phase 1")
    best_so_far_path = str(OUTPUT_DIR / 'v5_phase1_best.h5')

model = tf.keras.models.load_model(best_so_far_path)

# Dégeler 60% des couches
base_layer = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and 'efficientnet' in layer.name.lower():
        base_layer = layer
        break

if base_layer is not None:
    n_layers     = len(base_layer.layers)
    freeze_until = int(n_layers * 0.40)  # Geler 40%, dégeler 60%
    base_layer.trainable = True
    for i, layer in enumerate(base_layer.layers):
        layer.trainable = (i >= freeze_until)
    n_trainable = sum(1 for l in base_layer.layers if l.trainable)
    print(f"   {n_trainable}/{n_layers} couches dégelées dans EfficientNetV2B0")

print(f"   Params entraînables : {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LR_FINE2),
    loss={'age': 'categorical_crossentropy', 'gender': 'binary_crossentropy'},
    loss_weights={'age': 1.0, 'gender': 0.5},
    metrics={'age': ['accuracy'], 'gender': ['accuracy']},
)

model.fit(
    train_gen, validation_data=val_gen,
    epochs=EPOCHS_FINE2,
    callbacks=make_callbacks(
        'val_age_accuracy',
        str(OUTPUT_DIR / 'v5_phase3_best.h5'),
        patience_es=5, patience_lr=3
    ),
    verbose=1
)

model_p3   = tf.keras.models.load_model(str(OUTPUT_DIR / 'v5_phase3_best.h5'))
res_p3     = model_p3.evaluate(val_gen, verbose=0)
p3_age_acc = res_p3[3]
print(f"\n✅ Phase 3 terminée → âge: {p3_age_acc*100:.2f}% | genre: {res_p3[4]*100:.2f}%")

# ═══════════════════════════════════════════════════════════════════════
# SÉLECTION AUTOMATIQUE DU MEILLEUR MODÈLE
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("📊 SÉLECTION DU MEILLEUR MODÈLE")
print(f"{'='*60}")
print(f"   Phase 1 : âge={p1_age_acc*100:.2f}%")
print(f"   Phase 2 : âge={p2_age_acc*100:.2f}%")
print(f"   Phase 3 : âge={p3_age_acc*100:.2f}%")

best_acc   = max(p1_age_acc, p2_age_acc, p3_age_acc)
phase_map  = {p1_age_acc: ('Phase 1', model_p1),
              p2_age_acc: ('Phase 2', model_p2),
              p3_age_acc: ('Phase 3', model_p3)}
best_phase, best_model = phase_map[best_acc]
print(f"\n   🏆 Meilleur modèle : {best_phase} ({best_acc*100:.2f}%)")

# ═══════════════════════════════════════════════════════════════════════
# ÉVALUATION FINALE SUR JEU DE TEST
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("📈 ÉVALUATION FINALE — Jeu de test")
print(f"{'='*60}")

results = best_model.evaluate(test_gen, verbose=0)
print(f"   Loss totale    : {results[0]:.4f}")
print(f"   Accuracy âge   : {results[3]*100:.2f}%")
print(f"   Accuracy genre : {results[4]*100:.2f}%")

# Détail par tranche d'âge et par genre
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
print(f"{'='*60}")

# ═══════════════════════════════════════════════════════════════════════
# SAUVEGARDE
# ═══════════════════════════════════════════════════════════════════════
model_path = str(OUTPUT_DIR / 'efficientnet_age_gender_v5.h5')
best_model.save(model_path)
print(f"\n💾 Modèle V5 sauvegardé : {model_path}")

# Enregistrer les métriques
with open(str(OUTPUT_DIR / 'training_metrics_v5.json'), 'w') as f:
    json.dump({
        'version':              'v5_efficientnetv2b0',
        'base_model':           'EfficientNetV2B0',
        'dataset':              'UTKFace',
        'total_samples':        int(total),
        'img_size':             IMG_SIZE,
        'batch_size':           BATCH_SIZE,
        'best_phase':           best_phase,
        'test_age_accuracy':    float(results[3]),
        'test_gender_accuracy': float(results[4]),
        'phase_accuracies': {
            'phase1_val': float(p1_age_acc),
            'phase2_val': float(p2_age_acc),
            'phase3_val': float(p3_age_acc),
        },
        'age_groups': [g[2] for g in AGE_GROUPS],
    }, f, indent=2)

print("\n" + "="*60)
print("✅ ENTRAÎNEMENT V5 TERMINÉ !")
print("="*60)
print("\nPour déployer ce modèle (2 options) :")
print("\n  Option A — switch_model.py :")
print("  docker cp switch_model.py agb_backend:/app/ai_model/switch_model.py")
print("  docker exec -it agb_backend python /app/ai_model/switch_model.py v5")
print("  docker-compose restart backend")
print("\n  Option B — copie directe :")
print("  docker exec -it agb_backend cp /app/ai_models/efficientnet_age_gender_v5.h5 /app/ai_models/mobilenet_age_gender.h5")
print("  docker-compose restart backend")