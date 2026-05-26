import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import json
from pathlib import Path

OUTPUT_DIR = Path("/app/ai_models")

# Charger le meilleur modèle
model = tf.keras.models.load_model(str(OUTPUT_DIR / 'best_model.h5'))

print("Métriques disponibles :")
for i, name in enumerate(model.metrics_names):
    print(f"   [{i}] {name}")

print(f"\nModèle sauvegardé avec succès !")
print(f"Fichiers dans /app/ai_models :")
for f in OUTPUT_DIR.iterdir():
    print(f"   {f.name} — {f.stat().st_size / 1024 / 1024:.1f} Mo")

# Renommer en nom final
import shutil
src = OUTPUT_DIR / 'best_model.h5'
dst = OUTPUT_DIR / 'mobilenet_age_gender.h5'
if src.exists() and not dst.exists():
    shutil.copy(str(src), str(dst))
    print(f"\n✅ Copié vers mobilenet_age_gender.h5")
elif dst.exists():
    print(f"\n✅ mobilenet_age_gender.h5 déjà présent")