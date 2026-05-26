"""
Test rapide de l'API de prédiction depuis le conteneur
"""
import os
import sys
import django
import numpy as np
import cv2

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
sys.path.insert(0, '/app')
django.setup()

from apps.prediction.ai_service import ai_service

print("="*50)
print("TEST DU SERVICE IA")
print("="*50)

# Vérifier que le modèle est chargé
if ai_service.model is None:
    print("❌ Modèle non chargé !")
    sys.exit(1)

print("✅ Modèle chargé avec succès")

# Créer une image de test (visage synthétique)
test_img = np.random.randint(100, 200, (300, 300, 3), dtype=np.uint8)

# Test avec une vraie image du dataset
from pathlib import Path
data_dir = Path("/app/ai_model/data/raw/UTKFace")
test_files = list(data_dir.glob("*"))[:5]

print(f"\nTest sur {len(test_files)} images du dataset...")
for img_path in test_files:
    img = cv2.imread(str(img_path))
    if img is None:
        continue

    result = ai_service.predict(img)
    print(f"\n  Image : {img_path.name}")
    print(f"  Visages détectés : {result['face_count']}")
    print(f"  Temps : {result['processing_time_ms']}ms")

    for face in result['faces']:
        print(f"  → Genre : {face['gender']} ({face['gender_confidence']*100:.1f}%)")
        print(f"  → Âge   : {face['age_group']} ans ({face['age_confidence']*100:.1f}%)")

print("\n" + "="*50)
print("✅ Service IA opérationnel !")
print("="*50)