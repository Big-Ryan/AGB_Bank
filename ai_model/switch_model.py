"""
AgeGender Banking — Gestionnaire de modèles
Usage : python switch_model.py [v1|v2|v3|v4|status]
"""
import sys
import shutil
import json
from pathlib import Path

MODELS_DIR = Path("/app/ai_models")

MODELS = {
    'v1': {
        'file':        'best_model.h5',
        'description': 'CNN V1 — Cross-Entropy, 64x64, alpha=0.5',
        'metrics':     {'age': 55.55, 'genre': 83.47},
    },
    'v2': {
        'file':        'mobilenet_age_gender_v2.h5',
        'description': 'MobileNetV2 V2 — Focal Loss + MixUp (instable)',
        'metrics':     {'age': 57.38, 'genre': 89.96},
    },
    'v3': {
        'file':        'mobilenet_age_gender_v3.h5',
        'description': 'MobileNetV2 V3 — Cross-Entropy + Label Smoothing (MEILLEUR)',
        'metrics':     {'age': 63.34, 'genre': 90.47},
    },
    'v4': {
        'file':        'mobilenet_age_gender_v4.h5',
        'description': 'MobileNetV2 V4 — UTKFace + FairFace combiné',
        'metrics':     {'age': 38.68, 'genre': 78.03},
    },
}

TARGET = MODELS_DIR / 'mobilenet_age_gender.h5'


def status():
    print("\n=== MODÈLES DISPONIBLES ===\n")
    for version, info in MODELS.items():
        src = MODELS_DIR / info['file']
        exists = "✅" if src.exists() else "❌ MANQUANT"
        print(f"  [{version}] {exists}")
        print(f"       {info['description']}")
        print(f"       Âge: {info['metrics']['age']}% | Genre: {info['metrics']['genre']}%")
        print()

    # Vérifier lequel est actif
    if TARGET.exists():
        size = TARGET.stat().st_size
        print(f"  Modèle actif : mobilenet_age_gender.h5 ({size/1024/1024:.1f} Mo)")
        for version, info in MODELS.items():
            src = MODELS_DIR / info['file']
            if src.exists() and src.stat().st_size == size:
                print(f"  → Correspond à : V{version[-1]} — {info['description']}")
                break
    print()


def switch(version):
    if version not in MODELS:
        print(f"❌ Version '{version}' inconnue. Choix : {list(MODELS.keys())}")
        sys.exit(1)

    info = MODELS[version]
    src  = MODELS_DIR / info['file']

    if not src.exists():
        print(f"❌ Fichier modèle introuvable : {src}")
        sys.exit(1)

    shutil.copy(str(src), str(TARGET))
    print(f"\n✅ Modèle {version.upper()} chargé avec succès !")
    print(f"   {info['description']}")
    print(f"   Âge: {info['metrics']['age']}% | Genre: {info['metrics']['genre']}%")
    print(f"\n⚠️  Redémarre le backend pour appliquer :")
    print(f"   docker-compose restart backend\n")


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] == 'status':
        status()
    else:
        switch(sys.argv[1].lower())