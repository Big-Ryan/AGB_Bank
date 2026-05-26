# AGB — Détection Automatique d'Âge et de Genre pour Services Bancaires Digitaux

> Projet tutoré — Institut Universitaire de la Côte (IUC), Cameroun  
> Stack : Django · React · PostgreSQL · TensorFlow · Docker

---

## Structure du projet

```
Realisation_Tutoré/
├── backend/                  # Django REST Framework + Channels
│   ├── config/               # Settings, URLs, ASGI, Celery
│   ├── apps/
│   │   ├── authentication/   # JWT login/register/logout
│   │   ├── users/            # Modèle utilisateur custom
│   │   ├── prediction/       # API prédiction + WebSocket webcam
│   │   └── analytics/        # Dashboard statistiques KYC
│   └── requirements.txt
├── frontend/                 # React 18 + TypeScript
│   └── src/
│       ├── pages/            # Login, Register, Predict, Dashboard, History, Profile
│       ├── components/       # Layout, Results, Webcam, Upload
│       ├── store/            # Zustand (auth + prédictions)
│       └── services/         # Axios API + WebSocket
├── ai_model/                 # Scripts d'entraînement CNN + MobileNetV2
│   ├── training/
│   ├── models/saved/         # Modèles .h5 entraînés (à générer)
│   └── data/raw/             # Dataset UTKFace (à extraire ici)
├── nginx/nginx.conf
├── docker-compose.yml
└── .env.example
```

---

## Installation et démarrage (Windows)

### Prérequis

- Python 3.11+
- Node.js 20+
- Docker Desktop (activé)
- Git

### Étape 1 — Copier les fichiers

Copier le dossier `age_gender_banking/` dans :
```
C:\Users\RYAL\OneDrive\Bureau\My_Courses\IL_4\Semestre_2\Projet_tutoré\Realisation_Tutoré\
```

### Étape 2 — Configurer l'environnement

```bash
# Dans le dossier racine du projet
copy .env .env
# Ouvrir .env et vérifier les variables (les valeurs par défaut fonctionnent en dev)
```

### Étape 3 — Préparer le dataset UTKFace

```bash
# Extraire le fichier utkface.zip dans :
# ai_model/data/raw/UTKFace/
# Le dossier doit contenir les images nommées : age_gender_race_date.jpg
```

### Étape 4 — Démarrer avec Docker

```bash
# Démarrer tous les services (PostgreSQL, Redis, Django, React, Nginx)
docker-compose up --build

# En arrière-plan :
docker-compose up -d --build
```

L'application sera accessible sur :
- **Frontend React** : http://localhost:3000
- **API Django** : http://localhost:8000/api/v1/
- **Swagger docs** : http://localhost:8000/api/docs/
- **Admin Django** : http://localhost:8000/admin/

### Étape 5 — Entraîner le modèle IA (Phase 2)

```bash
# Dans un autre terminal, lancer l'entraînement CNN
docker exec -it agb_backend python /app/../ai_model/training/train_cnn.py

# Ou depuis Windows avec l'environnement Python local :
cd ai_model
pip install tensorflow opencv-python numpy scikit-learn pillow
python training/train_cnn.py
```

---

## Développement sans Docker

### Backend Django

```bash
cd backend

# Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate       # Windows

# Installer les dépendances
pip install -r requirements.txt

# Copier et configurer .env
copy ..\.env ..\.env

# Appliquer les migrations
python manage.py migrate

# Créer un superutilisateur
python manage.py createsuperuser

# Démarrer le serveur
python manage.py runserver
```

### Frontend React

```bash
cd frontend
npm install
npm start
```

---

## Endpoints API principaux

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| POST | `/api/v1/auth/register/` | Créer un compte |
| POST | `/api/v1/auth/login/` | Connexion JWT |
| POST | `/api/v1/auth/logout/` | Déconnexion |
| POST | `/api/v1/predictions/predict/` | Prédire âge + genre |
| GET | `/api/v1/predictions/history/` | Historique prédictions |
| GET | `/api/v1/analytics/dashboard/` | Stats KYC |
| POST | `/api/v1/analytics/export/` | Exporter PDF |
| WS | `ws://localhost:8000/ws/predict/` | Webcam temps réel |

---

## Variables d'environnement importantes

| Variable | Description | Défaut |
|----------|-------------|--------|
| `SECRET_KEY` | Clé secrète Django | À changer en prod |
| `DATABASE_URL` | URL PostgreSQL | `postgresql://agb_user:...@db:5432/agb_db` |
| `REDIS_URL` | URL Redis | `redis://redis:6379/0` |
| `CNN_MODEL_PATH` | Chemin modèle CNN | `/app/ai_models/cnn_age_gender.h5` |
| `AES_ENCRYPTION_KEY` | Clé AES-256 (32 chars) | À changer en prod |

---

## Auteurs

- NGADJUI TOUKO Ryan
- TSOPZE Allen Ramses
- Nkonjoh Ngomade Armel
- Kuate Alain François
- Kaze Djamen Roger
- Nwokam Verlaine Rostand

**Institut Universitaire de la Côte (IUC), Cameroun — 2026**
