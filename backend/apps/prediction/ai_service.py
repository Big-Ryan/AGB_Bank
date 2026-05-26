"""
Service IA — Compatible V3/V4 (Cross-Entropy standard, pas de custom objects)
"""
import os
import time
import logging
import threading
import numpy as np
import cv2
from django.conf import settings

logger = logging.getLogger(__name__)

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


class AIPredictionService:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.model = None
        self.face_cascade = None
        self.img_size = 96
        self._load_models()

    def _load_models(self):
        try:
            import tensorflow as tf
            tf.get_logger().setLevel('ERROR')
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

            # Haar Cascade
            haar_path = getattr(settings, 'HAAR_CASCADE_PATH', '')
            if haar_path and os.path.exists(haar_path):
                self.face_cascade = cv2.CascadeClassifier(haar_path)
            else:
                self.face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
            logger.info('Haar Cascade chargé')

            # Modèle — chargement simple sans custom objects
            model_path = getattr(settings, 'MOBILENET_MODEL_PATH',
                                 '/app/ai_models/mobilenet_age_gender.h5')

            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(
                    model_path, compile=False
                )
                # Détecter la taille d'entrée automatiquement
                self.img_size = self.model.input_shape[1]
                logger.info(f'Modèle chargé : {model_path} ({self.img_size}x{self.img_size})')

                # Test rapide
                dummy = np.zeros((1, self.img_size, self.img_size, 3), dtype=np.float32)
                self.model.predict(dummy, verbose=0)
                logger.info('Modèle testé avec succès')
            else:
                logger.warning(f'Modèle non trouvé : {model_path}')

        except Exception as e:
            logger.error(f'Erreur chargement modèle : {e}')

    def detect_faces(self, image_bgr: np.ndarray) -> list:
        if self.face_cascade is None:
            return []
        gray  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(40, 40), flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces.tolist() if len(faces) > 0 else []

    def preprocess_face(self, image_bgr: np.ndarray, bbox: tuple) -> np.ndarray:
        x, y, w, h = bbox
        margin = int(0.1 * min(w, h))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image_bgr.shape[1], x + w + margin)
        y2 = min(image_bgr.shape[0], y + h + margin)
        face    = image_bgr[y1:y2, x1:x2]
        resized = cv2.resize(face, (self.img_size, self.img_size))
        rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)

    def predict(self, image_bgr: np.ndarray, model_type: str = 'mobilenet') -> dict:
        start_time = time.time()

        if self.model is None:
            raise RuntimeError('Modèle IA non disponible')

        faces_bbox = self.detect_faces(image_bgr)
        results    = []

        if faces_bbox:
            face_inputs  = []
            valid_bboxes = []
            for bbox in faces_bbox:
                try:
                    face_inputs.append(self.preprocess_face(image_bgr, tuple(bbox))[0])
                    valid_bboxes.append(bbox)
                except Exception as e:
                    logger.error(f'Prétraitement : {e}')

            if face_inputs:
                batch       = np.array(face_inputs)
                predictions = self.model.predict(batch, verbose=0)
                age_preds    = predictions[0]
                gender_preds = predictions[1]

                for idx, bbox in enumerate(valid_bboxes):
                    age_probs   = age_preds[idx]
                    gender_prob = float(gender_preds[idx][0])

                    age_idx  = int(np.argmax(age_probs))
                    age_conf = float(age_probs[age_idx])
                    age_min, age_max, age_label = AGE_GROUPS[age_idx]

                    gender      = 'male' if gender_prob <= 0.5 else 'female'
                    gender_conf = (1 - gender_prob) if gender == 'male' else gender_prob

                    results.append({
                        'face_index':        idx,
                        'bbox': {
                            'x': int(bbox[0]), 'y': int(bbox[1]),
                            'w': int(bbox[2]), 'h': int(bbox[3]),
                        },
                        'gender':            gender,
                        'gender_confidence': round(gender_conf, 4),
                        'age_group':         age_label,
                        'age_min':           age_min,
                        'age_max':           age_max,
                        'age_confidence':    round(age_conf, 4),
                        'age_probabilities': [round(float(p), 4) for p in age_probs],
                    })

        return {
            'faces':              results,
            'face_count':         len(results),
            'processing_time_ms': round((time.time() - start_time) * 1000, 2),
            'model_used':         'mobilenet_v4',
        }

    def anonymize_image(self, image_bgr: np.ndarray) -> np.ndarray:
        faces  = self.detect_faces(image_bgr)
        result = image_bgr.copy()
        for (x, y, w, h) in faces:
            result[y:y+h, x:x+w] = cv2.GaussianBlur(
                result[y:y+h, x:x+w], (99, 99), 30
            )
        return result

    def draw_predictions(self, image_bgr: np.ndarray, predictions: list) -> np.ndarray:
        result = image_bgr.copy()
        for pred in predictions:
            b = pred['bbox']
            x, y, w, h = b['x'], b['y'], b['w'], b['h']
            color = (255, 100, 50) if pred['gender'] == 'male' else (50, 100, 255)
            cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)
            label = (f"{pred['gender'].upper()} {round(pred['gender_confidence']*100)}% | "
                     f"{pred['age_group']} {round(pred['age_confidence']*100)}%")
            cv2.putText(result, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return result


ai_service = AIPredictionService()