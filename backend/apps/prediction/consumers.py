"""
App Prediction — WebSocket Consumer (webcam temps réel)
"""
import base64
import json
import logging
import numpy as np
import cv2
from channels.generic.websocket import AsyncWebsocketConsumer
from channels.db import database_sync_to_async

logger = logging.getLogger(__name__)


class WebcamPredictionConsumer(AsyncWebsocketConsumer):
    """
    WebSocket endpoint : ws://localhost:8000/ws/predict/
    Reçoit des frames base64 depuis le frontend et retourne les prédictions.
    """

    async def connect(self):
        await self.accept()
        logger.info(f'WebSocket connecté : {self.channel_name}')
        await self.send(json.dumps({
            'type': 'connection_established',
            'message': 'Connexion WebSocket établie. Envoyez des frames.'
        }))

    async def disconnect(self, close_code):
        logger.info(f'WebSocket déconnecté : {self.channel_name} (code: {close_code})')

    async def receive(self, text_data):
        """
        Reçoit une frame encodée en base64 depuis le navigateur.
        Format attendu :
        {
            "type": "frame",
            "data": "data:image/jpeg;base64,...",
            "model": "cnn"  // optionnel
        }
        """
        try:
            payload = json.loads(text_data)
            msg_type = payload.get('type', 'frame')

            if msg_type == 'ping':
                await self.send(json.dumps({'type': 'pong'}))
                return

            if msg_type != 'frame':
                return

            # Décoder la frame base64
            frame_data = payload.get('data', '')
            model_type = payload.get('model', 'cnn')

            if ',' in frame_data:
                frame_data = frame_data.split(',')[1]

            img_bytes = base64.b64decode(frame_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if image_bgr is None:
                await self.send(json.dumps({
                    'type': 'error',
                    'message': 'Frame invalide'
                }))
                return

            # Prédiction (exécutée en thread séparé pour ne pas bloquer)
            result = await self._predict_async(image_bgr, model_type)

            await self.send(json.dumps({
                'type': 'prediction',
                **result
            }))

        except json.JSONDecodeError:
            await self.send(json.dumps({'type': 'error', 'message': 'JSON invalide'}))
        except Exception as e:
            logger.error(f'Erreur WebSocket : {e}')
            await self.send(json.dumps({'type': 'error', 'message': str(e)}))

    @database_sync_to_async
    def _predict_async(self, image_bgr: np.ndarray, model_type: str) -> dict:
        """Exécute la prédiction dans un thread de pool (sync vers async)"""
        from .ai_service import ai_service
        return ai_service.predict(image_bgr, model_type=model_type)
