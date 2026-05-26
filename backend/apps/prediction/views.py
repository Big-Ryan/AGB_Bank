"""
App Prediction — Vues API REST
"""
import io
import logging
import numpy as np
import cv2
from PIL import Image
from django.utils import timezone
from rest_framework import status
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.permissions import IsAuthenticated
from drf_spectacular.utils import extend_schema, OpenApiParameter

from .models import ImageUpload, Prediction
from .serializers import (
    PredictionRequestSerializer,
    PredictionResultSerializer,
    ImageUploadSerializer,
)
from .ai_service import ai_service
from .tasks import process_prediction_async

logger = logging.getLogger(__name__)


class PredictView(APIView):
    """
    POST /api/v1/predictions/predict/
    Upload une image et prédit âge + genre pour chaque visage détecté.
    """
    parser_classes = [MultiPartParser, FormParser]

    @extend_schema(
        summary='Prédire âge et genre',
        description='Analyse une image faciale et retourne âge + genre pour chaque visage détecté.',
        request=PredictionRequestSerializer,
        responses={200: PredictionResultSerializer},
        tags=['Prédictions'],
    )
    def post(self, request):
        serializer = PredictionRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        image_file = request.FILES.get('image')
        model_type = serializer.validated_data.get('model_type', 'cnn')
        anonymize = serializer.validated_data.get('anonymize', False)

        try:
            # Lire l'image
            img_bytes = image_file.read()
            np_arr = np.frombuffer(img_bytes, np.uint8)
            image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if image_bgr is None:
                return Response(
                    {'error': 'Impossible de décoder l\'image'},
                    status=status.HTTP_400_BAD_REQUEST
                )

            # Enregistrer l'upload en base
            upload = ImageUpload.objects.create(
                user=request.user if request.user.is_authenticated else None,
                original_image=image_file,
                source=ImageUpload.Source.UPLOAD,
                status=ImageUpload.Status.PROCESSING,
                file_size=len(img_bytes),
                mime_type=image_file.content_type,
            )

            # Prédiction IA
            results = ai_service.predict(image_bgr, model_type=model_type)

            # Anonymisation si demandée
            anonymized_url = None
            if anonymize and results['face_count'] > 0:
                anon_img = ai_service.anonymize_image(image_bgr)
                # Sauvegarder l'image anonymisée
                anon_pil = Image.fromarray(cv2.cvtColor(anon_img, cv2.COLOR_BGR2RGB))
                anon_buffer = io.BytesIO()
                anon_pil.save(anon_buffer, format='JPEG', quality=85)
                from django.core.files.base import ContentFile
                upload.anonymized_image.save(
                    f'anon_{upload.id}.jpg',
                    ContentFile(anon_buffer.getvalue()),
                    save=False
                )
                upload.is_anonymized = True

            # Enregistrer les prédictions
            saved_predictions = []
            for face in results['faces']:
                pred = Prediction.objects.create(
                    image=upload,
                    face_index=face['face_index'],
                    predicted_gender=face['gender'],
                    gender_confidence=face['gender_confidence'],
                    predicted_age_group=face['age_group'],
                    predicted_age_min=face['age_min'],
                    predicted_age_max=face['age_max'],
                    age_confidence=face['age_confidence'],
                    face_bbox_x=face['bbox']['x'],
                    face_bbox_y=face['bbox']['y'],
                    face_bbox_w=face['bbox']['w'],
                    face_bbox_h=face['bbox']['h'],
                    model_used=model_type,
                    processing_time_ms=results['processing_time_ms'],
                )
                saved_predictions.append(pred)

            upload.status = ImageUpload.Status.COMPLETED
            upload.processed_at = timezone.now()
            upload.save()

            # Mettre à jour les stats de manière asynchrone
            process_prediction_async.delay(str(upload.id))

            return Response({
                'upload_id': str(upload.id),
                'face_count': results['face_count'],
                'processing_time_ms': results['processing_time_ms'],
                'model_used': results['model_used'],
                'predictions': results['faces'],
                'anonymized_image_url': (
                    request.build_absolute_uri(upload.anonymized_image.url)
                    if upload.anonymized_image else None
                ),
                'image_url': request.build_absolute_uri(upload.original_image.url),
            }, status=status.HTTP_200_OK)

        except RuntimeError as e:
            logger.error(f'Erreur service IA : {e}')
            return Response(
                {'error': 'Modèle IA non disponible. Vérifier que les modèles sont entraînés.'},
                status=status.HTTP_503_SERVICE_UNAVAILABLE
            )
        except Exception as e:
            logger.exception(f'Erreur inattendue : {e}')
            return Response(
                {'error': 'Erreur interne du serveur'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class PredictionHistoryView(APIView):
    """
    GET /api/v1/predictions/history/
    Historique des prédictions de l'utilisateur connecté.
    """
    @extend_schema(
        summary='Historique des prédictions',
        tags=['Prédictions'],
    )
    def get(self, request):
        uploads = ImageUpload.objects.filter(
            user=request.user
        ).prefetch_related('predictions').order_by('-created_at')[:50]

        data = []
        for upload in uploads:
            data.append({
                'upload_id': str(upload.id),
                'source': upload.source,
                'status': upload.status,
                'face_count': upload.predictions.count(),
                'created_at': upload.created_at.isoformat(),
                'predictions': [
                    {
                        'gender': p.predicted_gender,
                        'gender_confidence': p.gender_confidence,
                        'age_group': p.predicted_age_group,
                        'age_confidence': p.age_confidence,
                    }
                    for p in upload.predictions.all()
                ],
            })

        return Response({'results': data, 'count': len(data)})


class PredictionDetailView(APIView):
    """
    GET /api/v1/predictions/<upload_id>/
    Détail d'une prédiction.
    """
    @extend_schema(summary='Détail d\'une prédiction', tags=['Prédictions'])
    def get(self, request, upload_id):
        try:
            upload = ImageUpload.objects.prefetch_related('predictions').get(
                id=upload_id,
                user=request.user
            )
        except ImageUpload.DoesNotExist:
            return Response({'error': 'Non trouvé'}, status=status.HTTP_404_NOT_FOUND)

        return Response({
            'upload_id': str(upload.id),
            'image_url': request.build_absolute_uri(upload.original_image.url),
            'anonymized_url': (
                request.build_absolute_uri(upload.anonymized_image.url)
                if upload.anonymized_image else None
            ),
            'source': upload.source,
            'status': upload.status,
            'created_at': upload.created_at.isoformat(),
            'predictions': [
                {
                    'id': str(p.id),
                    'face_index': p.face_index,
                    'gender': p.predicted_gender,
                    'gender_confidence': p.gender_confidence,
                    'age_group': p.predicted_age_group,
                    'age_min': p.predicted_age_min,
                    'age_max': p.predicted_age_max,
                    'age_confidence': p.age_confidence,
                    'bbox': p.face_bbox,
                    'model_used': p.model_used,
                    'processing_time_ms': p.processing_time_ms,
                }
                for p in upload.predictions.all()
            ],
        })
