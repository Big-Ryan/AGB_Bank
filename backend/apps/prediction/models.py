"""
App Prediction — Modèles Image et Prédiction
"""
import uuid
from django.db import models
from django.conf import settings


class ImageUpload(models.Model):
    """Image soumise pour analyse"""

    class Source(models.TextChoices):
        UPLOAD = 'upload', 'Upload fichier'
        WEBCAM = 'webcam', 'Webcam'
        API = 'api', 'API externe'

    class Status(models.TextChoices):
        PENDING = 'pending', 'En attente'
        PROCESSING = 'processing', 'En cours'
        COMPLETED = 'completed', 'Terminé'
        FAILED = 'failed', 'Échec'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name='image_uploads'
    )
    original_image = models.ImageField(upload_to='uploads/originals/%Y/%m/%d/')
    encrypted_image_path = models.CharField(max_length=500, blank=True)
    anonymized_image = models.ImageField(
        upload_to='uploads/anonymized/%Y/%m/%d/',
        null=True, blank=True
    )
    source = models.CharField(max_length=20, choices=Source.choices, default=Source.UPLOAD)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.PENDING)
    is_anonymized = models.BooleanField(default=False)
    file_size = models.PositiveIntegerField(default=0)
    mime_type = models.CharField(max_length=50, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        db_table = 'image_uploads'
        verbose_name = 'Image uploadée'
        verbose_name_plural = 'Images uploadées'
        ordering = ['-created_at']

    def __str__(self):
        return f'Image {self.id} ({self.source}) - {self.status}'


class Prediction(models.Model):
    """Résultat de prédiction âge/genre pour un visage détecté"""

    class GenderChoice(models.TextChoices):
        MALE = 'male', 'Masculin'
        FEMALE = 'female', 'Féminin'

    class ModelUsed(models.TextChoices):
        CNN = 'cnn', 'CNN Custom'
        MOBILENET = 'mobilenet', 'MobileNetV2'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    image = models.ForeignKey(
        ImageUpload,
        on_delete=models.CASCADE,
        related_name='predictions'
    )
    face_index = models.PositiveSmallIntegerField(default=0)  # Si plusieurs visages

    # Résultats
    predicted_gender = models.CharField(max_length=10, choices=GenderChoice.choices)
    gender_confidence = models.FloatField()

    predicted_age_group = models.CharField(max_length=50)  # ex: "21-30"
    predicted_age_min = models.PositiveSmallIntegerField()
    predicted_age_max = models.PositiveSmallIntegerField()
    age_confidence = models.FloatField()

    # Localisation du visage dans l'image
    face_bbox_x = models.IntegerField(default=0)
    face_bbox_y = models.IntegerField(default=0)
    face_bbox_w = models.IntegerField(default=0)
    face_bbox_h = models.IntegerField(default=0)

    # Meta
    model_used = models.CharField(max_length=20, choices=ModelUsed.choices, default=ModelUsed.CNN)
    processing_time_ms = models.FloatField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'predictions'
        verbose_name = 'Prédiction'
        verbose_name_plural = 'Prédictions'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['predicted_gender']),
            models.Index(fields=['predicted_age_group']),
            models.Index(fields=['created_at']),
        ]

    def __str__(self):
        return (
            f'Prédiction {self.id} — '
            f'{self.predicted_gender} / {self.predicted_age_group} '
            f'(conf: {self.gender_confidence:.2f})'
        )

    @property
    def face_bbox(self):
        return {
            'x': self.face_bbox_x,
            'y': self.face_bbox_y,
            'w': self.face_bbox_w,
            'h': self.face_bbox_h,
        }
