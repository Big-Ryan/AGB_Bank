"""
App Prediction — Serializers DRF
"""
from rest_framework import serializers
from .models import ImageUpload, Prediction


class PredictionRequestSerializer(serializers.Serializer):
    image = serializers.ImageField()
    model_type = serializers.ChoiceField(
        choices=['cnn', 'mobilenet'],
        default='cnn',
        required=False
    )
    anonymize = serializers.BooleanField(default=False, required=False)


class FaceResultSerializer(serializers.Serializer):
    face_index = serializers.IntegerField()
    gender = serializers.CharField()
    gender_confidence = serializers.FloatField()
    age_group = serializers.CharField()
    age_min = serializers.IntegerField()
    age_max = serializers.IntegerField()
    age_confidence = serializers.FloatField()
    bbox = serializers.DictField()


class PredictionResultSerializer(serializers.Serializer):
    upload_id = serializers.UUIDField()
    face_count = serializers.IntegerField()
    processing_time_ms = serializers.FloatField()
    model_used = serializers.CharField()
    predictions = FaceResultSerializer(many=True)
    image_url = serializers.URLField(allow_null=True)
    anonymized_image_url = serializers.URLField(allow_null=True)


class PredictionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Prediction
        fields = [
            'id', 'face_index', 'predicted_gender', 'gender_confidence',
            'predicted_age_group', 'predicted_age_min', 'predicted_age_max',
            'age_confidence', 'face_bbox_x', 'face_bbox_y',
            'face_bbox_w', 'face_bbox_h', 'model_used',
            'processing_time_ms', 'created_at',
        ]


class ImageUploadSerializer(serializers.ModelSerializer):
    predictions = PredictionSerializer(many=True, read_only=True)

    class Meta:
        model = ImageUpload
        fields = [
            'id', 'source', 'status', 'is_anonymized',
            'file_size', 'created_at', 'processed_at', 'predictions',
        ]
