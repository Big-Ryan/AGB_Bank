"""
App Analytics — Statistiques et tableau de bord KYC
"""
import uuid
from django.db import models
from django.conf import settings


class DailyStats(models.Model):
    """Statistiques journalières agrégées (pour le dashboard)"""

    date = models.DateField(unique=True)
    total_predictions = models.PositiveIntegerField(default=0)
    total_images = models.PositiveIntegerField(default=0)
    male_count = models.PositiveIntegerField(default=0)
    female_count = models.PositiveIntegerField(default=0)

    # Distribution par tranche d'âge
    age_0_10 = models.PositiveIntegerField(default=0)
    age_11_20 = models.PositiveIntegerField(default=0)
    age_21_30 = models.PositiveIntegerField(default=0)
    age_31_40 = models.PositiveIntegerField(default=0)
    age_41_50 = models.PositiveIntegerField(default=0)
    age_51_60 = models.PositiveIntegerField(default=0)
    age_61_plus = models.PositiveIntegerField(default=0)

    avg_gender_confidence = models.FloatField(default=0)
    avg_age_confidence = models.FloatField(default=0)
    avg_processing_time_ms = models.FloatField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'daily_stats'
        verbose_name = 'Statistiques journalières'
        ordering = ['-date']

    def __str__(self):
        return f'Stats {self.date} — {self.total_predictions} prédictions'

    @property
    def gender_distribution(self):
        total = self.male_count + self.female_count
        if total == 0:
            return {'male': 0, 'female': 0}
        return {
            'male': round(self.male_count / total * 100, 1),
            'female': round(self.female_count / total * 100, 1),
        }


class ClientSegment(models.Model):
    """Segment client défini par l'institution bancaire"""

    class SegmentType(models.TextChoices):
        YOUTH = 'youth', 'Jeunes (18-30)'
        ADULT = 'adult', 'Adultes (31-50)'
        SENIOR = 'senior', 'Seniors (51+)'
        PREMIUM = 'premium', 'Premium'
        CUSTOM = 'custom', 'Personnalisé'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=100)
    segment_type = models.CharField(max_length=20, choices=SegmentType.choices)
    description = models.TextField(blank=True)
    age_min = models.PositiveSmallIntegerField(null=True, blank=True)
    age_max = models.PositiveSmallIntegerField(null=True, blank=True)
    gender_filter = models.CharField(max_length=10, blank=True)
    count = models.PositiveIntegerField(default=0)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'client_segments'
        verbose_name = 'Segment client'
        verbose_name_plural = 'Segments clients'

    def __str__(self):
        return f'{self.name} ({self.segment_type})'


class AuditLog(models.Model):
    """Journal d'audit pour traçabilité KYC/RGPD"""

    class Action(models.TextChoices):
        PREDICT = 'predict', 'Prédiction'
        UPLOAD = 'upload', 'Upload image'
        EXPORT = 'export', 'Export rapport'
        DELETE = 'delete', 'Suppression données'
        LOGIN = 'login', 'Connexion'
        LOGOUT = 'logout', 'Déconnexion'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True, blank=True
    )
    action = models.CharField(max_length=20, choices=Action.choices)
    resource_type = models.CharField(max_length=50, blank=True)
    resource_id = models.CharField(max_length=100, blank=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.TextField(blank=True)
    details = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'audit_logs'
        verbose_name = 'Log d\'audit'
        verbose_name_plural = 'Logs d\'audit'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['action', 'created_at']),
            models.Index(fields=['user', 'created_at']),
        ]
