"""
App Analytics — Vues dashboard et statistiques KYC
"""
import logging
from datetime import timedelta
from django.utils import timezone
from django.db.models import Count, Avg, Q
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated
from drf_spectacular.utils import extend_schema

from .models import DailyStats, AuditLog
from apps.prediction.models import Prediction, ImageUpload

logger = logging.getLogger(__name__)


class DashboardSummaryView(APIView):
    """
    GET /api/v1/analytics/dashboard/
    Résumé global pour le tableau de bord.
    """
    @extend_schema(summary='Tableau de bord — résumé', tags=['Analytics'])
    def get(self, request):
        today = timezone.now().date()
        last_30_days = today - timedelta(days=30)
        last_7_days = today - timedelta(days=7)

        # Totaux globaux
        total_predictions = Prediction.objects.count()
        total_images = ImageUpload.objects.filter(status='completed').count()

        # Période 30 jours
        predictions_30d = Prediction.objects.filter(
            created_at__date__gte=last_30_days
        )
        predictions_7d = Prediction.objects.filter(
            created_at__date__gte=last_7_days
        )

        # Distribution genre
        gender_dist = predictions_30d.values('predicted_gender').annotate(
            count=Count('id')
        )
        gender_data = {g['predicted_gender']: g['count'] for g in gender_dist}

        # Distribution âge
        age_dist = predictions_30d.values('predicted_age_group').annotate(
            count=Count('id')
        ).order_by('predicted_age_group')

        # Évolution journalière (7 derniers jours)
        daily_stats = DailyStats.objects.filter(
            date__gte=last_7_days
        ).order_by('date').values(
            'date', 'total_predictions', 'male_count', 'female_count'
        )

        # Confiances moyennes
        avg_confidence = predictions_30d.aggregate(
            avg_gender=Avg('gender_confidence'),
            avg_age=Avg('age_confidence'),
            avg_time=Avg('processing_time_ms'),
        )

        return Response({
            'summary': {
                'total_predictions': total_predictions,
                'total_images': total_images,
                'predictions_last_30d': predictions_30d.count(),
                'predictions_last_7d': predictions_7d.count(),
                'avg_gender_confidence': round(avg_confidence['avg_gender'] or 0, 3),
                'avg_age_confidence': round(avg_confidence['avg_age'] or 0, 3),
                'avg_processing_time_ms': round(avg_confidence['avg_time'] or 0, 1),
            },
            'gender_distribution': {
                'male': gender_data.get('male', 0),
                'female': gender_data.get('female', 0),
            },
            'age_distribution': [
                {'group': item['predicted_age_group'], 'count': item['count']}
                for item in age_dist
            ],
            'daily_evolution': list(daily_stats),
        })


class AgeDistributionView(APIView):
    """
    GET /api/v1/analytics/age-distribution/
    Distribution détaillée des tranches d'âge.
    """
    @extend_schema(summary='Distribution des âges', tags=['Analytics'])
    def get(self, request):
        days = int(request.query_params.get('days', 30))
        since = timezone.now().date() - timedelta(days=days)

        dist = Prediction.objects.filter(
            created_at__date__gte=since
        ).values('predicted_age_group', 'predicted_gender').annotate(
            count=Count('id'),
            avg_confidence=Avg('age_confidence'),
        ).order_by('predicted_age_group')

        return Response({'data': list(dist), 'period_days': days})


class GenderDistributionView(APIView):
    """
    GET /api/v1/analytics/gender-distribution/
    """
    @extend_schema(summary='Distribution des genres', tags=['Analytics'])
    def get(self, request):
        days = int(request.query_params.get('days', 30))
        since = timezone.now().date() - timedelta(days=days)

        dist = Prediction.objects.filter(
            created_at__date__gte=since
        ).values('predicted_gender').annotate(
            count=Count('id'),
            avg_confidence=Avg('gender_confidence'),
        )

        total = sum(d['count'] for d in dist)
        data = []
        for d in dist:
            data.append({
                **d,
                'percentage': round(d['count'] / total * 100, 1) if total > 0 else 0,
            })

        return Response({'data': data, 'total': total, 'period_days': days})


class ModelPerformanceView(APIView):
    """
    GET /api/v1/analytics/model-performance/
    Comparaison CNN vs MobileNetV2.
    """
    @extend_schema(summary='Performance des modèles', tags=['Analytics'])
    def get(self, request):
        perf = Prediction.objects.values('model_used').annotate(
            count=Count('id'),
            avg_gender_conf=Avg('gender_confidence'),
            avg_age_conf=Avg('age_confidence'),
            avg_time=Avg('processing_time_ms'),
        )
        return Response({'data': list(perf)})


class ExportReportView(APIView):
    """
    POST /api/v1/analytics/export/
    Génère un rapport PDF des statistiques (tâche Celery).
    """
    @extend_schema(summary='Exporter rapport PDF', tags=['Analytics'])
    def post(self, request):
        from apps.prediction.tasks import generate_pdf_report_task
        filters = request.data.get('filters', {})
        task = generate_pdf_report_task.delay(str(request.user.id), filters)
        return Response({
            'task_id': task.id,
            'message': 'Rapport en cours de génération. Consultez /analytics/export/status/<task_id>/'
        })


class ExportStatusView(APIView):
    """
    GET /api/v1/analytics/export/status/<task_id>/
    Vérifie le statut d'un export PDF.
    """
    @extend_schema(summary='Statut export PDF', tags=['Analytics'])
    def get(self, request, task_id):
        from celery.result import AsyncResult
        result = AsyncResult(task_id)

        if result.ready():
            if result.successful():
                return Response({'status': 'completed', 'result': result.result})
            return Response({'status': 'failed', 'error': str(result.result)})

        return Response({'status': 'pending', 'task_id': task_id})
