"""
App Prediction — Tâches Celery asynchrones
"""
import logging
from celery import shared_task
from django.utils import timezone

logger = logging.getLogger(__name__)


@shared_task(bind=True, queue='predictions', max_retries=3)
def process_prediction_async(self, upload_id: str):
    """
    Met à jour les statistiques après une prédiction.
    Exécuté en arrière-plan pour ne pas bloquer l'API.
    """
    try:
        from apps.prediction.models import ImageUpload, Prediction
        from apps.analytics.models import DailyStats

        upload = ImageUpload.objects.prefetch_related('predictions').get(id=upload_id)
        predictions = upload.predictions.all()

        if not predictions.exists():
            return {'status': 'no_predictions'}

        today = timezone.now().date()
        stats, _ = DailyStats.objects.get_or_create(date=today)

        male_count = predictions.filter(predicted_gender='male').count()
        female_count = predictions.filter(predicted_gender='female').count()

        stats.total_predictions += predictions.count()
        stats.total_images += 1
        stats.male_count += male_count
        stats.female_count += female_count

        # Distribution par tranche d'âge
        age_map = {
            '0-10': 'age_0_10',
            '11-20': 'age_11_20',
            '21-30': 'age_21_30',
            '31-40': 'age_31_40',
            '41-50': 'age_41_50',
            '51-60': 'age_51_60',
            '61+': 'age_61_plus',
        }
        for pred in predictions:
            field = age_map.get(pred.predicted_age_group)
            if field:
                setattr(stats, field, getattr(stats, field) + 1)

        stats.save()
        logger.info(f'Stats mises à jour pour upload {upload_id}')
        return {'status': 'ok', 'upload_id': upload_id}

    except Exception as exc:
        logger.error(f'Erreur tâche Celery {upload_id}: {exc}')
        raise self.retry(exc=exc, countdown=30)


@shared_task(queue='exports')
def generate_pdf_report_task(user_id: str, filters: dict) -> dict:
    """
    Génère un rapport PDF des statistiques clients.
    Retourne le chemin du fichier généré.
    """
    try:
        from apps.analytics.pdf_generator import generate_stats_pdf
        pdf_path = generate_stats_pdf(user_id, filters)
        return {'status': 'ok', 'pdf_path': pdf_path}
    except Exception as e:
        logger.error(f'Erreur génération PDF: {e}')
        return {'status': 'error', 'message': str(e)}
