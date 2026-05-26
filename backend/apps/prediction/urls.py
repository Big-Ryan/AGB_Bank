# urls.py
from django.urls import path
from .views import PredictView, PredictionHistoryView, PredictionDetailView

urlpatterns = [
    path('predict/', PredictView.as_view(), name='predict'),
    path('history/', PredictionHistoryView.as_view(), name='prediction-history'),
    path('<uuid:upload_id>/', PredictionDetailView.as_view(), name='prediction-detail'),
]
