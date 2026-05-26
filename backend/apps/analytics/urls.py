from django.urls import path
from .views import (
    DashboardSummaryView,
    AgeDistributionView,
    GenderDistributionView,
    ModelPerformanceView,
    ExportReportView,
    ExportStatusView,
)

urlpatterns = [
    path('dashboard/', DashboardSummaryView.as_view(), name='analytics-dashboard'),
    path('age-distribution/', AgeDistributionView.as_view(), name='age-distribution'),
    path('gender-distribution/', GenderDistributionView.as_view(), name='gender-distribution'),
    path('model-performance/', ModelPerformanceView.as_view(), name='model-performance'),
    path('export/', ExportReportView.as_view(), name='export-report'),
    path('export/status/<str:task_id>/', ExportStatusView.as_view(), name='export-status'),
]
