from django.db import migrations, models
import django.db.models.deletion
import uuid


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        ('users', '0001_initial'),
    ]

    operations = [
        migrations.CreateModel(
            name='DailyStats',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False)),
                ('date', models.DateField(unique=True)),
                ('total_predictions', models.PositiveIntegerField(default=0)),
                ('total_images', models.PositiveIntegerField(default=0)),
                ('male_count', models.PositiveIntegerField(default=0)),
                ('female_count', models.PositiveIntegerField(default=0)),
                ('age_0_10', models.PositiveIntegerField(default=0)),
                ('age_11_20', models.PositiveIntegerField(default=0)),
                ('age_21_30', models.PositiveIntegerField(default=0)),
                ('age_31_40', models.PositiveIntegerField(default=0)),
                ('age_41_50', models.PositiveIntegerField(default=0)),
                ('age_51_60', models.PositiveIntegerField(default=0)),
                ('age_61_plus', models.PositiveIntegerField(default=0)),
                ('avg_gender_confidence', models.FloatField(default=0)),
                ('avg_age_confidence', models.FloatField(default=0)),
                ('avg_processing_time_ms', models.FloatField(default=0)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('updated_at', models.DateTimeField(auto_now=True)),
            ],
            options={'db_table': 'daily_stats', 'ordering': ['-date']},
        ),
        migrations.CreateModel(
            name='AuditLog',
            fields=[
                ('id', models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ('action', models.CharField(choices=[
                    ('predict', 'Prédiction'), ('upload', 'Upload image'),
                    ('export', 'Export rapport'), ('delete', 'Suppression données'),
                    ('login', 'Connexion'), ('logout', 'Déconnexion'),
                ], max_length=20)),
                ('resource_type', models.CharField(blank=True, max_length=50)),
                ('resource_id', models.CharField(blank=True, max_length=100)),
                ('ip_address', models.GenericIPAddressField(blank=True, null=True)),
                ('user_agent', models.TextField(blank=True)),
                ('details', models.JSONField(blank=True, default=dict)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('user', models.ForeignKey(
                    blank=True, null=True,
                    on_delete=django.db.models.deletion.SET_NULL,
                    to='users.user',
                )),
            ],
            options={
                'db_table': 'audit_logs',
                'ordering': ['-created_at'],
            },
        ),
        migrations.CreateModel(
            name='ClientSegment',
            fields=[
                ('id', models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ('name', models.CharField(max_length=100)),
                ('segment_type', models.CharField(choices=[
                    ('youth', 'Jeunes (18-30)'), ('adult', 'Adultes (31-50)'),
                    ('senior', 'Seniors (51+)'), ('premium', 'Premium'), ('custom', 'Personnalisé'),
                ], max_length=20)),
                ('description', models.TextField(blank=True)),
                ('age_min', models.PositiveSmallIntegerField(blank=True, null=True)),
                ('age_max', models.PositiveSmallIntegerField(blank=True, null=True)),
                ('gender_filter', models.CharField(blank=True, max_length=10)),
                ('count', models.PositiveIntegerField(default=0)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('created_by', models.ForeignKey(
                    null=True, on_delete=django.db.models.deletion.SET_NULL,
                    to='users.user',
                )),
            ],
            options={'db_table': 'client_segments'},
        ),
        migrations.AddIndex(
            model_name='auditlog',
            index=models.Index(fields=['action', 'created_at'], name='audit_logs_action_idx'),
        ),
        migrations.AddIndex(
            model_name='auditlog',
            index=models.Index(fields=['user', 'created_at'], name='audit_logs_user_idx'),
        ),
    ]