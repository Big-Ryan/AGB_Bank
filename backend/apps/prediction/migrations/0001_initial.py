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
            name='ImageUpload',
            fields=[
                ('id', models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ('original_image', models.ImageField(upload_to='uploads/originals/%Y/%m/%d/')),
                ('encrypted_image_path', models.CharField(blank=True, max_length=500)),
                ('anonymized_image', models.ImageField(blank=True, null=True, upload_to='uploads/anonymized/%Y/%m/%d/')),
                ('source', models.CharField(choices=[
                    ('upload', 'Upload fichier'), ('webcam', 'Webcam'), ('api', 'API externe'),
                ], default='upload', max_length=20)),
                ('status', models.CharField(choices=[
                    ('pending', 'En attente'), ('processing', 'En cours'),
                    ('completed', 'Terminé'), ('failed', 'Échec'),
                ], default='pending', max_length=20)),
                ('is_anonymized', models.BooleanField(default=False)),
                ('file_size', models.PositiveIntegerField(default=0)),
                ('mime_type', models.CharField(blank=True, max_length=50)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('processed_at', models.DateTimeField(blank=True, null=True)),
                ('user', models.ForeignKey(
                    blank=True, null=True,
                    on_delete=django.db.models.deletion.SET_NULL,
                    related_name='image_uploads', to='users.user',
                )),
            ],
            options={'db_table': 'image_uploads', 'ordering': ['-created_at']},
        ),
        migrations.CreateModel(
            name='Prediction',
            fields=[
                ('id', models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ('face_index', models.PositiveSmallIntegerField(default=0)),
                ('predicted_gender', models.CharField(choices=[
                    ('male', 'Masculin'), ('female', 'Féminin'),
                ], max_length=10)),
                ('gender_confidence', models.FloatField()),
                ('predicted_age_group', models.CharField(max_length=50)),
                ('predicted_age_min', models.PositiveSmallIntegerField()),
                ('predicted_age_max', models.PositiveSmallIntegerField()),
                ('age_confidence', models.FloatField()),
                ('face_bbox_x', models.IntegerField(default=0)),
                ('face_bbox_y', models.IntegerField(default=0)),
                ('face_bbox_w', models.IntegerField(default=0)),
                ('face_bbox_h', models.IntegerField(default=0)),
                ('model_used', models.CharField(choices=[
                    ('cnn', 'CNN Custom'), ('mobilenet', 'MobileNetV2'),
                ], default='cnn', max_length=20)),
                ('processing_time_ms', models.FloatField(default=0)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('image', models.ForeignKey(
                    on_delete=django.db.models.deletion.CASCADE,
                    related_name='predictions', to='prediction.imageupload',
                )),
            ],
            options={'db_table': 'predictions', 'ordering': ['-created_at']},
        ),
        migrations.AddIndex(
            model_name='prediction',
            index=models.Index(fields=['predicted_gender'], name='pred_gender_idx'),
        ),
        migrations.AddIndex(
            model_name='prediction',
            index=models.Index(fields=['predicted_age_group'], name='pred_age_idx'),
        ),
        migrations.AddIndex(
            model_name='prediction',
            index=models.Index(fields=['created_at'], name='pred_created_idx'),
        ),
    ]