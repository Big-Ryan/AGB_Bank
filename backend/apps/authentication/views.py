"""
App Authentication — Vues JWT (login, register, refresh, logout)
"""
import logging
from django.contrib.auth import get_user_model
from rest_framework import status
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.exceptions import TokenError
from drf_spectacular.utils import extend_schema

from .serializers import (
    RegisterSerializer,
    LoginSerializer,
    UserProfileSerializer,
)
from apps.analytics.models import AuditLog

logger = logging.getLogger(__name__)
User = get_user_model()


def get_client_ip(request):
    x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
    if x_forwarded_for:
        return x_forwarded_for.split(',')[0].strip()
    return request.META.get('REMOTE_ADDR')


class RegisterView(APIView):
    permission_classes = [AllowAny]

    @extend_schema(
        summary='Créer un compte',
        request=RegisterSerializer,
        tags=['Authentification'],
    )
    def post(self, request):
        serializer = RegisterSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        user = serializer.save()
        refresh = RefreshToken.for_user(user)

        AuditLog.objects.create(
            user=user,
            action=AuditLog.Action.LOGIN,
            ip_address=get_client_ip(request),
            details={'event': 'register'},
        )

        return Response({
            'message': 'Compte créé avec succès',
            'user': UserProfileSerializer(user).data,
            'tokens': {
                'access': str(refresh.access_token),
                'refresh': str(refresh),
            },
        }, status=status.HTTP_201_CREATED)


class LoginView(APIView):
    permission_classes = [AllowAny]

    @extend_schema(
        summary='Connexion',
        request=LoginSerializer,
        tags=['Authentification'],
    )
    def post(self, request):
        serializer = LoginSerializer(data=request.data, context={'request': request})
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        user = serializer.validated_data['user']
        refresh = RefreshToken.for_user(user)

        ip = get_client_ip(request)
        user.last_login_ip = ip
        user.save(update_fields=['last_login_ip'])

        AuditLog.objects.create(
            user=user,
            action=AuditLog.Action.LOGIN,
            ip_address=ip,
            user_agent=request.META.get('HTTP_USER_AGENT', ''),
        )

        return Response({
            'user': UserProfileSerializer(user).data,
            'tokens': {
                'access': str(refresh.access_token),
                'refresh': str(refresh),
            },
        })


class LogoutView(APIView):
    permission_classes = [IsAuthenticated]

    @extend_schema(summary='Déconnexion', tags=['Authentification'])
    def post(self, request):
        try:
            refresh_token = request.data.get('refresh')
            if refresh_token:
                token = RefreshToken(refresh_token)
                token.blacklist()

            AuditLog.objects.create(
                user=request.user,
                action=AuditLog.Action.LOGOUT,
                ip_address=get_client_ip(request),
            )
            return Response({'message': 'Déconnexion réussie'})
        except TokenError:
            return Response({'error': 'Token invalide'}, status=status.HTTP_400_BAD_REQUEST)


class ProfileView(APIView):
    permission_classes = [IsAuthenticated]

    @extend_schema(summary='Profil utilisateur', tags=['Authentification'])
    def get(self, request):
        return Response(UserProfileSerializer(request.user).data)

    @extend_schema(summary='Mettre à jour le profil', tags=['Authentification'])
    def patch(self, request):
        serializer = UserProfileSerializer(
            request.user, data=request.data, partial=True
        )
        if serializer.is_valid():
            serializer.save()
            return Response(serializer.data)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
