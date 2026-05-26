from django.contrib.auth import get_user_model
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from apps.authentication.serializers import UserProfileSerializer

User = get_user_model()


class UserListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        if not request.user.is_staff:
            return Response({'error': 'Accès refusé'}, status=status.HTTP_403_FORBIDDEN)
        users = User.objects.all().order_by('-created_at')
        return Response(UserProfileSerializer(users, many=True).data)


class UserDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, pk):
        if str(request.user.id) != str(pk) and not request.user.is_staff:
            return Response({'error': 'Accès refusé'}, status=status.HTTP_403_FORBIDDEN)
        try:
            user = User.objects.get(pk=pk)
            return Response(UserProfileSerializer(user).data)
        except User.DoesNotExist:
            return Response({'error': 'Non trouvé'}, status=status.HTTP_404_NOT_FOUND)
