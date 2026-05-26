/**
 * Service API — Axios configuré avec JWT auto-refresh
 */
import axios, { AxiosInstance, InternalAxiosRequestConfig } from 'axios';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

const api: AxiosInstance = axios.create({
  baseURL: API_URL,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

// Intercepteur : ajoute le token JWT à chaque requête
api.interceptors.request.use((config: InternalAxiosRequestConfig) => {
  const token = localStorage.getItem('access_token');
  if (token && config.headers) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// Intercepteur : refresh token automatique si 401
api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error.config;

    if (error.response?.status === 401 && !originalRequest._retry) {
      originalRequest._retry = true;
      const refreshToken = localStorage.getItem('refresh_token');

      if (refreshToken) {
        try {
          const res = await axios.post(`${API_URL}/auth/refresh/`, {
            refresh: refreshToken,
          });
          const newAccess = res.data.access;
          localStorage.setItem('access_token', newAccess);
          originalRequest.headers.Authorization = `Bearer ${newAccess}`;
          return api(originalRequest);
        } catch {
          localStorage.removeItem('access_token');
          localStorage.removeItem('refresh_token');
          window.location.href = '/login';
        }
      } else {
        window.location.href = '/login';
      }
    }
    return Promise.reject(error);
  }
);

// ========================
// Auth endpoints
// ========================
export const authAPI = {
  login: (email: string, password: string) =>
    api.post('/auth/login/', { email, password }),

  register: (data: {
    email: string; password: string; password_confirm: string;
    first_name: string; last_name: string; institution?: string;
  }) => api.post('/auth/register/', data),

  logout: (refresh: string) =>
    api.post('/auth/logout/', { refresh }),

  profile: () => api.get('/auth/profile/'),

  updateProfile: (data: Partial<{ first_name: string; last_name: string; institution: string }>) =>
    api.patch('/auth/profile/', data),
};

// ========================
// Prediction endpoints
// ========================
export const predictionAPI = {
  predict: (file: File, modelType: 'cnn' | 'mobilenet' = 'cnn', anonymize = false) => {
    const formData = new FormData();
    formData.append('image', file);
    formData.append('model_type', modelType);
    formData.append('anonymize', String(anonymize));
    return api.post('/predictions/predict/', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },

  history: () => api.get('/predictions/history/'),

  detail: (uploadId: string) => api.get(`/predictions/${uploadId}/`),
};

// ========================
// Analytics endpoints
// ========================
export const analyticsAPI = {
  dashboard: () => api.get('/analytics/dashboard/'),
  ageDistribution: (days = 30) => api.get(`/analytics/age-distribution/?days=${days}`),
  genderDistribution: (days = 30) => api.get(`/analytics/gender-distribution/?days=${days}`),
  modelPerformance: () => api.get('/analytics/model-performance/'),
  exportReport: (filters = {}) => api.post('/analytics/export/', { filters }),
  exportStatus: (taskId: string) => api.get(`/analytics/export/status/${taskId}/`),
};

export default api;