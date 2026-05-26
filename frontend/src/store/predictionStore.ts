/**
 * Store Zustand — Prédictions
 */
import { create } from 'zustand';
import { predictionAPI } from '../services/api';

export interface FaceResult {
  face_index: number;
  gender: 'male' | 'female';
  gender_confidence: number;
  age_group: string;
  age_min: number;
  age_max: number;
  age_confidence: number;
  bbox: { x: number; y: number; w: number; h: number };
  age_probabilities?: number[];
}

export interface PredictionResult {
  upload_id: string;
  face_count: number;
  processing_time_ms: number;
  model_used: string;
  predictions: FaceResult[];
  image_url: string | null;
  anonymized_image_url: string | null;
}

export interface HistoryItem {
  upload_id: string;
  source: string;
  status: string;
  face_count: number;
  created_at: string;
  predictions: Partial<FaceResult>[];
}

interface PredictionState {
  currentResult: PredictionResult | null;
  history: HistoryItem[];
  isLoading: boolean;
  error: string | null;
  selectedModel: 'cnn' | 'mobilenet';
  anonymize: boolean;
  predict: (file: File) => Promise<void>;
  loadHistory: () => Promise<void>;
  setModel: (model: 'cnn' | 'mobilenet') => void;
  setAnonymize: (val: boolean) => void;
  clearResult: () => void;
  clearError: () => void;
}

export const usePredictionStore = create<PredictionState>((set, get) => ({
  currentResult: null,
  history: [],
  isLoading: false,
  error: null,
  selectedModel: 'cnn',
  anonymize: false,

  predict: async (file) => {
    set({ isLoading: true, error: null, currentResult: null });
    try {
      const { selectedModel, anonymize } = get();
      const res = await predictionAPI.predict(file, selectedModel, anonymize);
      set({ currentResult: res.data, isLoading: false });
    } catch (err: any) {
      const msg = err.response?.data?.error || 'Erreur lors de la prédiction';
      set({ error: msg, isLoading: false });
      throw err;
    }
  },

  loadHistory: async () => {
    try {
      const res = await predictionAPI.history();
      set({ history: res.data.results });
    } catch {
      set({ history: [] });
    }
  },

  setModel: (model) => set({ selectedModel: model }),
  setAnonymize: (val) => set({ anonymize: val }),
  clearResult: () => set({ currentResult: null }),
  clearError: () => set({ error: null }),
}));
