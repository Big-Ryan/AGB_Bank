/**
 * Service WebSocket — Streaming webcam vers Django Channels
 */

const WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000';

export interface WebcamPrediction {
  type: 'prediction' | 'error' | 'connection_established';
  faces?: FaceResult[];
  face_count?: number;
  processing_time_ms?: number;
  model_used?: string;
  message?: string;
}

export interface FaceResult {
  face_index: number;
  gender: 'male' | 'female';
  gender_confidence: number;
  age_group: string;
  age_min: number;
  age_max: number;
  age_confidence: number;
  bbox: { x: number; y: number; w: number; h: number };
}

type MessageCallback = (data: WebcamPrediction) => void;

class WebcamWebSocketService {
  private socket: WebSocket | null = null;
  private onMessageCallback: MessageCallback | null = null;
  private isConnecting = false;

  connect(onMessage: MessageCallback): void {
    if (this.socket?.readyState === WebSocket.OPEN) return;
    if (this.isConnecting) return;

    this.isConnecting = true;
    this.onMessageCallback = onMessage;
    this.socket = new WebSocket(`${WS_URL}/ws/predict/`);

    this.socket.onopen = () => {
      this.isConnecting = false;
    };

    this.socket.onmessage = (event) => {
      try {
        const data: WebcamPrediction = JSON.parse(event.data);
        this.onMessageCallback?.(data);
      } catch (e) {
        console.error('[WS] Erreur parsing message:', e);
      }
    };

    this.socket.onerror = () => { this.isConnecting = false; };
    this.socket.onclose = () => { this.isConnecting = false; };
  }

  sendFrame(base64Frame: string, model: 'cnn' | 'mobilenet' = 'cnn'): void {
    if (this.socket?.readyState !== WebSocket.OPEN) return;
    this.socket.send(JSON.stringify({ type: 'frame', data: base64Frame, model }));
  }

  disconnect(): void {
    this.socket?.close();
    this.socket = null;
  }

  get isConnected(): boolean {
    return this.socket?.readyState === WebSocket.OPEN;
  }
}

export const webcamWSService = new WebcamWebSocketService();