import React, { useRef, useEffect, useState, useCallback } from 'react';
import Webcam from 'react-webcam';
import { webcamWSService, FaceResult } from '../../services/websocket';

interface Props {
  onResult?: (faces: FaceResult[], processingTime: number) => void;
}

const CAPTURE_WIDTH  = 640;
const CAPTURE_HEIGHT = 480;

export default function WebcamPredict({ onResult }: Props) {
  const webcamRef   = useRef<Webcam>(null);
  const canvasRef   = useRef<HTMLCanvasElement>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const fpsTimer    = useRef<ReturnType<typeof setInterval> | null>(null);
  const fpsCounter  = useRef(0);

  const [isActive,     setIsActive]     = useState(false);
  const [isConnected,  setIsConnected]  = useState(false);
  const [faces,        setFaces]        = useState<FaceResult[]>([]);
  const [fps,          setFps]          = useState(0);
  const [processingMs, setProcessingMs] = useState(0);
  const [model,        setModel]        = useState<'cnn' | 'mobilenet'>('mobilenet');

  const drawPredictions = useCallback((predictions: FaceResult[]) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Canvas interne = résolution de capture exacte
    canvas.width  = CAPTURE_WIDTH;
    canvas.height = CAPTURE_HEIGHT;
    ctx.clearRect(0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);

    predictions.forEach((face) => {
      const { x, y, w, h } = face.bbox;
      const isMale = face.gender === 'male';
      const color  = isMale ? '#378ADD' : '#D4537E';

      // Boîte principale
      ctx.strokeStyle = color;
      ctx.lineWidth   = 2.5;
      ctx.strokeRect(x, y, w, h);

      // Coins décoratifs
      const cs = 14;
      ctx.lineWidth = 3;
      [
        [x, y + cs, x, y, x + cs, y],
        [x + w - cs, y, x + w, y, x + w, y + cs],
        [x, y + h - cs, x, y + h, x + cs, y + h],
        [x + w - cs, y + h, x + w, y + h, x + w, y + h - cs],
      ].forEach(([x1, y1, x2, y2, x3, y3]) => {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.lineTo(x3, y3);
        ctx.stroke();
      });

      // Label
      const genderLabel = isMale ? '♂ Masc.' : '♀ Fém.';
      const confLabel   = `${Math.round(face.gender_confidence * 100)}%`;
      const ageLabel    = `${face.age_group} ans`;
      const ageConf     = `${Math.round(face.age_confidence * 100)}%`;

      ctx.font = 'bold 13px sans-serif';
      const line1 = `${genderLabel} ${confLabel}`;
      const line2 = `Âge: ${ageLabel} ${ageConf}`;
      const maxW  = Math.max(ctx.measureText(line1).width, ctx.measureText(line2).width);

      const labelX = x;
      const labelY = y > 50 ? y - 46 : y + h + 4;

      // Fond
      ctx.fillStyle = 'rgba(0,0,0,0.65)';
      ctx.beginPath();
      ctx.roundRect(labelX, labelY, maxW + 16, 42, 6);
      ctx.fill();

      // Textes
      ctx.fillStyle = color;
      ctx.fillText(line1, labelX + 8, labelY + 15);
      ctx.fillStyle = '#FFFFFF';
      ctx.font = '12px sans-serif';
      ctx.fillText(line2, labelX + 8, labelY + 33);
    });
  }, []);

  const startWebcam = useCallback(() => {
    webcamWSService.connect((data) => {
      if (data.type === 'connection_established') setIsConnected(true);
      if (data.type === 'prediction' && data.faces) {
        setFaces(data.faces);
        setProcessingMs(data.processing_time_ms || 0);
        onResult?.(data.faces, data.processing_time_ms || 0);
        drawPredictions(data.faces);
        fpsCounter.current++;
      }
    });

    setIsActive(true);

    fpsTimer.current = setInterval(() => {
      setFps(fpsCounter.current);
      fpsCounter.current = 0;
    }, 1000);

    // Envoyer 2 frames/sec
    intervalRef.current = setInterval(() => {
      if (!webcamWSService.isConnected) return;
      const screenshot = webcamRef.current?.getScreenshot({
        width: CAPTURE_WIDTH, height: CAPTURE_HEIGHT,
      });
      if (screenshot) webcamWSService.sendFrame(screenshot, model);
    }, 500);
  }, [model, drawPredictions, onResult]);

  const stopWebcam = useCallback(() => {
    if (intervalRef.current) clearInterval(intervalRef.current);
    if (fpsTimer.current)    clearInterval(fpsTimer.current);
    webcamWSService.disconnect();
    setIsActive(false);
    setIsConnected(false);
    setFaces([]);
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx && canvasRef.current) {
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  }, []);

  useEffect(() => () => stopWebcam(), [stopWebcam]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>

      {/* Contrôles */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <div>
          <label style={{ fontSize: 12, color: '#6B7280', display: 'block', marginBottom: 4 }}>
            Modèle
          </label>
          <select
            value={model}
            onChange={e => setModel(e.target.value as 'cnn' | 'mobilenet')}
            disabled={isActive}
            style={{
              padding: '7px 12px', border: '1.5px solid #E2E4E9',
              borderRadius: 8, fontSize: 13, background: '#fff', cursor: 'pointer',
            }}
          >
            <option value="mobilenet">MobileNetV2</option>
            <option value="cnn">CNN Custom</option>
          </select>
        </div>

        {!isActive ? (
          <button onClick={startWebcam} className="btn-primary"
            style={{ marginTop: 16, display: 'flex', alignItems: 'center', gap: 6 }}>
            📷 Démarrer la webcam
          </button>
        ) : (
          <button onClick={stopWebcam} style={{
            marginTop: 16, padding: '10px 22px',
            background: '#EF4444', color: '#fff',
            borderRadius: 10, fontWeight: 600, fontSize: 14,
            border: 'none', cursor: 'pointer',
          }}>
            ⏹ Arrêter
          </button>
        )}

        {isActive && (
          <div style={{ display: 'flex', gap: 8, marginTop: 16, flexWrap: 'wrap' }}>
            <span style={{
              padding: '4px 10px', borderRadius: 20, fontSize: 12, fontWeight: 600,
              background: isConnected ? '#E1F5EE' : '#FEF2F2',
              color: isConnected ? '#0F6E56' : '#DC2626',
            }}>
              {isConnected ? '● WS Connecté' : '○ Connexion...'}
            </span>
            <span style={{ padding: '4px 10px', borderRadius: 20, fontSize: 12, background: '#F1F5F9', color: '#374151' }}>
              {fps} fps
            </span>
            {processingMs > 0 && (
              <span style={{ padding: '4px 10px', borderRadius: 20, fontSize: 12, background: '#F1F5F9', color: '#374151' }}>
                ⚡ {Math.round(processingMs)} ms
              </span>
            )}
            <span style={{ padding: '4px 10px', borderRadius: 20, fontSize: 12, fontWeight: 600, background: '#E1F5EE', color: '#0F6E56' }}>
              👥 {faces.length} visage{faces.length > 1 ? 's' : ''}
            </span>
          </div>
        )}
      </div>

      {/* Zone vidéo + canvas superposé */}
      {isActive && (
        <div style={{
          position: 'relative', background: '#000',
          borderRadius: 12, overflow: 'hidden',
          aspectRatio: `${CAPTURE_WIDTH}/${CAPTURE_HEIGHT}`,
        }}>
          <Webcam
            ref={webcamRef}
            screenshotFormat="image/jpeg"
            screenshotQuality={0.8}
            style={{ width: '100%', height: '100%', display: 'block', objectFit: 'cover' }}
            videoConstraints={{
              width: CAPTURE_WIDTH, height: CAPTURE_HEIGHT, facingMode: 'user',
            }}
            mirrored={false}
          />
          {/* Canvas exactement superposé, même ratio */}
          <canvas
            ref={canvasRef}
            style={{
              position: 'absolute', top: 0, left: 0,
              width: '100%', height: '100%',
              pointerEvents: 'none',
            }}
          />
        </div>
      )}

      {/* Résultats texte */}
      {isActive && faces.length > 0 && (
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          {faces.map((face, idx) => {
            const isMale = face.gender === 'male';
            return (
              <div key={idx} style={{
                padding: '8px 14px', borderRadius: 10, fontSize: 13,
                background: isMale ? '#E6F1FB' : '#FBEAF0',
                border: `1.5px solid ${isMale ? '#378ADD' : '#D4537E'}40`,
              }}>
                <span style={{ fontWeight: 700, color: isMale ? '#185FA5' : '#993556' }}>
                  {isMale ? '♂ Masculin' : '♀ Féminin'}
                </span>
                <span style={{ color: '#6B7280', marginLeft: 6 }}>
                  {Math.round(face.gender_confidence * 100)}%
                </span>
                <span style={{ color: '#1D9E75', fontWeight: 600, marginLeft: 10 }}>
                  {face.age_group} ans
                </span>
                <span style={{ color: '#6B7280', marginLeft: 4 }}>
                  {Math.round(face.age_confidence * 100)}%
                </span>
              </div>
            );
          })}
        </div>
      )}

      {!isActive && (
        <div style={{
          padding: '40px 20px', textAlign: 'center',
          background: '#F8FAFC', borderRadius: 12, color: '#9CA3AF',
        }}>
          <div style={{ fontSize: 40, marginBottom: 10 }}>📷</div>
          <p style={{ fontWeight: 600, color: '#6B7280' }}>Webcam désactivée</p>
          <p style={{ fontSize: 13, marginTop: 4 }}>
            Cliquez sur "Démarrer" pour analyser en temps réel.
          </p>
        </div>
      )}
    </div>
  );
}