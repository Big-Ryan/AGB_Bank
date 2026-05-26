import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { usePredictionStore } from '../store/predictionStore';
import PredictionResults from '../components/results/PredictionResults';
import WebcamPredict from '../components/webcam/WebcamPredict';
import { FaceResult } from '../services/websocket';
import toast from 'react-hot-toast';

type Mode = 'upload' | 'webcam';

export default function PredictPage() {
  const [mode, setMode] = useState<Mode>('upload');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [webcamFaces, setWebcamFaces] = useState<FaceResult[]>([]);

  const {
    predict, isLoading, currentResult,
    selectedModel, anonymize, setModel, setAnonymize, clearResult,
  } = usePredictionStore();

  const onDrop = useCallback(async (files: File[]) => {
    const file = files[0];
    if (!file) return;
    setPreviewUrl(URL.createObjectURL(file));
    clearResult();
    try {
      await predict(file);
      toast.success('Analyse terminée !');
    } catch {
      toast.error('Erreur lors de l\'analyse');
    }
  }, [predict, clearResult]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.jpg', '.jpeg', '.png', '.webp'] },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024,
  });

  const tabStyle = (active: boolean): React.CSSProperties => ({
    flex: 1, padding: '10px 0', borderRadius: 8, fontWeight: 600,
    fontSize: 14, border: 'none', cursor: 'pointer', transition: 'all 0.2s',
    background: active ? '#1D9E75' : 'transparent',
    color: active ? '#fff' : '#6B7280',
  });

  return (
    <div style={{ padding: '20px 16px', maxWidth: 1100, margin: '0 auto' }}>
      {/* Header */}
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, color: '#0F172A' }}>
          Détection d'âge et de genre
        </h1>
        <p style={{ color: '#6B7280', marginTop: 4, fontSize: 14 }}>
          Upload une image ou utilisez votre webcam.
        </p>
      </div>

      <div style={{
        display: 'grid',
        gridTemplateColumns: mode === 'webcam' ? '1fr' : 'minmax(0,1fr) minmax(0,1fr)',
        gap: 20,
        alignItems: 'start',
      }}>
        {/* Panneau gauche */}
        <div>
          {/* Options */}
          <div className="card" style={{ padding: 16, marginBottom: 16 }}>
            <h3 style={{ fontSize: 13, fontWeight: 600, color: '#374151', marginBottom: 12 }}>
              ⚙️ Options
            </h3>
            <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
              {mode === 'upload' && (
                <div>
                  <label style={{ fontSize: 12, color: '#6B7280', display: 'block', marginBottom: 4 }}>
                    Modèle IA
                  </label>
                  <select
                    value={selectedModel}
                    onChange={e => setModel(e.target.value as 'cnn' | 'mobilenet')}
                    style={{
                      padding: '7px 12px', border: '1.5px solid #E2E4E9',
                      borderRadius: 8, fontSize: 13, background: '#fff', cursor: 'pointer',
                    }}
                  >
                    <option value="mobilenet">MobileNetV2</option>
                    <option value="cnn">CNN Custom</option>
                  </select>
                </div>
              )}
              {mode === 'upload' && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 16 }}>
                  <input
                    type="checkbox" id="anonymize"
                    checked={anonymize}
                    onChange={e => setAnonymize(e.target.checked)}
                    style={{ width: 16, height: 16, cursor: 'pointer', accentColor: '#1D9E75' }}
                  />
                  <label htmlFor="anonymize" style={{ fontSize: 13, cursor: 'pointer' }}>
                    Anonymiser les visages
                  </label>
                </div>
              )}
            </div>
          </div>

          {/* Tabs */}
          <div className="card" style={{ padding: 16 }}>
            <div style={{
              display: 'flex', background: '#F1F5F9',
              borderRadius: 10, padding: 4, marginBottom: 16,
            }}>
              <button style={tabStyle(mode === 'upload')}
                onClick={() => { setMode('upload'); clearResult(); }}>
                📁 Upload
              </button>
              <button style={tabStyle(mode === 'webcam')}
                onClick={() => { setMode('webcam'); clearResult(); }}>
                📷 Webcam
              </button>
            </div>

            {mode === 'upload' && (
              <>
                <div
                  {...getRootProps()}
                  style={{
                    border: `2px dashed ${isDragActive ? '#1D9E75' : '#CBD5E1'}`,
                    borderRadius: 14, padding: '32px 20px',
                    textAlign: 'center', cursor: 'pointer',
                    background: isDragActive ? '#E1F5EE' : '#F8FAFC',
                    transition: 'all 0.2s',
                  }}
                >
                  <input {...getInputProps()} />
                  <div style={{ fontSize: 36, marginBottom: 10 }}>🖼️</div>
                  {isDragActive ? (
                    <p style={{ color: '#1D9E75', fontWeight: 600 }}>Déposer ici…</p>
                  ) : (
                    <>
                      <p style={{ fontWeight: 600, color: '#374151', marginBottom: 4, fontSize: 14 }}>
                        Glisser-déposer une image
                      </p>
                      <p style={{ fontSize: 12, color: '#9CA3AF' }}>
                        JPG, PNG, WEBP — max 10 Mo — plusieurs visages supportés
                      </p>
                    </>
                  )}
                </div>

                {previewUrl && (
                  <div style={{ marginTop: 14 }}>
                    <img
                      src={previewUrl} alt="Aperçu"
                      style={{ width: '100%', borderRadius: 10, maxHeight: 250, objectFit: 'cover' }}
                    />
                    {isLoading && (
                      <div style={{
                        marginTop: 10, display: 'flex', alignItems: 'center',
                        gap: 8, color: '#1D9E75', fontWeight: 500, fontSize: 14,
                      }}>
                        <div className="spinner" style={{ borderTopColor: '#1D9E75', borderColor: '#C7F4E4' }} />
                        Analyse en cours…
                      </div>
                    )}
                  </div>
                )}
              </>
            )}

            {mode === 'webcam' && (
              <WebcamPredict
                onResult={(faces, ms) => setWebcamFaces(faces)}
              />
            )}
          </div>
        </div>

        {/* Panneau droit — résultats upload seulement */}
        {mode === 'upload' && (
          <div>
            {currentResult ? (
              <PredictionResults result={currentResult} onReset={() => { clearResult(); setPreviewUrl(null); }} />
            ) : (
              <div className="card" style={{
                padding: '50px 20px', textAlign: 'center', color: '#9CA3AF',
              }}>
                <div style={{ fontSize: 48, marginBottom: 14 }}>🤖</div>
                <p style={{ fontWeight: 600, fontSize: 15, color: '#6B7280' }}>
                  Aucune analyse pour l'instant
                </p>
                <p style={{ fontSize: 13, marginTop: 6 }}>
                  Uploadez une image pour commencer.
                </p>
                <p style={{ fontSize: 12, marginTop: 8, color: '#9CA3AF' }}>
                  ✅ Supporte plusieurs visages sur une même photo
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}