import React, { useState } from 'react';
import { PredictionResult, FaceResult } from '../../store/predictionStore';

interface Props {
  result: PredictionResult;
  onReset: () => void;
}

function ConfidenceBar({ value, color }: { value: number; color: string }) {
  return (
    <div style={{ height: 6, background: '#F1F5F9', borderRadius: 4, overflow: 'hidden', marginTop: 4 }}>
      <div style={{
        height: '100%', borderRadius: 4,
        width: `${Math.round(value * 100)}%`,
        background: color, transition: 'width 0.8s ease',
      }} />
    </div>
  );
}

function AgeGroupBars({ probs }: { probs: number[] }) {
  const labels = ['0-10', '11-20', '21-30', '31-40', '41-50', '51-60', '61+'];
  const max = Math.max(...probs);
  return (
    <div style={{ marginTop: 10 }}>
      {labels.map((label, i) => (
        <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
          <span style={{ width: 36, fontSize: 11, color: '#6B7280', flexShrink: 0 }}>{label}</span>
          <div style={{ flex: 1, height: 7, background: '#F1F5F9', borderRadius: 4 }}>
            <div style={{
              height: '100%', borderRadius: 4,
              width: `${Math.round((probs[i] || 0) * 100)}%`,
              background: probs[i] === max ? '#1D9E75' : '#CBD5E1',
              transition: 'width 0.6s ease',
            }} />
          </div>
          <span style={{ width: 32, fontSize: 11, color: '#374151', textAlign: 'right' }}>
            {Math.round((probs[i] || 0) * 100)}%
          </span>
        </div>
      ))}
    </div>
  );
}

function FaceCard({ face, index }: { face: FaceResult; index: number }) {
  const isMale     = face.gender === 'male';
  const genderColor = isMale ? '#378ADD' : '#D4537E';
  const genderBg    = isMale ? '#E6F1FB' : '#FBEAF0';

  return (
    <div style={{
      border: `1.5px solid ${genderColor}30`, borderRadius: 14,
      padding: 16, marginBottom: 12,
      background: `linear-gradient(135deg, ${genderBg}50, #fff)`,
    }} className="fade-in">

      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
        <div style={{
          width: 40, height: 40, borderRadius: 10,
          background: genderColor, display: 'flex',
          alignItems: 'center', justifyContent: 'center',
          fontSize: 20, flexShrink: 0,
        }}>
          {isMale ? '👨' : '👩'}
        </div>
        <div>
          <div style={{ fontWeight: 700, fontSize: 14, color: '#0F172A' }}>Visage #{index + 1}</div>
          <span style={{
            fontSize: 11, fontWeight: 600, color: genderColor,
            background: genderBg, padding: '2px 8px', borderRadius: 20,
          }}>
            {isMale ? 'Masculin' : 'Féminin'}
          </span>
        </div>
      </div>

      {/* Genre */}
      <div style={{ marginBottom: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <span style={{ fontSize: 12, color: '#6B7280', fontWeight: 500 }}>Genre</span>
          <span style={{ fontSize: 12, fontWeight: 700, color: genderColor }}>
            {Math.round(face.gender_confidence * 100)}%
          </span>
        </div>
        <ConfidenceBar value={face.gender_confidence} color={genderColor} />
      </div>

      {/* Âge */}
      <div style={{ marginBottom: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <span style={{ fontSize: 12, color: '#6B7280', fontWeight: 500 }}>Tranche d'âge</span>
          <span style={{ fontSize: 14, fontWeight: 700, color: '#1D9E75' }}>{face.age_group} ans</span>
        </div>
        <ConfidenceBar value={face.age_confidence} color="#1D9E75" />
        <div style={{ fontSize: 11, color: '#9CA3AF', marginTop: 2 }}>
          Confiance : {Math.round(face.age_confidence * 100)}%
        </div>
      </div>

      {face.age_probabilities && face.age_probabilities.length > 0 && (
        <details style={{ marginTop: 6 }}>
          <summary style={{ fontSize: 12, color: '#6B7280', cursor: 'pointer', userSelect: 'none' }}>
            Distribution probabilités âge
          </summary>
          <AgeGroupBars probs={face.age_probabilities} />
        </details>
      )}

      <div style={{
        marginTop: 10, padding: '5px 8px',
        background: '#F8FAFC', borderRadius: 6,
        fontSize: 11, color: '#9CA3AF',
      }}>
        Bbox : x={face.bbox.x} y={face.bbox.y} — {face.bbox.w}×{face.bbox.h}px
      </div>
    </div>
  );
}

export default function PredictionResults({ result, onReset }: Props) {
  const [showAnon, setShowAnon] = useState(false);

  return (
    <div className="card" style={{ padding: 22 }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 18 }}>
        <div>
          <h2 style={{ fontSize: 17, fontWeight: 700, color: '#0F172A' }}>Résultats</h2>
          <div style={{ display: 'flex', gap: 10, marginTop: 6, flexWrap: 'wrap' }}>
            <span style={{ fontSize: 12, color: '#6B7280' }}>
              🤖 <strong>{result.model_used.toUpperCase()}</strong>
            </span>
            <span style={{ fontSize: 12, color: '#6B7280' }}>
              ⚡ {result.processing_time_ms} ms
            </span>
            <span style={{ fontSize: 12, color: '#1D9E75', fontWeight: 600 }}>
              👥 {result.face_count} visage{result.face_count > 1 ? 's' : ''}
            </span>
          </div>
        </div>
        <button
          onClick={onReset}
          style={{
            padding: '6px 12px', border: '1.5px solid #E2E4E9',
            borderRadius: 8, fontSize: 12, color: '#6B7280',
            background: '#fff', cursor: 'pointer',
          }}
        >✕ Effacer</button>
      </div>

      {/* Image */}
      {result.image_url && (
        <div style={{ marginBottom: 16 }}>
          <img
            src={result.image_url} alt="Analysée"
            style={{ width: '100%', borderRadius: 10, maxHeight: 200, objectFit: 'cover' }}
          />

          {/* Anonymisation */}
          {result.anonymized_image_url && (
            <div style={{ marginTop: 10 }}>
              <button
                onClick={() => setShowAnon(!showAnon)}
                style={{
                  padding: '7px 14px', border: '1.5px solid #534AB7',
                  borderRadius: 8, fontSize: 12, fontWeight: 600,
                  color: '#534AB7', background: '#EEEDFE',
                  cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6,
                }}
              >
                🔒 {showAnon ? 'Masquer' : 'Voir'} image anonymisée
              </button>

              {showAnon && (
                <div style={{ marginTop: 10, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div>
                    <p style={{ fontSize: 11, color: '#9CA3AF', marginBottom: 4 }}>Original</p>
                    <img src={result.image_url} alt="Original"
                      style={{ width: '100%', borderRadius: 8, maxHeight: 140, objectFit: 'cover' }} />
                  </div>
                  <div>
                    <p style={{ fontSize: 11, color: '#9CA3AF', marginBottom: 4 }}>🔒 Anonymisée</p>
                    <img src={result.anonymized_image_url} alt="Anonymisée"
                      style={{ width: '100%', borderRadius: 8, maxHeight: 140, objectFit: 'cover' }} />
                  </div>
                  <a
                    href={result.anonymized_image_url} download
                    style={{ fontSize: 12, color: '#1D9E75', fontWeight: 500, gridColumn: '1/-1' }}
                  >
                    ⬇️ Télécharger l'image anonymisée
                  </a>
                </div>
              )}
            </div>
          )}

          {!result.anonymized_image_url && (
            <p style={{ fontSize: 11, color: '#9CA3AF', marginTop: 6 }}>
              💡 Cochez "Anonymiser" avant l'upload pour flouter les visages.
            </p>
          )}
        </div>
      )}

      {/* Aucun visage */}
      {result.face_count === 0 ? (
        <div style={{
          textAlign: 'center', padding: '24px 20px',
          background: '#FEF2F2', borderRadius: 10, color: '#DC2626',
        }}>
          <div style={{ fontSize: 28, marginBottom: 6 }}>😕</div>
          <p style={{ fontWeight: 600 }}>Aucun visage détecté</p>
          <p style={{ fontSize: 12, marginTop: 4, color: '#9B1C1C' }}>
            Assurez-vous que l'image contient un visage clair et bien éclairé.
          </p>
        </div>
      ) : (
        result.predictions.map((face, idx) => (
          <FaceCard key={face.face_index} face={face} index={idx} />
        ))
      )}
    </div>
  );
}