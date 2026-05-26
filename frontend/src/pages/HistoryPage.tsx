import React, { useEffect, useState } from 'react';
import { usePredictionStore, HistoryItem } from '../store/predictionStore';
import { predictionAPI } from '../services/api';
import { format } from 'date-fns';
import { fr } from 'date-fns/locale';
import toast from 'react-hot-toast';

interface DetailModal {
  item: HistoryItem;
  detail: any;
}

export default function HistoryPage() {
  const { history, loadHistory } = usePredictionStore();
  const [loading,  setLoading]  = useState(true);
  const [modal,    setModal]    = useState<DetailModal | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [filter,   setFilter]   = useState<'all' | 'upload' | 'webcam'>('all');
  const [search,   setSearch]   = useState('');

  useEffect(() => {
    loadHistory().finally(() => setLoading(false));
  }, [loadHistory]);

  const openDetail = async (item: HistoryItem) => {
    setLoadingDetail(true);
    try {
      const res = await predictionAPI.detail(item.upload_id);
      setModal({ item, detail: res.data });
    } catch {
      toast.error('Impossible de charger le détail');
    } finally {
      setLoadingDetail(false);
    }
  };

  const filtered = history.filter(item => {
    if (filter !== 'all' && item.source !== filter) return false;
    return true;
  });

  const sourceLabel: Record<string, { icon: string; label: string; color: string }> = {
    upload: { icon: '📁', label: 'Upload',  color: '#534AB7' },
    webcam: { icon: '📷', label: 'Webcam',  color: '#1D9E75' },
    api:    { icon: '🔗', label: 'API',     color: '#BA7517' },
  };

  if (loading) return (
    <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '60vh' }}>
      <div style={{ textAlign: 'center' }}>
        <div className="spinner" style={{ width: 32, height: 32, borderTopColor: '#1D9E75', borderColor: '#E1F5EE', margin: '0 auto 12px' }} />
        <p style={{ color: '#6B7280', fontSize: 14 }}>Chargement de l'historique…</p>
      </div>
    </div>
  );

  return (
    <div style={{ padding: '20px 16px', maxWidth: 1000, margin: '0 auto' }}>

      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 20, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h1 style={{ fontSize: 22, fontWeight: 700, color: '#0F172A' }}>Historique</h1>
          <p style={{ color: '#6B7280', marginTop: 4, fontSize: 14 }}>
            {filtered.length} analyse{filtered.length > 1 ? 's' : ''} effectuée{filtered.length > 1 ? 's' : ''}
          </p>
        </div>
        <button
          onClick={() => { setLoading(true); loadHistory().finally(() => setLoading(false)); }}
          style={{
            padding: '8px 16px', border: '1.5px solid #E2E4E9',
            borderRadius: 8, fontSize: 13, color: '#374151',
            background: '#fff', cursor: 'pointer',
            display: 'flex', alignItems: 'center', gap: 6,
          }}
        >
          🔄 Actualiser
        </button>
      </div>

      {/* Filtres */}
      <div style={{ display: 'flex', gap: 8, marginBottom: 16, flexWrap: 'wrap' }}>
        {(['all', 'upload', 'webcam'] as const).map(f => (
          <button
            key={f}
            onClick={() => setFilter(f)}
            style={{
              padding: '6px 14px', borderRadius: 20, fontSize: 12, fontWeight: 600,
              border: '1.5px solid',
              borderColor: filter === f ? '#1D9E75' : '#E2E4E9',
              background: filter === f ? '#E1F5EE' : '#fff',
              color: filter === f ? '#0F6E56' : '#6B7280',
              cursor: 'pointer', transition: 'all 0.15s',
            }}
          >
            {f === 'all' ? '🔍 Tous' : f === 'upload' ? '📁 Upload' : '📷 Webcam'}
          </button>
        ))}
      </div>

      {filtered.length === 0 ? (
        <div className="card" style={{ padding: '60px 20px', textAlign: 'center', color: '#9CA3AF' }}>
          <div style={{ fontSize: 48, marginBottom: 12 }}>🕐</div>
          <p style={{ fontWeight: 600, fontSize: 16, color: '#6B7280' }}>Aucune analyse</p>
          <p style={{ fontSize: 13, marginTop: 4 }}>Vos prédictions apparaîtront ici.</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {filtered.map((item) => {
            const src   = sourceLabel[item.source] || { icon: '🔗', label: item.source, color: '#9CA3AF' };
            const firstPred = item.predictions[0];
            const isMale = firstPred?.gender === 'male';
            const date   = format(new Date(item.created_at), 'dd MMM yyyy · HH:mm', { locale: fr });

            return (
              <div
                key={item.upload_id}
                className="card"
                style={{ padding: '14px 18px', cursor: 'pointer', transition: 'all 0.15s' }}
                onClick={() => openDetail(item)}
                onMouseEnter={e => (e.currentTarget.style.boxShadow = '0 4px 16px rgba(0,0,0,0.1)')}
                onMouseLeave={e => (e.currentTarget.style.boxShadow = '')}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>

                  {/* Icône source */}
                  <div style={{
                    width: 42, height: 42, borderRadius: 12, flexShrink: 0,
                    background: src.color + '18',
                    display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 20,
                  }}>
                    {src.icon}
                  </div>

                  {/* Infos principales */}
                  <div style={{ flex: 1, minWidth: 120 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span style={{ fontSize: 13, fontWeight: 600, color: '#0F172A' }}>{date}</span>
                      <span style={{
                        fontSize: 11, fontWeight: 600, padding: '2px 8px', borderRadius: 20,
                        background: src.color + '18', color: src.color,
                      }}>{src.label}</span>
                      {item.face_count > 0 && (
                        <span style={{
                          fontSize: 11, fontWeight: 600, padding: '2px 8px', borderRadius: 20,
                          background: '#E1F5EE', color: '#0F6E56',
                        }}>
                          👥 {item.face_count} visage{item.face_count > 1 ? 's' : ''}
                        </span>
                      )}
                      <span style={{
                        fontSize: 11, fontWeight: 600, padding: '2px 8px', borderRadius: 20,
                        background: item.status === 'completed' ? '#E1F5EE' : '#FEF2F2',
                        color: item.status === 'completed' ? '#0F6E56' : '#DC2626',
                      }}>
                        {item.status === 'completed' ? '✓ Terminé' : item.status}
                      </span>
                    </div>

                    {/* Résultat principal */}
                    {firstPred && (
                      <div style={{ display: 'flex', gap: 10, marginTop: 6, flexWrap: 'wrap' }}>
                        <span className={isMale ? 'badge-male' : 'badge-female'}>
                          {isMale ? '♂ Masculin' : '♀ Féminin'}
                        </span>
                        <span style={{ fontSize: 12, color: '#1D9E75', fontWeight: 600 }}>
                          {(firstPred as any).age_group} ans
                        </span>
                        {item.face_count > 1 && (
                          <span style={{ fontSize: 12, color: '#9CA3AF' }}>
                            +{item.face_count - 1} autre{item.face_count > 2 ? 's' : ''}
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Flèche */}
                  <span style={{ color: '#CBD5E1', fontSize: 18 }}>›</span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Modal détail */}
      {modal && (
        <div
          style={{
            position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.5)',
            zIndex: 100, display: 'flex', alignItems: 'center', justifyContent: 'center',
            padding: 16,
          }}
          onClick={() => setModal(null)}
        >
          <div
            style={{
              background: '#fff', borderRadius: 20, padding: 28,
              width: '100%', maxWidth: 560, maxHeight: '90vh', overflowY: 'auto',
              boxShadow: '0 20px 60px rgba(0,0,0,0.3)',
            }}
            onClick={e => e.stopPropagation()}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
              <h2 style={{ fontSize: 18, fontWeight: 700, color: '#0F172A' }}>Détail de l'analyse</h2>
              <button onClick={() => setModal(null)} style={{
                background: '#F1F5F9', border: 'none', borderRadius: 8,
                width: 32, height: 32, cursor: 'pointer', fontSize: 16, color: '#6B7280',
              }}>✕</button>
            </div>

            {/* Image */}
            {modal.detail.image_url && (
              <div style={{ marginBottom: 16 }}>
                <img
                  src={modal.detail.image_url}
                  alt="Analysée"
                  style={{ width: '100%', borderRadius: 12, maxHeight: 200, objectFit: 'cover' }}
                />
                {modal.detail.anonymized_url && (
                  <a
                    href={modal.detail.anonymized_url}
                    target="_blank" rel="noreferrer"
                    style={{ fontSize: 12, color: '#534AB7', fontWeight: 500, display: 'inline-block', marginTop: 6 }}
                  >
                    🔒 Voir image anonymisée
                  </a>
                )}
              </div>
            )}

            {/* Infos */}
            <div style={{
              display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 16,
            }}>
              {[
                { label: 'Source',    value: modal.detail.source },
                { label: 'Statut',    value: modal.detail.status },
                { label: 'Visages',   value: modal.detail.predictions?.length || 0 },
                { label: 'Date',      value: format(new Date(modal.detail.created_at), 'dd/MM/yyyy HH:mm', { locale: fr }) },
              ].map(f => (
                <div key={f.label} style={{ background: '#F8FAFC', borderRadius: 8, padding: '10px 12px' }}>
                  <div style={{ fontSize: 11, color: '#9CA3AF', marginBottom: 2 }}>{f.label}</div>
                  <div style={{ fontSize: 13, fontWeight: 600, color: '#374151' }}>{String(f.value)}</div>
                </div>
              ))}
            </div>

            {/* Prédictions */}
            {modal.detail.predictions?.map((pred: any, idx: number) => {
              const isMale = pred.predicted_gender === 'male';
              const color  = isMale ? '#378ADD' : '#D4537E';
              return (
                <div key={pred.id} style={{
                  border: `1.5px solid ${color}30`, borderRadius: 12,
                  padding: 14, marginBottom: 10,
                  background: isMale ? '#E6F1FB20' : '#FBEAF020',
                }}>
                  <div style={{ fontWeight: 600, fontSize: 14, color: '#0F172A', marginBottom: 8 }}>
                    Visage #{idx + 1}
                  </div>
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                    <span className={isMale ? 'badge-male' : 'badge-female'}>
                      {isMale ? '♂ Masculin' : '♀ Féminin'} — {Math.round(pred.gender_confidence * 100)}%
                    </span>
                    <span style={{
                      padding: '3px 10px', borderRadius: 20, fontSize: 12, fontWeight: 600,
                      background: '#E1F5EE', color: '#0F6E56',
                    }}>
                      {pred.predicted_age_group} ans — {Math.round(pred.age_confidence * 100)}%
                    </span>
                    <span style={{ fontSize: 11, color: '#9CA3AF', padding: '3px 0' }}>
                      Modèle : {pred.model_used} · {Math.round(pred.processing_time_ms)} ms
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}