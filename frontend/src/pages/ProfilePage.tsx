import React, { useState } from 'react';
import { useAuthStore } from '../store/authStore';
import { authAPI } from '../services/api';
import toast from 'react-hot-toast';

export default function ProfilePage() {
  const { user, loadProfile } = useAuthStore();
  const [editing, setEditing] = useState(false);
  const [form, setForm] = useState({
    first_name: user?.first_name || '',
    last_name: user?.last_name || '',
    institution: user?.institution || '',
  });
  const [saving, setSaving] = useState(false);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await authAPI.updateProfile(form);
      await loadProfile();
      toast.success('Profil mis à jour !');
      setEditing(false);
    } catch {
      toast.error('Erreur lors de la mise à jour');
    } finally {
      setSaving(false);
    }
  };

  const roleLabels: Record<string, string> = {
    admin: '🔐 Administrateur',
    analyst: '📊 Analyste',
    agent: '💼 Agent bancaire',
    viewer: '👁️ Lecteur',
  };

  const inputStyle: React.CSSProperties = {
    width: '100%', padding: '10px 14px',
    border: '1.5px solid #E2E4E9', borderRadius: 8,
    fontSize: 14, background: '#fff',
  };

  return (
    <div style={{ padding: '28px 32px', maxWidth: 640, margin: '0 auto' }}>
      <h1 style={{ fontSize: 24, fontWeight: 700, color: '#0F172A', marginBottom: 24 }}>Mon profil</h1>

      <div className="card" style={{ padding: 28 }}>
        {/* Avatar */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 20, marginBottom: 28 }}>
          <div style={{
            width: 70, height: 70, borderRadius: 20,
            background: 'linear-gradient(135deg, #1D9E75, #534AB7)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 28, color: '#fff', fontWeight: 700, flexShrink: 0,
          }}>
            {user?.first_name?.[0]}{user?.last_name?.[0]}
          </div>
          <div>
            <div style={{ fontSize: 20, fontWeight: 700, color: '#0F172A' }}>
              {user?.full_name}
            </div>
            <div style={{ fontSize: 13, color: '#6B7280', marginTop: 2 }}>{user?.email}</div>
            <span style={{
              fontSize: 12, fontWeight: 600, color: '#534AB7',
              background: '#EEEDFE', padding: '2px 10px', borderRadius: 20, marginTop: 6, display: 'inline-block',
            }}>
              {roleLabels[user?.role || ''] || user?.role}
            </span>
          </div>
        </div>

        {!editing ? (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginBottom: 20 }}>
              {[
                { label: 'Prénom', value: user?.first_name },
                { label: 'Nom', value: user?.last_name },
                { label: 'Institution', value: user?.institution || '—' },
                { label: 'Email', value: user?.email },
              ].map(f => (
                <div key={f.label} style={{ background: '#F8FAFC', borderRadius: 8, padding: '12px 14px' }}>
                  <div style={{ fontSize: 11, color: '#9CA3AF', marginBottom: 3 }}>{f.label}</div>
                  <div style={{ fontSize: 14, fontWeight: 500, color: '#374151' }}>{f.value}</div>
                </div>
              ))}
            </div>
            <button
              onClick={() => { setEditing(true); setForm({ first_name: user?.first_name || '', last_name: user?.last_name || '', institution: user?.institution || '' }); }}
              className="btn-secondary"
            >
              ✏️ Modifier le profil
            </button>
          </>
        ) : (
          <form onSubmit={handleSave}>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, marginBottom: 14 }}>
              <div>
                <label style={{ display: 'block', fontSize: 13, fontWeight: 500, marginBottom: 5 }}>Prénom</label>
                <input value={form.first_name} onChange={e => setForm(f => ({ ...f, first_name: e.target.value }))} style={inputStyle} required />
              </div>
              <div>
                <label style={{ display: 'block', fontSize: 13, fontWeight: 500, marginBottom: 5 }}>Nom</label>
                <input value={form.last_name} onChange={e => setForm(f => ({ ...f, last_name: e.target.value }))} style={inputStyle} required />
              </div>
            </div>
            <div style={{ marginBottom: 20 }}>
              <label style={{ display: 'block', fontSize: 13, fontWeight: 500, marginBottom: 5 }}>Institution</label>
              <input value={form.institution} onChange={e => setForm(f => ({ ...f, institution: e.target.value }))} style={inputStyle} placeholder="Optionnel" />
            </div>
            <div style={{ display: 'flex', gap: 10 }}>
              <button type="submit" disabled={saving} className="btn-primary">
                {saving ? <><span className="spinner" /> Sauvegarde...</> : '💾 Sauvegarder'}
              </button>
              <button type="button" onClick={() => setEditing(false)} className="btn-secondary">
                Annuler
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
