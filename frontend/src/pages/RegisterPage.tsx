import React, { useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useAuthStore } from '../store/authStore';
import toast from 'react-hot-toast';

export default function RegisterPage() {
  const firstNameRef = useRef<HTMLInputElement>(null);
  const lastNameRef = useRef<HTMLInputElement>(null);
  const emailRef = useRef<HTMLInputElement>(null);
  const institutionRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);
  const passwordConfirmRef = useRef<HTMLInputElement>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const register = useAuthStore((s) => s.register);
  const navigate = useNavigate();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const password = passwordRef.current?.value || '';
    const password_confirm = passwordConfirmRef.current?.value || '';
    if (password !== password_confirm) {
      setError('Les mots de passe ne correspondent pas');
      return;
    }
    setLoading(true);
    setError('');
    try {
      await register({
        first_name: firstNameRef.current?.value || '',
        last_name: lastNameRef.current?.value || '',
        email: emailRef.current?.value || '',
        institution: institutionRef.current?.value || '',
        password,
        password_confirm,
      });
      toast.success('Compte créé avec succès !');
      navigate('/predict');
    } catch (err: any) {
      const errors = err.response?.data;
      const msg = Object.values(errors || {}).flat().join(' ') || 'Erreur lors de l\'inscription';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const inputStyle: React.CSSProperties = {
    width: '100%', padding: '11px 14px',
    border: '1.5px solid #E2E4E9', borderRadius: 10,
    fontSize: 14, background: '#fff', color: '#1A1A2E', outline: 'none',
  };

  const labelStyle: React.CSSProperties = {
    display: 'block', fontSize: 13, fontWeight: 500, color: '#374151', marginBottom: 5,
  };

  return (
    <div style={{
      minHeight: '100vh', display: 'flex', alignItems: 'center',
      justifyContent: 'center', background: 'linear-gradient(135deg, #0F172A 0%, #1E293B 100%)',
      padding: 20,
    }}>
      <div style={{
        width: '100%', maxWidth: 460,
        background: '#fff', borderRadius: 20,
        padding: '36px 36px', boxShadow: '0 20px 60px rgba(0,0,0,0.3)',
      }}>
        <div style={{ textAlign: 'center', marginBottom: 28 }}>
          <div style={{
            width: 50, height: 50, borderRadius: 14,
            background: 'linear-gradient(135deg, #1D9E75, #534AB7)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 24, margin: '0 auto 12px',
          }}>🏦</div>
          <h1 style={{ fontSize: 20, fontWeight: 700, color: '#0F172A' }}>Créer un compte</h1>
          <p style={{ color: '#6B7280', fontSize: 13, marginTop: 3 }}>AGB — Banking AI Platform</p>
        </div>

        {error && (
          <div style={{
            background: '#FEF2F2', border: '1px solid #FECACA',
            borderRadius: 8, padding: '10px 14px', marginBottom: 16,
            color: '#DC2626', fontSize: 13,
          }}>{error}</div>
        )}

        <form onSubmit={handleSubmit}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0 14px' }}>
            <div style={{ marginBottom: 14 }}>
              <label style={labelStyle}>Prénom</label>
              <input ref={firstNameRef} type="text" placeholder="Ryan" required defaultValue="" style={inputStyle} />
            </div>
            <div style={{ marginBottom: 14 }}>
              <label style={labelStyle}>Nom</label>
              <input ref={lastNameRef} type="text" placeholder="Ngadjui" required defaultValue="" style={inputStyle} />
            </div>
          </div>
          <div style={{ marginBottom: 14 }}>
            <label style={labelStyle}>Email</label>
            <input ref={emailRef} type="email" placeholder="vous@example.com" required defaultValue="" style={inputStyle} />
          </div>
          <div style={{ marginBottom: 14 }}>
            <label style={labelStyle}>Institution (optionnel)</label>
            <input ref={institutionRef} type="text" placeholder="Banque XYZ" defaultValue="" style={inputStyle} />
          </div>
          <div style={{ marginBottom: 14 }}>
            <label style={labelStyle}>Mot de passe</label>
            <input ref={passwordRef} type="password" placeholder="8 caractères minimum" required defaultValue="" style={inputStyle} />
          </div>
          <div style={{ marginBottom: 20 }}>
            <label style={labelStyle}>Confirmer le mot de passe</label>
            <input ref={passwordConfirmRef} type="password" placeholder="••••••••" required defaultValue="" style={inputStyle} />
          </div>

          <button
            type="submit"
            disabled={loading}
            style={{
              width: '100%', padding: '13px',
              background: loading ? '#9CA3AF' : 'linear-gradient(135deg, #1D9E75, #0F6E56)',
              color: '#fff', borderRadius: 10, fontWeight: 600,
              fontSize: 15, border: 'none', cursor: loading ? 'not-allowed' : 'pointer',
              display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
            }}
          >
            {loading ? <><span className="spinner" />Création...</> : 'Créer mon compte'}
          </button>
        </form>

        <p style={{ textAlign: 'center', marginTop: 20, fontSize: 14, color: '#6B7280' }}>
          Déjà un compte ?{' '}
          <Link to="/login" style={{ color: '#1D9E75', fontWeight: 600 }}>Se connecter</Link>
        </p>
      </div>
    </div>
  );
}