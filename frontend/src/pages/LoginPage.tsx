import React, { useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useAuthStore } from '../store/authStore';
import toast from 'react-hot-toast';

export default function LoginPage() {
  const emailRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const login = useAuthStore((s) => s.login);
  const navigate = useNavigate();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const email = emailRef.current?.value || '';
    const password = passwordRef.current?.value || '';
    if (!email || !password) return;
    setLoading(true);
    setError('');
    try {
      await login(email, password);
      toast.success('Connexion réussie !');
      navigate('/predict');
    } catch (err: any) {
      setError(err.response?.data?.non_field_errors?.[0] || 'Email ou mot de passe incorrect');
    } finally {
      setLoading(false);
    }
  };

  const inputStyle: React.CSSProperties = {
    width: '100%', padding: '12px 14px',
    border: '1.5px solid #E2E4E9', borderRadius: 10,
    fontSize: 14, background: '#fff', color: '#1A1A2E',
    outline: 'none',
  };

  return (
    <div style={{
      minHeight: '100vh', display: 'flex', alignItems: 'center',
      justifyContent: 'center', background: 'linear-gradient(135deg, #0F172A 0%, #1E293B 100%)',
      padding: 20,
    }}>
      <div style={{
        width: '100%', maxWidth: 420,
        background: '#fff', borderRadius: 20,
        padding: '40px 36px', boxShadow: '0 20px 60px rgba(0,0,0,0.3)',
      }}>
        <div style={{ textAlign: 'center', marginBottom: 32 }}>
          <div style={{
            width: 56, height: 56, borderRadius: 16,
            background: 'linear-gradient(135deg, #1D9E75, #534AB7)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 26, margin: '0 auto 14px',
          }}>🏦</div>
          <h1 style={{ fontSize: 22, fontWeight: 700, color: '#0F172A' }}>AGB — Banking AI</h1>
          <p style={{ color: '#6B7280', fontSize: 14, marginTop: 4 }}>Détection d'âge et de genre par IA</p>
        </div>

        {error && (
          <div style={{
            background: '#FEF2F2', border: '1px solid #FECACA',
            borderRadius: 8, padding: '10px 14px', marginBottom: 20,
            color: '#DC2626', fontSize: 13,
          }}>{error}</div>
        )}

        <form onSubmit={handleSubmit}>
          <div style={{ marginBottom: 16 }}>
            <label style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#374151', marginBottom: 6 }}>
              Adresse email
            </label>
            <input
              ref={emailRef}
              type="email"
              placeholder="votre@email.com"
              required
              defaultValue=""
              style={inputStyle}
            />
          </div>
          <div style={{ marginBottom: 24 }}>
            <label style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#374151', marginBottom: 6 }}>
              Mot de passe
            </label>
            <input
              ref={passwordRef}
              type="password"
              placeholder="••••••••"
              required
              defaultValue=""
              style={inputStyle}
            />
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
            {loading ? <><span className="spinner" />Connexion...</> : 'Se connecter'}
          </button>
        </form>

        <p style={{ textAlign: 'center', marginTop: 24, fontSize: 14, color: '#6B7280' }}>
          Pas encore de compte ?{' '}
          <Link to="/register" style={{ color: '#1D9E75', fontWeight: 600 }}>Créer un compte</Link>
        </p>
      </div>
    </div>
  );
}