import React, { useState, useEffect } from 'react';
import { Outlet, NavLink, useNavigate } from 'react-router-dom';
import { useAuthStore } from '../../store/authStore';
import toast from 'react-hot-toast';

const navItems = [
  { path: '/predict',   icon: '🔍', label: 'Prédiction' },
  { path: '/dashboard', icon: '📊', label: 'Dashboard' },
  { path: '/history',   icon: '🕐', label: 'Historique' },
  { path: '/profile',   icon: '👤', label: 'Profil' },
];

export default function Layout() {
  const { user, logout } = useAuthStore();
  const navigate = useNavigate();
  const [collapsed, setCollapsed] = useState(false);
  const [isMobile, setIsMobile] = useState(window.innerWidth < 768);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const handleResize = () => {
      const mobile = window.innerWidth < 768;
      setIsMobile(mobile);
      if (mobile) setCollapsed(true);
    };
    window.addEventListener('resize', handleResize);
    handleResize();
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const handleLogout = async () => {
    await logout();
    toast.success('Déconnexion réussie');
    navigate('/login');
  };

  const sidebarWidth = isMobile ? 0 : (collapsed ? 64 : 220);

  return (
    <div style={{ display: 'flex', height: '100vh', overflow: 'hidden' }}>

      {/* Overlay mobile */}
      {isMobile && mobileOpen && (
        <div
          onClick={() => setMobileOpen(false)}
          style={{
            position: 'fixed', inset: 0,
            background: 'rgba(0,0,0,0.5)',
            zIndex: 40,
          }}
        />
      )}

      {/* Sidebar */}
      <aside style={{
        width: isMobile ? 220 : (collapsed ? 64 : 220),
        background: '#0F172A',
        display: 'flex',
        flexDirection: 'column',
        transition: 'all 0.25s ease',
        flexShrink: 0,
        overflowX: 'hidden',
        // Mobile : sidebar en overlay
        ...(isMobile ? {
          position: 'fixed',
          top: 0, left: 0, bottom: 0,
          zIndex: 50,
          transform: mobileOpen ? 'translateX(0)' : 'translateX(-100%)',
        } : {}),
      }}>
        {/* Logo */}
        <div style={{
          padding: collapsed && !isMobile ? '20px 0' : '20px',
          borderBottom: '1px solid rgba(255,255,255,0.08)',
          display: 'flex', alignItems: 'center', gap: 10,
          justifyContent: collapsed && !isMobile ? 'center' : 'flex-start',
        }}>
          <div style={{
            width: 36, height: 36, borderRadius: 10, flexShrink: 0,
            background: 'linear-gradient(135deg, #1D9E75, #534AB7)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 18,
          }}>🏦</div>
          {(!collapsed || isMobile) && (
            <div>
              <div style={{ color: '#fff', fontWeight: 700, fontSize: 13 }}>AGB</div>
              <div style={{ color: '#94A3B8', fontSize: 10 }}>Banking AI</div>
            </div>
          )}
        </div>

        {/* Navigation */}
        <nav style={{ flex: 1, padding: '12px 8px' }}>
          {navItems.map((item) => (
            <NavLink
              key={item.path}
              to={item.path}
              onClick={() => isMobile && setMobileOpen(false)}
              style={({ isActive }) => ({
                display: 'flex', alignItems: 'center', gap: 12,
                padding: collapsed && !isMobile ? '10px 0' : '10px 12px',
                justifyContent: collapsed && !isMobile ? 'center' : 'flex-start',
                borderRadius: 8, marginBottom: 4,
                color: isActive ? '#1D9E75' : '#94A3B8',
                background: isActive ? 'rgba(29,158,117,0.12)' : 'transparent',
                fontSize: 14, fontWeight: isActive ? 600 : 400,
                transition: 'all 0.15s',
              })}
            >
              <span style={{ fontSize: 18, flexShrink: 0 }}>{item.icon}</span>
              {(!collapsed || isMobile) && item.label}
            </NavLink>
          ))}
        </nav>

        {/* User + actions */}
        <div style={{ padding: '12px 8px', borderTop: '1px solid rgba(255,255,255,0.08)' }}>
          {(!collapsed || isMobile) && user && (
            <div style={{
              padding: '8px 12px', marginBottom: 8,
              borderRadius: 8, background: 'rgba(255,255,255,0.05)',
            }}>
              <div style={{ color: '#E2E8F0', fontSize: 13, fontWeight: 500 }}>
                {user.first_name} {user.last_name}
              </div>
              <div style={{ color: '#64748B', fontSize: 11, marginTop: 2 }}>{user.role}</div>
            </div>
          )}
          <button
            onClick={handleLogout}
            style={{
              width: '100%', display: 'flex', alignItems: 'center',
              gap: 12, padding: collapsed && !isMobile ? '10px 0' : '10px 12px',
              justifyContent: collapsed && !isMobile ? 'center' : 'flex-start',
              borderRadius: 8, background: 'none',
              color: '#EF4444', fontSize: 14, border: 'none', cursor: 'pointer',
            }}
          >
            <span style={{ fontSize: 18 }}>🚪</span>
            {(!collapsed || isMobile) && 'Déconnexion'}
          </button>
          {!isMobile && (
            <button
              onClick={() => setCollapsed(!collapsed)}
              style={{
                width: '100%', display: 'flex', alignItems: 'center',
                gap: 12, padding: collapsed ? '10px 0' : '10px 12px',
                justifyContent: collapsed ? 'center' : 'flex-start',
                borderRadius: 8, background: 'none',
                color: '#64748B', fontSize: 13, marginTop: 4,
                border: 'none', cursor: 'pointer',
              }}
            >
              <span style={{ fontSize: 16 }}>{collapsed ? '→' : '←'}</span>
              {!collapsed && 'Réduire'}
            </button>
          )}
        </div>
      </aside>

      {/* Contenu principal */}
      <main style={{
        flex: 1, overflow: 'auto',
        background: '#F8F9FB',
        marginLeft: 0,
      }}>
        {/* Header mobile avec bouton burger */}
        {isMobile && (
          <div style={{
            display: 'flex', alignItems: 'center', gap: 12,
            padding: '12px 16px',
            background: '#0F172A',
            position: 'sticky', top: 0, zIndex: 30,
          }}>
            <button
              onClick={() => setMobileOpen(!mobileOpen)}
              style={{
                background: 'none', border: 'none',
                color: '#fff', fontSize: 22, cursor: 'pointer',
                padding: '4px 8px',
              }}
            >
              ☰
            </button>
            <div style={{
              width: 28, height: 28, borderRadius: 8,
              background: 'linear-gradient(135deg, #1D9E75, #534AB7)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: 14,
            }}>🏦</div>
            <span style={{ color: '#fff', fontWeight: 600, fontSize: 14 }}>AGB Banking AI</span>
          </div>
        )}

        <Outlet />
      </main>
    </div>
  );
}