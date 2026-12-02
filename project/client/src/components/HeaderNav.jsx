import React from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { Activity, History, Info, LogIn, LogOut, User } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export default function HeaderNav() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate('/');
  };

  const navLinkStyle = ({ isActive }) => ({
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    padding: '8px 14px',
    borderRadius: 8,
    fontSize: '0.9rem',
    fontWeight: 600,
    textDecoration: 'none',
    transition: 'all 0.15s ease',
    background: isActive ? 'rgba(59, 130, 246, 0.2)' : 'transparent',
    color: isActive ? '#60a5fa' : 'var(--text-secondary, #94a3b8)',
    border: isActive ? '1px solid rgba(59, 130, 246, 0.4)' : '1px solid transparent',
  });

  return (
    <header
      style={{
        borderBottom: '1px solid var(--border, rgba(255, 255, 255, 0.08))',
        background: 'rgba(10, 15, 30, 0.95)',
        backdropFilter: 'blur(14px)',
        position: 'sticky',
        top: 0,
        zIndex: 50,
      }}
    >
      <div
        style={{
          maxWidth: 1200,
          margin: '0 auto',
          padding: '12px 24px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 14,
        }}
      >
        {/* Brand */}
        <NavLink
          to="/"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 12,
            textDecoration: 'none',
            color: 'inherit',
          }}
        >
          <div
            style={{
              width: 36,
              height: 36,
              borderRadius: 10,
              background: 'linear-gradient(135deg, #3b82f6, #06b6d4)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 0 16px rgba(59, 130, 246, 0.35)',
            }}
          >
            <Activity size={20} color="#ffffff" />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ fontSize: '1.2rem', fontWeight: 800, letterSpacing: '-0.02em', color: '#ffffff' }}>
                CareGuard AI
              </span>
            </div>
            <div style={{ fontSize: '0.78rem', color: '#94a3b8', marginTop: 1 }}>
              Patient Risk & Condition Screening
            </div>
          </div>
        </NavLink>

        {/* Simplified Navigation — Exactly 3 Core Links */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <NavLink to="/" end style={navLinkStyle}>
            <Activity size={16} />
            Risk Assessment
          </NavLink>

          <NavLink to="/history" style={navLinkStyle}>
            <History size={16} />
            Assessment History
          </NavLink>

          <NavLink to="/about" style={navLinkStyle}>
            <Info size={16} />
            About
          </NavLink>

          {/* User Authentication Status */}
          {user ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginLeft: 8 }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '6px 12px',
                  borderRadius: 8,
                  background: 'rgba(255, 255, 255, 0.05)',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  fontSize: '0.82rem',
                  color: '#e2e8f0',
                }}
              >
                <User size={14} color="#60a5fa" />
                <span>{user.name || 'User'}</span>
              </div>
              <button
                onClick={handleLogout}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '6px 12px',
                  borderRadius: 8,
                  background: 'rgba(239, 68, 68, 0.12)',
                  border: '1px solid rgba(239, 68, 68, 0.3)',
                  color: '#f87171',
                  fontSize: '0.82rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                }}
              >
                <LogOut size={14} />
                Sign Out
              </button>
            </div>
          ) : (
            <NavLink
              to="/login"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '7px 14px',
                borderRadius: 8,
                background: 'linear-gradient(135deg, #3b82f6, #2563eb)',
                color: '#ffffff',
                fontSize: '0.85rem',
                fontWeight: 600,
                textDecoration: 'none',
                boxShadow: '0 2px 8px rgba(37, 99, 235, 0.3)',
                marginLeft: 8,
              }}
            >
              <LogIn size={15} />
              Sign In
            </NavLink>
          )}
        </nav>
      </div>
    </header>
  );
}
