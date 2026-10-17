import React from 'react';
import { NavLink } from 'react-router-dom';
import { Activity, BookOpen, Cpu, ShieldCheck } from 'lucide-react';

export default function HeaderNav() {
  return (
    <header
      style={{
        borderBottom: '1px solid var(--border)',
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
          padding: '14px 24px',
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
              width: 38,
              height: 38,
              borderRadius: 10,
              background: 'linear-gradient(135deg, #3b82f6, #06b6d4)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 0 16px rgba(59, 130, 246, 0.35)',
            }}
          >
            <Activity size={22} color="#ffffff" />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ fontSize: '1.25rem', fontWeight: 800, letterSpacing: '-0.02em', color: '#ffffff' }}>
                CareGuard AI
              </span>
              <span
                style={{
                  fontSize: '0.72rem',
                  padding: '2px 8px',
                  borderRadius: 9999,
                  background: 'rgba(59, 130, 246, 0.15)',
                  color: '#60a5fa',
                  border: '1px solid rgba(59, 130, 246, 0.3)',
                  fontWeight: 600,
                }}
              >
                Multimodal v2.0
              </span>
            </div>
            <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: 1 }}>
              Multimodal Patient Risk Assessment
            </div>
          </div>
        </NavLink>

        {/* Minimal Navigation */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <NavLink
            to="/"
            end
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              padding: '8px 14px',
              borderRadius: 8,
              fontSize: '0.88rem',
              fontWeight: 600,
              textDecoration: 'none',
              transition: 'var(--transition)',
              background: isActive ? 'rgba(59, 130, 246, 0.2)' : 'transparent',
              color: isActive ? '#60a5fa' : 'var(--text-secondary)',
              border: isActive ? '1px solid rgba(59, 130, 246, 0.4)' : '1px solid transparent',
            })}
          >
            <Activity size={16} />
            Risk Assessment
          </NavLink>

          <NavLink
            to="/how-it-works"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              padding: '8px 14px',
              borderRadius: 8,
              fontSize: '0.88rem',
              fontWeight: 600,
              textDecoration: 'none',
              transition: 'var(--transition)',
              background: isActive ? 'rgba(59, 130, 246, 0.2)' : 'transparent',
              color: isActive ? '#60a5fa' : 'var(--text-secondary)',
              border: isActive ? '1px solid rgba(59, 130, 246, 0.4)' : '1px solid transparent',
            })}
          >
            <BookOpen size={16} />
            How It Works
          </NavLink>

          <NavLink
            to="/about-model"
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              padding: '8px 14px',
              borderRadius: 8,
              fontSize: '0.88rem',
              fontWeight: 600,
              textDecoration: 'none',
              transition: 'var(--transition)',
              background: isActive ? 'rgba(59, 130, 246, 0.2)' : 'transparent',
              color: isActive ? '#60a5fa' : 'var(--text-secondary)',
              border: isActive ? '1px solid rgba(59, 130, 246, 0.4)' : '1px solid transparent',
            })}
          >
            <Cpu size={16} />
            About Model
          </NavLink>
        </nav>
      </div>
    </header>
  );
}
