import { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';

export default function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({ email: '', password: '' });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const user = await login(form.email, form.password);
      if (user.role === 'patient') navigate('/portal/chat');
      else navigate('/dashboard');
    } catch (err) {
      setError(err.response?.data?.message || 'Login failed. Check your credentials.');
    } finally {
      setLoading(false);
    }
  };

  const demoLogin = async (role) => {
    const demos = {
      patient: { email: 'demo.patient@healthguard.ai', password: 'Demo@1234' },
      clinician: { email: 'demo.doctor@healthguard.ai', password: 'Demo@1234' },
    };
    setForm(demos[role]);
    setLoading(true);
    setError('');
    try {
      const user = await login(demos[role].email, demos[role].password);
      if (user.role === 'patient') navigate('/portal/chat');
      else navigate('/dashboard');
    } catch {
      setError('Demo account unavailable. Please register a new account.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="bg-mesh" />

      {/* Glow effects */}
      <div style={{
        position: 'absolute', top: '20%', left: '30%',
        width: 500, height: 500,
        background: 'radial-gradient(circle, rgba(59,130,246,0.08) 0%, transparent 70%)',
        pointerEvents: 'none',
      }} />

      <div className="auth-card animate-up">
        <div className="auth-header">
          <div className="auth-logo">🏥</div>
          <h1>Welcome Back</h1>
          <p>Sign in to HealthGuard AI</p>
        </div>

        {error && (
          <div style={{
            background: 'rgba(239,68,68,0.1)',
            border: '1px solid rgba(239,68,68,0.3)',
            borderRadius: 'var(--radius-md)',
            padding: '12px 16px',
            fontSize: 13,
            color: 'var(--risk-critical)',
            marginBottom: 20,
          }}>
            ⚠️ {error}
          </div>
        )}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="input-group">
            <label className="input-label">Email Address</label>
            <input
              id="login-email"
              className="input"
              type="email"
              placeholder="you@example.com"
              value={form.email}
              onChange={(e) => setForm({ ...form, email: e.target.value })}
              required
            />
          </div>

          <div className="input-group">
            <label className="input-label">Password</label>
            <input
              id="login-password"
              className="input"
              type="password"
              placeholder="••••••••"
              value={form.password}
              onChange={(e) => setForm({ ...form, password: e.target.value })}
              required
            />
          </div>

          <button
            id="login-submit"
            type="submit"
            className="btn btn-primary btn-full btn-lg"
            disabled={loading}
            style={{ marginTop: 4 }}
          >
            {loading ? <><span className="spinner" />Signing in...</> : '🔐 Sign In'}
          </button>
        </form>

        <div className="auth-divider">or try a demo account</div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          <button
            id="demo-patient"
            className="btn btn-ghost"
            onClick={() => demoLogin('patient')}
            disabled={loading}
          >
            👤 Patient Demo
          </button>
          <button
            id="demo-clinician"
            className="btn btn-ghost"
            onClick={() => demoLogin('clinician')}
            disabled={loading}
          >
            🩺 Doctor Demo
          </button>
        </div>

        <p style={{ textAlign: 'center', fontSize: 13, color: 'var(--text-secondary)', marginTop: 24 }}>
          No account?{' '}
          <Link to="/register" style={{ color: 'var(--primary)', fontWeight: 600 }}>
            Create one free →
          </Link>
        </p>
      </div>
    </div>
  );
}
