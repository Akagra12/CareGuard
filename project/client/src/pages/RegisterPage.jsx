import { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';

const ROLES = [
  { value: 'patient', label: '👤 Patient', desc: 'Upload reports & get AI consultation' },
  { value: 'clinician', label: '🩺 Clinician', desc: 'Monitor patients & review alerts' },
];

export default function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({ name: '', email: '', password: '', role: 'patient', age: '', gender: 'male' });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (form.password.length < 8) { setError('Password must be at least 8 characters.'); return; }
    setLoading(true);
    setError('');
    try {
      const user = await register(form);
      if (user.role === 'patient') navigate('/portal/chat');
      else navigate('/dashboard');
    } catch (err) {
      setError(err.response?.data?.message || 'Registration failed. Try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="bg-mesh" />

      <div className="auth-card animate-up" style={{ maxWidth: 480 }}>
        <div className="auth-header">
          <div className="auth-logo">🏥</div>
          <h1>Create Account</h1>
          <p>Join HealthGuard AI — Free forever</p>
        </div>

        {error && (
          <div style={{
            background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.3)',
            borderRadius: 'var(--radius-md)', padding: '12px 16px',
            fontSize: 13, color: 'var(--risk-critical)', marginBottom: 20,
          }}>
            ⚠️ {error}
          </div>
        )}

        {/* Role Selector */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 20 }}>
          {ROLES.map((r) => (
            <button
              key={r.value}
              type="button"
              className={`card-glass`}
              onClick={() => setForm({ ...form, role: r.value })}
              style={{
                padding: '14px 12px', cursor: 'pointer', border: '1px solid',
                borderColor: form.role === r.value ? 'var(--primary)' : 'var(--border)',
                background: form.role === r.value ? 'rgba(59,130,246,0.1)' : 'var(--bg-glass)',
                borderRadius: 'var(--radius-md)',
                textAlign: 'left', transition: 'var(--transition)',
              }}
            >
              <div style={{ fontWeight: 700, fontSize: 14 }}>{r.label}</div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 3 }}>{r.desc}</div>
            </button>
          ))}
        </div>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="input-group">
            <label className="input-label">Full Name</label>
            <input id="reg-name" className="input" type="text" placeholder="Dr. Jane Smith" value={form.name} onChange={set('name')} required />
          </div>

          <div className="input-group">
            <label className="input-label">Email Address</label>
            <input id="reg-email" className="input" type="email" placeholder="you@example.com" value={form.email} onChange={set('email')} required />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            <div className="input-group">
              <label className="input-label">Age</label>
              <input id="reg-age" className="input" type="number" placeholder="35" min="1" max="120" value={form.age} onChange={set('age')} />
            </div>
            <div className="input-group">
              <label className="input-label">Gender</label>
              <select id="reg-gender" className="input" value={form.gender} onChange={set('gender')}>
                <option value="male">Male</option>
                <option value="female">Female</option>
                <option value="other">Other</option>
              </select>
            </div>
          </div>

          <div className="input-group">
            <label className="input-label">Password</label>
            <input id="reg-password" className="input" type="password" placeholder="Min. 8 characters" value={form.password} onChange={set('password')} required minLength={8} />
          </div>

          <button id="reg-submit" type="submit" className="btn btn-primary btn-full btn-lg" disabled={loading} style={{ marginTop: 4 }}>
            {loading ? <><span className="spinner" />Creating account...</> : '🚀 Create Account'}
          </button>
        </form>

        <p style={{ textAlign: 'center', fontSize: 13, color: 'var(--text-secondary)', marginTop: 20 }}>
          Already have an account?{' '}
          <Link to="/login" style={{ color: 'var(--primary)', fontWeight: 600 }}>Sign in →</Link>
        </p>
      </div>
    </div>
  );
}
