import { useNavigate } from 'react-router-dom';

const FEATURES = [
  {
    icon: '⚡',
    title: 'Cross-Attention Multimodal Transformer',
    desc: 'Fuses structured ICU vital indicators with ClinicalBERT narrative representations in a shared 128-dim space using neural cross-attention.',
  },
  {
    icon: '📊',
    title: 'FT-Transformer & Tree Stacking',
    desc: 'Combines deep learning Feature Tokenizer Transformer with calibrated XGBoost, LightGBM, and Random Forest baselines (AUROC: 0.824).',
  },
  {
    icon: '📝',
    title: 'Bio_ClinicalBERT Text Branch',
    desc: 'Encodes doctor notes and prescriptions with clinical text embeddings, zero-masking for missing notes, and token saliency attribution.',
  },
  {
    icon: '🔬',
    title: 'Dual Explainability (TreeSHAP + IG)',
    desc: 'Bedside interpretability: TreeSHAP attribution for physiological vitals and Riemann-sum Integrated Gradients for clinical text tokens.',
  },
  {
    icon: '📋',
    title: 'Structured SBAR Handover Reports',
    desc: 'Generates evidence-grounded Situation, Background, Assessment, Recommendation reports via Groq LLaMA-3.1-70B with clinical fallback.',
  },
  {
    icon: '🚨',
    title: 'Real-Time Alert Feed & Socket.IO',
    desc: 'Real-time ICU ward broadcasting with 15-minute alert fatigue deduplication, escalation timers, and one-click clinician acknowledgment.',
  },
];

const STATS = [
  { value: '40,336', label: 'ICU Patients (PhysioNet 2019)' },
  { value: '0.824', label: 'Test AUROC (Tree Baselines)' },
  { value: '0.815', label: 'Test AUROC (Cross-Attention Fusion)' },
  { value: '<25ms', label: 'Screening Inference Latency' },
];

export default function LandingPage() {
  const navigate = useNavigate();

  return (
    <div style={{ minHeight: '100vh', overflowX: 'hidden' }}>
      <div className="bg-mesh" />

      {/* Nav */}
      <nav className="landing-nav">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{
            width: 36, height: 36, background: 'var(--gradient-primary)',
            borderRadius: 8, display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 20, boxShadow: '0 4px 14px var(--primary-glow)',
          }}>🏥</div>
          <div>
            <span style={{ fontWeight: 800, fontSize: 18, background: 'var(--gradient-primary)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
              CareGuard AI
            </span>
            <span style={{ marginLeft: 8, fontSize: 10, padding: '2px 8px', borderRadius: 12, background: 'rgba(59,130,246,0.15)', color: '#60a5fa', fontWeight: 700, textTransform: 'uppercase' }}>
              Multimodal v2.0
            </span>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          <button
            className="btn btn-outline btn-sm"
            onClick={() => navigate('/dashboard')}
            style={{ borderColor: 'var(--primary)', color: 'var(--primary)', fontWeight: 600 }}
          >
            🩺 Clinician Dashboard
          </button>
          <button className="btn btn-ghost btn-sm" onClick={() => navigate('/login')}>Sign In</button>
          <button className="btn btn-primary btn-sm" onClick={() => navigate('/register')}>Get Started</button>
        </div>
      </nav>

      {/* Hero */}
      <section className="hero-section">
        <div className="hero-glow" />
        <div className="hero-badge">
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--risk-low)', display: 'inline-block' }} />
          Trained on PhysioNet 2019 · 40,336 ICU Patient Records · Patient-Level Stratified
        </div>
        <h1 className="hero-title">
          Multimodal Clinical AI<br />
          <span className="gradient-text">For Early Sepsis Detection</span>
        </h1>
        <p className="hero-subtitle">
          Continuous bedside risk monitoring combining <strong>FT-Transformer + XGBoost</strong> on structured vital indicators with <strong>Bio_ClinicalBERT</strong> on doctor notes via <strong>Cross-Attention Multimodal Transformers</strong>, TreeSHAP explainability, and Groq SBAR clinical reporting.
        </p>
        <div className="hero-actions">
          <button
            id="hero-cta-doctor"
            className="btn btn-primary btn-lg"
            onClick={() => navigate('/dashboard')}
            style={{ boxShadow: '0 8px 24px var(--primary-glow)' }}
          >
            🩺 Launch Clinician ICU Dashboard →
          </button>
          <button
            id="hero-cta-login"
            className="btn btn-ghost btn-lg"
            onClick={() => navigate('/login')}
          >
            🔐 Demo Login (Doctor / Patient)
          </button>
        </div>
      </section>

      {/* Stats bar */}
      <div style={{ padding: '0 24px 80px' }}>
        <div style={{
          maxWidth: 960, margin: '0 auto',
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-xl)',
          display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)',
          backdropFilter: 'blur(20px)',
          overflow: 'hidden',
          boxShadow: 'var(--shadow-lg)'
        }}>
          {STATS.map((s, i) => (
            <div key={i} style={{
              padding: '28px 20px', textAlign: 'center',
              borderRight: i < 3 ? '1px solid var(--border)' : 'none',
            }}>
              <div style={{ fontSize: 30, fontWeight: 900, background: 'var(--gradient-primary)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
                {s.value}
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 4, fontWeight: 500 }}>{s.label}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Features */}
      <section style={{ padding: '0 24px 100px' }}>
        <div style={{ textAlign: 'center', marginBottom: 48 }}>
          <div className="badge badge-blue" style={{ margin: '0 auto 16px' }}>System Architecture</div>
          <h2 style={{ fontSize: 36, fontWeight: 800, marginBottom: 12 }}>End-to-End Multimodal Surveillance</h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: 16, maxWidth: 650, margin: '0 auto' }}>
            From continuous vital signs and doctor notes to calibrated risk probabilities, TreeSHAP attribution, and real-time Socket.IO alerts.
          </p>
        </div>
        <div className="features-grid">
          {FEATURES.map((f, i) => (
            <div key={i} className="feature-card">
              <span className="feature-icon">{f.icon}</span>
              <div className="feature-title">{f.title}</div>
              <div className="feature-desc">{f.desc}</div>
            </div>
          ))}
        </div>
      </section>

      {/* CTA Section */}
      <section style={{ padding: '0 24px 100px' }}>
        <div style={{
          maxWidth: 760, margin: '0 auto',
          background: 'linear-gradient(135deg, rgba(59,130,246,0.12), rgba(139,92,246,0.08))',
          border: '1px solid rgba(59,130,246,0.25)',
          borderRadius: 'var(--radius-xl)',
          padding: '60px 40px',
          textAlign: 'center',
          backdropFilter: 'blur(20px)',
          boxShadow: 'var(--shadow-xl)'
        }}>
          <div style={{ fontSize: 48, marginBottom: 16 }}>🏥</div>
          <h2 style={{ fontSize: 30, fontWeight: 800, marginBottom: 12 }}>Ready for Live Clinical Simulation?</h2>
          <p style={{ color: 'var(--text-secondary)', marginBottom: 28, lineHeight: 1.7, maxWidth: 560, margin: '0 auto 28px' }}>
            Open the Clinician Dashboard to test live presets (Healthy, Borderline, Septic Shock), view TreeSHAP feature importance bars, inspect ClinicalBERT token saliency, and generate structured SBAR handover reports.
          </p>
          <div style={{ display: 'flex', gap: 14, justifyContent: 'center' }}>
            <button
              id="cta-dashboard"
              className="btn btn-primary btn-lg"
              onClick={() => navigate('/dashboard')}
              style={{ boxShadow: '0 8px 24px var(--primary-glow)' }}
            >
              Open Clinician Dashboard →
            </button>
            <button
              id="cta-login"
              className="btn btn-ghost btn-lg"
              onClick={() => navigate('/login')}
            >
              Sign In
            </button>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer style={{
        padding: '24px', textAlign: 'center',
        borderTop: '1px solid var(--border)',
        color: 'var(--text-muted)', fontSize: 12,
      }}>
        CareGuard AI · Multimodal Clinical Architecture: FT-Transformer + XGBoost + ClinicalBERT + Cross-Attention Fusion + TreeSHAP + Groq SBAR · Investigational Decision-Support Prototype
      </footer>
    </div>
  );
}
