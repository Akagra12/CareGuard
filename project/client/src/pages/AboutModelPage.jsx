import React from 'react';
import { Link } from 'react-router-dom';
import HeaderNav from '../components/HeaderNav';
import {
  Activity,
  ArrowRight,
  BarChart2,
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  FileCheck,
  Layers,
  Lock,
  Scale,
  ShieldAlert,
  Sliders,
  TrendingUp
} from 'lucide-react';

export default function AboutModelPage() {
  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg-base)', color: 'var(--text-primary)', paddingBottom: 80 }}>
      <HeaderNav />

      <main style={{ maxWidth: 1100, margin: '32px auto', padding: '0 24px' }}>
        {/* Page Hero */}
        <div style={{ textAlign: 'center', marginBottom: 40 }}>
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              padding: '6px 14px',
              borderRadius: 9999,
              background: 'rgba(59, 130, 246, 0.12)',
              border: '1px solid rgba(59, 130, 246, 0.3)',
              color: '#60a5fa',
              fontSize: '0.85rem',
              fontWeight: 600,
              marginBottom: 16,
            }}
          >
            <Cpu size={16} />
            Technical Documentation & Empirical Metrics
          </div>
          <h1 style={{ fontSize: '2.4rem', fontWeight: 900, letterSpacing: '-0.03em', margin: '0 0 12px 0', color: '#ffffff' }}>
            About the Model & Research Benchmark
          </h1>
          <p style={{ fontSize: '1.05rem', color: 'var(--text-secondary)', maxWidth: 740, margin: '0 auto', lineHeight: 1.6 }}>
            Comprehensive specifications of the CareGuard AI multimodal neural architecture, clinical dataset partitioning, empirical test set metrics, and investigational boundaries.
          </p>
        </div>

        {/* 1. PROJECT PURPOSE & INTENDED USE */}
        <section style={sectionCardStyle}>
          <div style={sectionHeaderStyle}>
            <div style={iconBoxStyle('#3b82f6')}><Activity size={20} color="#60a5fa" /></div>
            <div>
              <h2 style={sectionTitleStyle}>1. Project Purpose & Intended Use</h2>
              <div style={sectionSubtitleStyle}>Clinical decision-support scope and boundaries</div>
            </div>
          </div>

          <p style={paragraphStyle}>
            CareGuard AI is an <strong>investigational clinical decision support prototype</strong> developed for early risk screening of sepsis and acute physiological deterioration in monitored inpatient and intensive care environments.
          </p>
          <p style={paragraphStyle}>
            Its primary objective is to assist clinicians by surfacing subtle, non-linear correlations across continuous bedside observations (heart rate, blood pressure, oxygen saturation, temperature, respiratory rate), laboratory markers (lactate, WBC, creatinine), and clinical narrative notes hours before overt septic shock manifests.
          </p>
          <div style={{ marginTop: 14, padding: '12px 16px', background: 'rgba(239, 68, 68, 0.08)', borderRadius: 10, border: '1px solid rgba(239, 68, 68, 0.25)', fontSize: '0.88rem', color: '#fca5a5', lineHeight: 1.5 }}>
            <strong>Important Boundary:</strong> CareGuard AI is an algorithmic screening tool and is <em>not</em> an autonomous diagnostic device. It does not replace direct bedside examination, laboratory re-testing, or independent physician judgment.
          </div>
        </section>

        {/* 2. ARCHITECTURE & MODEL ROLES */}
        <section style={{ ...sectionCardStyle, marginTop: 24 }}>
          <div style={sectionHeaderStyle}>
            <div style={iconBoxStyle('#8b5cf6')}><Layers size={20} color="#a855f7" /></div>
            <div>
              <h2 style={sectionTitleStyle}>2. Architecture & Component Roles</h2>
              <div style={sectionSubtitleStyle}>Multi-tiered ensemble and multimodal cross-attention design</div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 16, marginTop: 18 }}>
            <div style={subCardStyle}>
              <div style={{ fontSize: '0.96rem', fontWeight: 700, color: '#60a5fa', marginBottom: 6 }}>
                Tree Ensemble Baseline
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5, margin: 0 }}>
                Includes <strong>XGBoost</strong>, <strong>LightGBM</strong>, and <strong>Random Forest</strong> models trained on tabular ICU vitals. Provides rock-solid tabular baselines with strong resilience to extreme outliers and missing values.
              </p>
            </div>

            <div style={subCardStyle}>
              <div style={{ fontSize: '0.96rem', fontWeight: 700, color: '#38bdf8', marginBottom: 6 }}>
                FT-Transformer & Integration
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5, margin: 0 }}>
                <strong>Feature Tokenizer Transformer</strong> projects numerical features into dense embeddings, capturing feature interactions through multi-head self-attention. The <strong>TabularIntegrationModule</strong> projects the XGBoost margin into 16 dimensions and adds it directly into FT-Transformer's 64-dim representation (h_tab).
              </p>
            </div>

            <div style={subCardStyle}>
              <div style={{ fontSize: '0.96rem', fontWeight: 700, color: '#c084fc', marginBottom: 6 }}>
                Bio_ClinicalBERT
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5, margin: 0 }}>
                Domain-adapted transformer pretrained on MIMIC-III clinical text. Encodes doctor and nurse impressions into a <strong>768-dimensional token sequence</strong>. Uses zero-masking (`text_mask = 0`) when notes are omitted.
              </p>
            </div>

            <div style={subCardStyle}>
              <div style={{ fontSize: '0.96rem', fontWeight: 700, color: '#34d399', marginBottom: 6 }}>
                Cross-Attention Fusion (128-Dim)
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5, margin: 0 }}>
                Both tabular (64-dim) and clinical text (768-dim) are projected to a shared <strong>128-dimensional latent space</strong>. A 4-head cross-attention layer allows the tabular representation to query clinical text tokens to yield a joint patient representation.
              </p>
            </div>
          </div>
        </section>

        {/* 3. DATA & PREPROCESSING */}
        <section style={{ ...sectionCardStyle, marginTop: 24 }}>
          <div style={sectionHeaderStyle}>
            <div style={iconBoxStyle('#06b6d4')}><Database size={20} color="#22d3ee" /></div>
            <div>
              <h2 style={sectionTitleStyle}>3. Data & Preprocessing Specifications</h2>
              <div style={sectionSubtitleStyle}>PhysioNet / Computing in Cardiology Challenge 2019 Sepsis Cohort</div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14, margin: '16px 0' }}>
            <div style={statBoxStyle}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Total ICU Patients</div>
              <div style={{ fontSize: '1.6rem', fontWeight: 900, color: '#ffffff', margin: '2px 0' }}>40,336</div>
              <div style={{ fontSize: '0.74rem', color: '#60a5fa' }}>PhysioNet Challenge 2019</div>
            </div>

            <div style={statBoxStyle}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Training Set (80%)</div>
              <div style={{ fontSize: '1.6rem', fontWeight: 900, color: '#ffffff', margin: '2px 0' }}>32,268</div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>Stratified split</div>
            </div>

            <div style={statBoxStyle}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Validation Set (10%)</div>
              <div style={{ fontSize: '1.6rem', fontWeight: 900, color: '#ffffff', margin: '2px 0' }}>4,034</div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>Calibration & tuning</div>
            </div>

            <div style={statBoxStyle}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Held-out Test Set (10%)</div>
              <div style={{ fontSize: '1.6rem', fontWeight: 900, color: '#ffffff', margin: '2px 0' }}>4,034</div>
              <div style={{ fontSize: '0.74rem', color: '#34d399' }}>Final benchmark evaluation</div>
            </div>
          </div>

          <p style={paragraphStyle}>
            <strong>Input Feature Standard:</strong> 10 core clinical indicators are derived from continuous ICU bedside monitoring: Heart Rate (`HR_last`), Oxygen Saturation (`O2Sat_last`), Body Temperature (`Temp_last`), Systolic Blood Pressure (`SBP_last`), Respiratory Rate (`Resp_last`), White Blood Cells (`WBC_last`), Serum Creatinine (`Creatinine_last`), Blood Lactate (`Lactate_last`), Age, and Gender.
          </p>
          <p style={paragraphStyle}>
            <strong>Population Base Rate:</strong> Overall sepsis incidence in the ICU cohort is approximately <strong>7.27%</strong>. This realistic class imbalance is critical: a calibrated probability of 18% reflects a substantial <strong>2.5× elevation</strong> over background ICU population risk.
          </p>
        </section>

        {/* 4. RESEARCH EVALUATION METRICS */}
        <section style={{ ...sectionCardStyle, marginTop: 24 }}>
          <div style={sectionHeaderStyle}>
            <div style={iconBoxStyle('#10b981')}><BarChart2 size={20} color="#34d399" /></div>
            <div>
              <h2 style={sectionTitleStyle}>4. Research Evaluation Metrics</h2>
              <div style={sectionSubtitleStyle}>Empirical performance on the 4,034 held-out ICU test patients</div>
            </div>
          </div>

          <div style={{ overflowX: 'auto', marginTop: 14 }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left', color: 'var(--text-muted)' }}>
                  <th style={{ padding: '10px 14px' }}>Model Architecture</th>
                  <th style={{ padding: '10px 14px' }}>Test AUROC</th>
                  <th style={{ padding: '10px 14px' }}>AUPRC</th>
                  <th style={{ padding: '10px 14px' }}>Brier Calibration Score</th>
                  <th style={{ padding: '10px 14px' }}>Latency</th>
                </tr>
              </thead>
              <tbody>
                <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                  <td style={{ padding: '12px 14px', fontWeight: 700, color: '#60a5fa' }}>Multimodal Cross-Attention Fusion</td>
                  <td style={{ padding: '12px 14px', fontWeight: 800, color: '#34d399' }}>0.8149</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.3121</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.0570 (Well-calibrated)</td>
                  <td style={{ padding: '12px 14px', color: 'var(--text-secondary)' }}>&lt; 150 ms</td>
                </tr>
                <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                  <td style={{ padding: '12px 14px', fontWeight: 600, color: '#ffffff' }}>Tabular 4-Model Weighted Ensemble</td>
                  <td style={{ padding: '12px 14px', fontWeight: 800, color: '#34d399' }}>0.8240</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.3205</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.0562</td>
                  <td style={{ padding: '12px 14px', color: 'var(--text-secondary)' }}>&lt; 25 ms</td>
                </tr>
                <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                  <td style={{ padding: '12px 14px', color: 'var(--text-secondary)' }}>FT-Transformer Standalone</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.7916</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.2840</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.0612</td>
                  <td style={{ padding: '12px 14px', color: 'var(--text-secondary)' }}>&lt; 20 ms</td>
                </tr>
                <tr>
                  <td style={{ padding: '12px 14px', color: 'var(--text-secondary)' }}>XGBoost Baseline</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.8112</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.3015</td>
                  <td style={{ padding: '12px 14px', color: '#ffffff' }}>0.0581</td>
                  <td style={{ padding: '12px 14px', color: 'var(--text-secondary)' }}>&lt; 5 ms</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 10 }}>
            *Note: Brier score reflects mean squared difference between predicted probabilities and actual binary outcomes (lower is superior; &lt;0.06 denotes excellent calibration).
          </div>
        </section>

        {/* 5. EXPLAINABILITY & SBAR */}
        <section style={{ ...sectionCardStyle, marginTop: 24 }}>
          <div style={sectionHeaderStyle}>
            <div style={iconBoxStyle('#f59e0b')}><TrendingUp size={20} color="#fbbf24" /></div>
            <div>
              <h2 style={sectionTitleStyle}>5. Explainability Framework & SBAR Generation</h2>
              <div style={sectionSubtitleStyle}>Dual-modality attributions and automated clinical communication</div>
            </div>
          </div>

          <p style={paragraphStyle}>
            <strong>TreeSHAP (Tabular Modality):</strong> Feature attributions are computed directly from the base XGBoost booster using the TreeSHAP algorithm (Lundberg et al., Nature Machine Intelligence 2020), ensuring mathematical consistency and local accuracy for every physiological variable.
          </p>
          <p style={paragraphStyle}>
            <strong>Riemann-Sum Integrated Gradients (Text Modality):</strong> Token attributions on ClinicalBERT are calculated by accumulating gradients along the straight-line path between a zero baseline embedding and the patient’s input word embeddings (Sundararajan et al., ICML 2017).
          </p>
          <p style={paragraphStyle}>
            <strong>Evidence-Grounded SBAR:</strong> Clinical handover summaries are synthesized by LLaMA-3.1-70B via Groq using a strict factual prompt containing only verified patient measurements and model risk outputs. If the LLM service is offline, a deterministic rule-based template automatically generates the standard SBAR report.
          </p>
        </section>

        {/* 6. LIMITATIONS & DISCLAIMER */}
        <section style={{ ...sectionCardStyle, marginTop: 24, border: '1px solid rgba(239, 68, 68, 0.35)', background: 'rgba(239, 68, 68, 0.04)' }}>
          <div style={sectionHeaderStyle}>
            <div style={iconBoxStyle('#ef4444')}><ShieldAlert size={20} color="#f87171" /></div>
            <div>
              <h2 style={{ ...sectionTitleStyle, color: '#fca5a5' }}>6. Limitations & Investigational Disclaimer</h2>
              <div style={sectionSubtitleStyle}>Regulatory status and clinical limitations</div>
            </div>
          </div>

          <ul style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6, paddingLeft: 20, margin: 0 }}>
            <li><strong>Investigational Software Prototype:</strong> CareGuard AI is developed exclusively for academic and demonstration purposes. It has not been evaluated or cleared by the US Food and Drug Administration (FDA), European Medicines Agency (CE), or CDSCO.</li>
            <li><strong>No Autonomous Clinical Authority:</strong> Predictive risk scores and AI-generated SBAR recommendations must be verified by a licensed healthcare professional before any clinical interventions, fluid resuscitations, or medication changes are initiated.</li>
            <li><strong>Observational Dataset Domain:</strong> Models were trained on the retrospective PhysioNet 2019 ICU population. Performance may vary in outpatient settings, pediatric cohorts, or across hospital EHR systems with differing documentation practices.</li>
          </ul>
        </section>

        {/* CTA Back to Risk Assessment */}
        <div style={{ marginTop: 40, textAlign: 'center' }}>
          <Link
            to="/"
            style={{
              background: 'linear-gradient(135deg, #3b82f6, #06b6d4)',
              color: '#ffffff',
              padding: '12px 28px',
              borderRadius: 10,
              fontWeight: 700,
              fontSize: '0.95rem',
              textDecoration: 'none',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              boxShadow: '0 0 20px rgba(59, 130, 246, 0.4)',
            }}
          >
            Go to Risk Assessment Page
            <ArrowRight size={18} />
          </Link>
        </div>
      </main>
    </div>
  );
}

// ----------------------------------------------------
// STYLES
// ----------------------------------------------------
const sectionCardStyle = {
  background: 'var(--bg-surface)',
  borderRadius: 16,
  border: '1px solid var(--border)',
  padding: '26px 30px',
};

const subCardStyle = {
  background: 'var(--bg-base)',
  borderRadius: 12,
  border: '1px solid var(--border)',
  padding: 18,
};

const sectionHeaderStyle = {
  display: 'flex',
  alignItems: 'center',
  gap: 14,
  marginBottom: 16,
};

const iconBoxStyle = (color) => ({
  width: 40,
  height: 40,
  borderRadius: 10,
  background: `rgba(${color === '#3b82f6' ? '59, 130, 246' : color === '#8b5cf6' ? '139, 92, 246' : color === '#06b6d4' ? '6, 182, 212' : color === '#10b981' ? '16, 185, 129' : color === '#f59e0b' ? '245, 158, 11' : '239, 68, 68'}, 0.15)`,
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  flexShrink: 0,
});

const sectionTitleStyle = {
  fontSize: '1.25rem',
  fontWeight: 800,
  margin: 0,
  color: '#ffffff',
  letterSpacing: '-0.01em',
};

const sectionSubtitleStyle = {
  fontSize: '0.85rem',
  color: 'var(--text-secondary)',
  marginTop: 2,
};

const paragraphStyle = {
  fontSize: '0.92rem',
  color: 'var(--text-secondary)',
  lineHeight: 1.6,
  marginBottom: 12,
};

const statBoxStyle = {
  background: 'var(--bg-base)',
  borderRadius: 10,
  border: '1px solid var(--border)',
  padding: '14px 16px',
};
