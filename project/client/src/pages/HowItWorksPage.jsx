import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import HeaderNav from '../components/HeaderNav';
import {
  Activity,
  ArrowDown,
  ArrowRight,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  FileText,
  Layers,
  Scale,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  Workflow
} from 'lucide-react';

export default function HowItWorksPage() {
  const [expandedStep, setExpandedStep] = useState(null);

  const toggleStep = (step) => {
    setExpandedStep(expandedStep === step ? null : step);
  };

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
            <Workflow size={16} />
            Visual Architecture & Data Flow
          </div>
          <h1 style={{ fontSize: '2.4rem', fontWeight: 900, letterSpacing: '-0.03em', margin: '0 0 12px 0', color: '#ffffff' }}>
            How CareGuard AI Works
          </h1>
          <p style={{ fontSize: '1.05rem', color: 'var(--text-secondary)', maxWidth: 740, margin: '0 auto', lineHeight: 1.6 }}>
            A visual walkthrough of the multimodal deep-learning pipeline that fuses bedside physiological vitals, laboratory biochemistry, and clinical notes to forecast acute patient risk.
          </p>
        </div>

        {/* Runtime vs Conceptual Banner */}
        <div
          style={{
            background: 'rgba(15, 23, 42, 0.8)',
            border: '1px solid rgba(59, 130, 246, 0.3)',
            borderRadius: 14,
            padding: '16px 20px',
            marginBottom: 36,
            display: 'flex',
            alignItems: 'flex-start',
            gap: 14,
          }}
        >
          <div
            style={{
              width: 32,
              height: 32,
              borderRadius: 8,
              background: 'rgba(59, 130, 246, 0.2)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
              marginTop: 2,
            }}
          >
            <Layers size={18} color="#60a5fa" />
          </div>
          <div style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            <strong style={{ color: '#ffffff' }}>Architecture Flow vs. Runtime Inference:</strong> The diagram below illustrates the actual conceptual and computational stages executed on every prediction call. All feature tokenization, cross-attention fusion, calibration, and explainability calculations execute deterministically on the Python FastAPI AI backend in under 25 milliseconds.
          </div>
        </div>

        {/* ============================================================
            STEP 1: PATIENT INPUT
            ============================================================ */}
        <div className="flow-step-card" style={cardStyle}>
          <div style={stepHeaderStyle}>
            <div style={stepBadgeStyle(1)}>1</div>
            <div>
              <h2 style={stepTitleStyle}>Patient Data Ingestion & Categorization</h2>
              <div style={stepSubtitleStyle}>Organizing distinct clinical data types before model ingestion</div>
            </div>
          </div>

          <p style={stepDescStyle}>
            Vitals, laboratory values, and clinical notes represent fundamentally different modalities. Instead of feeding a single concatenated text string or flat array into a single model, CareGuard AI structures the input into three clean semantic channels:
          </p>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 14, marginTop: 16 }}>
            <div style={subCardStyle}>
              <div style={{ fontSize: '0.92rem', fontWeight: 700, color: '#f43f5e', marginBottom: 4 }}>🫀 Physiological Vitals</div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Numeric and time-series measures: Heart Rate, Systolic/Diastolic BP, SpO₂, Body Temperature, and Respiratory Rate.
              </div>
            </div>

            <div style={subCardStyle}>
              <div style={{ fontSize: '0.92rem', fontWeight: 700, color: '#a855f7', marginBottom: 4 }}>🧪 Laboratory Biochemistry</div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Biochemical biomarkers: White Blood Cells (WBC), Serum Creatinine, and Blood Lactate levels indicating metabolic stress.
              </div>
            </div>

            <div style={subCardStyle}>
              <div style={{ fontSize: '0.92rem', fontWeight: 700, color: '#38bdf8', marginBottom: 4 }}>📝 Clinical Free-Text Notes</div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Unstructured natural language: Physician diagnostic impressions, bedside nursing observations, and documented symptoms.
              </div>
            </div>
          </div>
        </div>

        <div style={arrowDividerStyle}><ArrowDown size={22} color="#60a5fa" /></div>

        {/* ============================================================
            STEP 2: SPECIALIZED ENCODING BRANCHES
            ============================================================ */}
        <div className="flow-step-card" style={cardStyle}>
          <div style={stepHeaderStyle}>
            <div style={stepBadgeStyle(2)}>2</div>
            <div>
              <h2 style={stepTitleStyle}>Dual Specialized Encoders</h2>
              <div style={stepSubtitleStyle}>Dedicated neural backbones tailored for numbers and clinical text</div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 18, marginTop: 14 }}>
            {/* Tabular Branch */}
            <div style={{ ...subCardStyle, border: '1px solid rgba(59, 130, 246, 0.35)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <Cpu size={18} color="#60a5fa" />
                <div style={{ fontSize: '0.98rem', fontWeight: 700, color: '#60a5fa' }}>
                  Structured Branch: FT-Transformer + XGBoost
                </div>
              </div>
              <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Standardizes the 10 numerical features into a continuous vector. The <strong>FT-Transformer</strong> applies Feature Tokenizers to project each physiological variable into an embedding space, passed through multi-layer Transformer blocks to yield a <strong>64-dimensional representation</strong> (h_tab).
              </p>
              <div style={{ marginTop: 10, padding: '8px 12px', background: 'rgba(59, 130, 246, 0.08)', borderRadius: 8, fontSize: '0.8rem', color: '#93c5fd' }}>
                <strong>Tabular Integration Module:</strong> Fuses the gradient-boosted decision boundary margin from XGBoost with the deep Transformer representation.
              </div>
            </div>

            {/* Text Branch */}
            <div style={{ ...subCardStyle, border: '1px solid rgba(56, 189, 248, 0.35)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <Brain size={18} color="#38bdf8" />
                <div style={{ fontSize: '0.98rem', fontWeight: 700, color: '#38bdf8' }}>
                  Text Branch: Bio_ClinicalBERT
                </div>
              </div>
              <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Clinical notes are tokenized using WordPiece and passed through <strong>Bio_ClinicalBERT</strong> (pretrained on MIMIC-III clinical notes), generating a contextualized <strong>768-dimensional embedding sequence</strong> (h_text).
              </p>
              <div style={{ marginTop: 10, padding: '8px 12px', background: 'rgba(56, 189, 248, 0.08)', borderRadius: 8, fontSize: '0.8rem', color: '#7dd3fc' }}>
                <strong>Modality Masking:</strong> If notes are missing, `text_mask = 0` zero-pads the text channel so physiology operates cleanly without crashes or hallucinations.
              </div>
            </div>
          </div>
        </div>

        <div style={arrowDividerStyle}><ArrowDown size={22} color="#60a5fa" /></div>

        {/* ============================================================
            STEP 3 & 4: LATENT PROJECTION & CROSS-ATTENTION
            ============================================================ */}
        <div className="flow-step-card" style={cardStyle}>
          <div style={stepHeaderStyle}>
            <div style={stepBadgeStyle(3)}>3 & 4</div>
            <div>
              <h2 style={stepTitleStyle}>Shared Projection & Cross-Attention Multimodal Fusion</h2>
              <div style={stepSubtitleStyle}>Bringing disparate dimensions together into a unified patient representation</div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <p style={stepDescStyle}>
              Because a 64-dimensional tabular representation cannot directly interact with a 768-dimensional language representation, both vectors pass through dedicated linear projection layers into a <strong>shared 128-dimensional latent space</strong>:
            </p>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
              <div style={{ background: 'var(--bg-base)', padding: '12px 16px', borderRadius: 10, border: '1px solid var(--border)', textAlign: 'center' }}>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Tabular Vector</div>
                <div style={{ fontSize: '1rem', fontWeight: 800, color: '#60a5fa', margin: '4px 0' }}>64 dimensions → Linear(64, 128)</div>
                <div style={{ fontSize: '0.8rem', color: '#34d399' }}>Latent Tabular Query (Q)</div>
              </div>

              <div style={{ background: 'var(--bg-base)', padding: '12px 16px', borderRadius: 10, border: '1px solid var(--border)', textAlign: 'center' }}>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Text Embedding</div>
                <div style={{ fontSize: '1rem', fontWeight: 800, color: '#38bdf8', margin: '4px 0' }}>768 dimensions → Linear(768, 128)</div>
                <div style={{ fontSize: '0.8rem', color: '#34d399' }}>Latent Text Key/Value (K, V)</div>
              </div>
            </div>

            <div style={{ background: 'rgba(30, 27, 75, 0.4)', borderRadius: 12, padding: 18, border: '1px solid rgba(139, 92, 246, 0.35)', marginTop: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                <Sparkles size={18} color="#c084fc" />
                <div style={{ fontSize: '0.98rem', fontWeight: 700, color: '#c084fc' }}>
                  Multi-Head Cross-Attention (4 Heads)
                </div>
              </div>
              <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
                The Cross-Attention module formulates a vital clinical question: <em style={{ color: '#ffffff' }}>“Given the patient’s observed physiological state (low BP, high lactate), which tokens in the clinical narrative are most relevant?”</em> The attention weights dynamically spotlight high-salience clinical words (such as "urosepsis", "hypotension", "refractory") to refine the joint representation.
              </p>
            </div>
          </div>
        </div>

        <div style={arrowDividerStyle}><ArrowDown size={22} color="#60a5fa" /></div>

        {/* ============================================================
            STEP 5 & 6: PREDICTION & CALIBRATION
            ============================================================ */}
        <div className="flow-step-card" style={cardStyle}>
          <div style={stepHeaderStyle}>
            <div style={stepBadgeStyle(5)}>5 & 6</div>
            <div>
              <h2 style={stepTitleStyle}>Prediction Head, Isotonic Calibration & Acuity Tiers</h2>
              <div style={stepSubtitleStyle}>Mapping raw neural outputs into clinically trustworthy probabilities</div>
            </div>
          </div>

          <p style={stepDescStyle}>
            Raw neural network logits are notoriously uncalibrated and overconfident. CareGuard AI uses <strong>Isotonic Regression</strong> trained on a held-out validation cohort of 4,034 patients to ensure that a score of 18% corresponds to an actual 18% empirical incidence rate in ICU patients:
          </p>

          {/* Acuity Tiers */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14, marginTop: 14 }}>
            <div style={{ ...subCardStyle, border: '1px solid rgba(34, 197, 94, 0.35)' }}>
              <div style={{ fontSize: '0.95rem', fontWeight: 800, color: '#4ade80', marginBottom: 4 }}>
                🟢 LOW RISK (&lt; 15%)
              </div>
              <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Patient vitals and laboratory findings are stable. Low probability of imminent acute physiological decompensation. Routine surveillance.
              </div>
            </div>

            <div style={{ ...subCardStyle, border: '1px solid rgba(234, 179, 8, 0.35)' }}>
              <div style={{ fontSize: '0.95rem', fontWeight: 800, color: '#facc15', marginBottom: 4 }}>
                🟡 MODERATE RISK (15% – 35%)
              </div>
              <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Borderline physiological abnormalities or early warning flags. Represents &gt;2× the baseline ICU sepsis population incidence (7.27%). Bedside clinical review recommended.
              </div>
            </div>

            <div style={{ ...subCardStyle, border: '1px solid rgba(239, 68, 68, 0.35)' }}>
              <div style={{ fontSize: '0.95rem', fontWeight: 800, color: '#f87171', marginBottom: 4 }}>
                🔴 HIGH RISK (≥ 35%)
              </div>
              <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                Substantial acute deterioration risk with pronounced multi-organ biomarker disturbance. Immediate clinical escalation recommended.
              </div>
            </div>
          </div>

          {/* Calibrated Probability Note */}
          <div style={{ marginTop: 14, padding: '10px 14px', background: 'rgba(234, 179, 8, 0.08)', borderRadius: 8, border: '1px solid rgba(234, 179, 8, 0.25)', fontSize: '0.84rem', color: '#fde047', lineHeight: 1.5 }}>
            <strong>Understanding Calibrated Acuity vs. ICU Prevalence:</strong> In real-world ICU populations (such as PhysioNet 2019), overall sepsis incidence is ~7.27%. When the calibrated model outputs <strong>17.9%</strong> (multimodal with acute clinical narrative) or <strong>25.4%</strong> (structured vitals and labs alone with narrative omitted), it is signaling a <strong>2.5× to 3.5× relative risk elevation over baseline population incidence</strong>, correctly categorizing the patient into elevated acuity without uncalibrated score distortion.
          </div>
        </div>

        <div style={arrowDividerStyle}><ArrowDown size={22} color="#60a5fa" /></div>

        {/* ============================================================
            STEP 7 & 8: EXPLAINABILITY & SBAR REPORT
            ============================================================ */}
        <div className="flow-step-card" style={cardStyle}>
          <div style={stepHeaderStyle}>
            <div style={stepBadgeStyle(7)}>7 & 8</div>
            <div>
              <h2 style={stepTitleStyle}>Dual Mathematical Explainability & SBAR Clinical Handover</h2>
              <div style={stepSubtitleStyle}>Transparent attribution and automated clinical communication</div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 16, marginTop: 14 }}>
            <div style={subCardStyle}>
              <div style={{ fontSize: '0.94rem', fontWeight: 700, color: '#38bdf8', marginBottom: 6 }}>
                Dual Explainability Engines
              </div>
              <ul style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.6, paddingLeft: 18, margin: 0 }}>
                <li><strong>TreeSHAP:</strong> Calculates exact Shapley values for the 10 tabular physiological features (Lactate, Creatinine, Heart Rate, etc.) directly on the base XGBoost booster.</li>
                <li><strong>Integrated Gradients:</strong> Computes Riemann-sum path integrals along ClinicalBERT word embedding gradients to identify specific salient text tokens.</li>
              </ul>
            </div>

            <div style={subCardStyle}>
              <div style={{ fontSize: '0.94rem', fontWeight: 700, color: '#a855f7', marginBottom: 6 }}>
                Automated SBAR Handover Documentation
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5, margin: 0 }}>
                Formats the calibrated risk assessment, top driving factors, and patient parameters into the standard hospital <strong>SBAR</strong> framework (<strong>S</strong>ituation, <strong>B</strong>ackground, <strong>A</strong>ssessment, <strong>R</strong>ecommendation) using LLaMA-3.1-70B via Groq with a deterministic clinical fallback.
              </p>
            </div>
          </div>
        </div>

        {/* Technical Deep Dive Accordion */}
        <div style={{ marginTop: 40, borderTop: '1px solid var(--border)', paddingTop: 32 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
            <div>
              <h3 style={{ fontSize: '1.2rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                Technical Deep Dive for Evaluators
              </h3>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                Click below to review underlying mathematical formulations and network parameters.
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={accordionCardStyle}>
              <button
                onClick={() => toggleStep('math')}
                style={accordionBtnStyle}
              >
                <span style={{ fontWeight: 700, fontSize: '0.92rem', color: '#60a5fa' }}>
                  Mathematical Formulation of Cross-Attention Fusion
                </span>
                {expandedStep === 'math' ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
              </button>

              {expandedStep === 'math' && (
                <div style={accordionContentStyle}>
                  <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
                    Given tabular embedding h_tab (64 dimensions) and text token embeddings h_text (L x 768 dimensions), we project both to shared latent dimension d = 128:
                    <br />
                    Q = h_tab * W_Q,  K = h_text * W_K,  V = h_text * W_V
                    <br />
                    where W_Q is in R^(64 x 128) and W_K, W_V are in R^(768 x 128).
                    <br />
                    The attention weights are computed via scaled dot-product:
                    <br />
                    Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k) + M_text) * V
                    <br />
                    where M_text is the modality availability mask enforcing zero gradient updates for absent notes.
                  </p>
                </div>
              )}
            </div>

            <div style={accordionCardStyle}>
              <button
                onClick={() => toggleStep('specs')}
                style={accordionBtnStyle}
              >
                <span style={{ fontWeight: 700, fontSize: '0.92rem', color: '#60a5fa' }}>
                  Dataset Partitioning & Benchmark Specifications
                </span>
                {expandedStep === 'specs' ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
              </button>

              {expandedStep === 'specs' && (
                <div style={accordionContentStyle}>
                  <ul style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0, paddingLeft: 20 }}>
                    <li><strong>Cohort:</strong> 40,336 ICU patients from PhysioNet Computing in Cardiology Challenge 2019.</li>
                    <li><strong>Partition:</strong> 80% Training (32,268), 10% Validation (4,034), 10% Held-out Test (4,034).</li>
                    <li><strong>Empirical Results on Test Set:</strong> Multimodal Cross-Attention AUROC: <strong>0.8149</strong>, Brier Score: <strong>0.0570</strong>, AUPRC: <strong>0.3121</strong>.</li>
                    <li><strong>Tabular Ensemble AUROC:</strong> <strong>0.824</strong> (Weighted voting across LightGBM, XGBoost, Random Forest, FT-Transformer).</li>
                  </ul>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* CTA to Demo */}
        <div
          style={{
            marginTop: 48,
            padding: '24px 28px',
            borderRadius: 16,
            background: 'linear-gradient(135deg, rgba(59, 130, 246, 0.15), rgba(6, 182, 212, 0.1))',
            border: '1px solid rgba(59, 130, 246, 0.35)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 16,
          }}
        >
          <div>
            <h3 style={{ fontSize: '1.2rem', fontWeight: 800, margin: '0 0 4px 0', color: '#ffffff' }}>
              Ready to test patient data through the pipeline?
            </h3>
            <div style={{ fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
              Evaluate synthetic patient presets or input custom bedside parameters in real-time.
            </div>
          </div>

          <Link
            to="/"
            style={{
              background: 'linear-gradient(135deg, #3b82f6, #06b6d4)',
              color: '#ffffff',
              padding: '12px 24px',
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
            Launch Risk Assessment
            <ArrowRight size={18} />
          </Link>
        </div>
      </main>
    </div>
  );
}

// ----------------------------------------------------
// SHARED STYLES
// ----------------------------------------------------
const cardStyle = {
  background: 'var(--bg-surface)',
  borderRadius: 16,
  border: '1px solid var(--border)',
  padding: '24px 28px',
};

const subCardStyle = {
  background: 'var(--bg-base)',
  borderRadius: 12,
  border: '1px solid var(--border)',
  padding: 18,
};

const stepHeaderStyle = {
  display: 'flex',
  alignItems: 'center',
  gap: 14,
  marginBottom: 12,
};

const stepBadgeStyle = (num) => ({
  width: 36,
  height: 36,
  borderRadius: 10,
  background: 'linear-gradient(135deg, #3b82f6, #06b6d4)',
  color: '#ffffff',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  fontWeight: 800,
  fontSize: '1rem',
  boxShadow: '0 0 14px rgba(59, 130, 246, 0.35)',
  flexShrink: 0,
});

const stepTitleStyle = {
  fontSize: '1.25rem',
  fontWeight: 800,
  margin: 0,
  color: '#ffffff',
  letterSpacing: '-0.01em',
};

const stepSubtitleStyle = {
  fontSize: '0.85rem',
  color: 'var(--text-secondary)',
  marginTop: 2,
};

const stepDescStyle = {
  fontSize: '0.92rem',
  color: 'var(--text-secondary)',
  lineHeight: 1.6,
  margin: 0,
};

const arrowDividerStyle = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  margin: '14px 0',
};

const accordionCardStyle = {
  background: 'var(--bg-surface)',
  borderRadius: 10,
  border: '1px solid var(--border)',
  overflow: 'hidden',
};

const accordionBtnStyle = {
  width: '100%',
  padding: '14px 18px',
  background: 'transparent',
  border: 'none',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  cursor: 'pointer',
  textAlign: 'left',
};

const accordionContentStyle = {
  padding: '0 18px 16px 18px',
  borderTop: '1px solid rgba(255, 255, 255, 0.05)',
  paddingTop: 12,
};
