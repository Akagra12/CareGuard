import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import HeaderNav from '../components/HeaderNav';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Calendar,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  FileText,
  Filter,
  ListChecks,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  User,
  Zap,
} from 'lucide-react';
import api from '../services/api';

// Clinical Precautions Grounded in Sepsis Screening Risk Category
const CLINICAL_PRECAUTIONS = {
  low: {
    title: 'Low Risk Clinical Precautions',
    badge: 'LOW RISK PRECAUTIONS',
    color: '#34d399',
    bg: 'rgba(16, 185, 129, 0.08)',
    border: 'rgba(16, 185, 129, 0.3)',
    items: [
      'Review current patient observations.',
      'Continue routine clinical assessment.',
      'Reassess if symptoms change.',
      'Seek clinical review if new warning signs appear.',
    ],
  },
  moderate: {
    title: 'Moderate Risk Clinical Precautions',
    badge: 'MODERATE RISK PRECAUTIONS',
    color: '#fbbf24',
    bg: 'rgba(245, 158, 11, 0.08)',
    border: 'rgba(245, 158, 11, 0.3)',
    items: [
      'Arrange timely clinician review.',
      'Repeat relevant vital signs as clinically appropriate.',
      'Review laboratory findings and clinical notes.',
      'Watch for signs of deterioration under clinical supervision.',
      'Escalate if the patient\'s condition worsens.',
    ],
  },
  high: {
    title: 'High Risk Urgent Precautions',
    badge: 'HIGH RISK URGENT PRECAUTIONS',
    color: '#f87171',
    bg: 'rgba(239, 68, 68, 0.08)',
    border: 'rgba(239, 68, 68, 0.35)',
    items: [
      'Seek immediate clinical assessment.',
      'Escalate urgently to the treating clinical team.',
      'Evaluate for possible organ dysfunction.',
      'Follow the institution\'s approved emergency and sepsis protocols.',
      'Do not delay urgent care while waiting for another AI prediction.',
    ],
  },
};

export default function AssessmentHistory() {
  const navigate = useNavigate();
  const [loading, setLoading] = useState(true);
  const [assessments, setAssessments] = useState([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedRiskFilter, setSelectedRiskFilter] = useState('all'); // 'all' | 'high' | 'moderate' | 'low'
  const [expandedId, setExpandedId] = useState(null);
  const [precautionsExpandedId, setPrecautionsExpandedId] = useState(null);
  const [error, setError] = useState(null);

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      // First try dedicated /dashboard/history endpoint
      try {
        const res = await api.get('/dashboard/history');
        if (res.data?.consultations) {
          setAssessments(res.data.consultations);
          setLoading(false);
          return;
        }
      } catch (e) {
        console.warn('Dedicated history endpoint fallback:', e.message);
      }

      // Fallback: fetch via /dashboard/patients and map latest assessments
      const patientsRes = await api.get('/dashboard/patients');
      const patients = patientsRes.data?.patients || [];
      const mapped = patients
        .filter((p) => p.latestRisk)
        .map((p) => ({
          _id: p._id,
          customPatientId: p.name.replace(/^Patient\s+/, '') || String(p._id).slice(-6),
          patientId: {
            name: p.name,
            age: p.age,
            gender: p.gender,
          },
          createdAt: p.lastActivity || p.createdAt,
          riskPrediction: p.latestRisk,
          shapExplanation: p.topFactors || [],
          extractedData: {
            vitals: p.latestVitals || {},
            labs: {},
          },
        }));

      setAssessments(mapped);
    } catch (err) {
      console.error('[CareGuard] Failed to fetch assessment history:', err);
      setError('Unable to load assessment history from database.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  const toggleExpand = (id) => {
    setExpandedId((prev) => (prev === id ? null : id));
  };

  const handleLoadIntoForm = (assessment) => {
    const vitals = assessment.extractedData?.vitals || {};
    const labs = assessment.extractedData?.labs || {};
    const pred = assessment.riskPrediction || {};

    const preloadData = {
      patientId: assessment.customPatientId || assessment.patientId?.name?.replace(/^Patient\s+/, '') || 'PT-LOADED',
      age: assessment.patientId?.age || 65,
      gender: assessment.patientId?.gender || 'male',
      vitals: {
        hr: vitals.hr || vitals.heart_rate || vitals.HR,
        sbp: vitals.sbp || vitals.bp_systolic || vitals.SysBP,
        dbp: vitals.dbp || vitals.bp_diastolic || vitals.DiaBP,
        spo2: vitals.spo2 || vitals.O2Sat,
        temp: vitals.temp || vitals.temperature || vitals.Temp,
        resp: vitals.resp || vitals.respiratory_rate || vitals.Resp,
      },
      labs: {
        wbc: labs.wbc || labs.WBC,
        creatinine: labs.creatinine || labs.Creatinine,
        lactate: labs.lactate || labs.Lactate,
        platelets: labs.platelets || labs.Platelets,
        bun: labs.bun || labs.BUN,
        glucose: labs.glucose || labs.Glucose,
      },
      clinicalText: assessment.messages?.[0]?.content?.replace(/^Multimodal evaluation note:\s*/, '') || '',
      isSyntheticNote: !!pred.clinical_text_is_synthetic,
    };

    navigate('/', { state: { preload: preloadData } });
  };

  // Filter & Search logic
  const filtered = assessments.filter((item) => {
    const level = (item.riskPrediction?.level || 'low').toLowerCase();
    if (selectedRiskFilter !== 'all' && level !== selectedRiskFilter) {
      return false;
    }

    if (!searchQuery.trim()) return true;
    const q = searchQuery.toLowerCase();
    const pid = (item.customPatientId || item.patientId?.name || '').toLowerCase();
    const disease = (item.riskPrediction?.predicted_disease || '').toLowerCase();
    const icd = (item.riskPrediction?.icd10_code || '').toLowerCase();
    return pid.includes(q) || disease.includes(q) || icd.includes(q);
  });

  // Risk Counts
  const counts = {
    total: assessments.length,
    high: assessments.filter((a) => (a.riskPrediction?.level || '').toLowerCase() === 'high').length,
    moderate: assessments.filter((a) => (a.riskPrediction?.level || '').toLowerCase() === 'moderate').length,
    low: assessments.filter((a) => (a.riskPrediction?.level || '').toLowerCase() === 'low').length,
  };

  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg-base, #0b1120)', color: 'var(--text-primary, #f8fafc)', paddingBottom: 60 }}>
      <HeaderNav />

      <main style={{ maxWidth: 1100, margin: '28px auto', padding: '0 20px' }}>
        {/* Page Title & Refresh */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 16, marginBottom: 24 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: 10,
                  background: 'linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(6, 182, 212, 0.2))',
                  border: '1px solid rgba(59, 130, 246, 0.35)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <Activity size={20} color="#60a5fa" />
              </div>
              <div>
                <h1 style={{ fontSize: '1.75rem', fontWeight: 800, margin: 0, color: '#ffffff', letterSpacing: '-0.02em' }}>
                  Assessment History
                </h1>
                <p style={{ fontSize: '0.88rem', color: '#94a3b8', margin: '2px 0 0 0' }}>
                  Review permanently saved patient risk assessments, model predictions, and physiological records.
                </p>
              </div>
            </div>
          </div>

          <button
            onClick={fetchHistory}
            disabled={loading}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '8px 16px',
              borderRadius: 8,
              background: 'rgba(255, 255, 255, 0.05)',
              border: '1px solid rgba(255, 255, 255, 0.12)',
              color: '#e2e8f0',
              fontSize: '0.85rem',
              fontWeight: 600,
              cursor: loading ? 'not-allowed' : 'pointer',
              transition: 'all 0.15s ease',
            }}
          >
            <RefreshCw size={15} className={loading ? 'spin' : ''} />
            {loading ? 'Refreshing...' : 'Refresh Records'}
          </button>
        </div>

        {/* Acuity Summary Counter Cards */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
            gap: 14,
            marginBottom: 24,
          }}
        >
          <div
            style={{
              padding: '14px 18px',
              borderRadius: 12,
              background: 'rgba(15, 23, 42, 0.65)',
              border: '1px solid rgba(255, 255, 255, 0.08)',
            }}
          >
            <div style={{ fontSize: '0.78rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
              Total Assessments
            </div>
            <div style={{ fontSize: '1.65rem', fontWeight: 800, color: '#f8fafc', marginTop: 4 }}>
              {counts.total}
            </div>
          </div>

          <div
            style={{
              padding: '14px 18px',
              borderRadius: 12,
              background: 'rgba(239, 68, 68, 0.08)',
              border: '1px solid rgba(239, 68, 68, 0.25)',
            }}
          >
            <div style={{ fontSize: '0.78rem', color: '#f87171', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
              High Risk / Critical
            </div>
            <div style={{ fontSize: '1.65rem', fontWeight: 800, color: '#ef4444', marginTop: 4 }}>
              {counts.high}
            </div>
          </div>

          <div
            style={{
              padding: '14px 18px',
              borderRadius: 12,
              background: 'rgba(245, 158, 11, 0.08)',
              border: '1px solid rgba(245, 158, 11, 0.25)',
            }}
          >
            <div style={{ fontSize: '0.78rem', color: '#fbbf24', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
              Moderate Risk
            </div>
            <div style={{ fontSize: '1.65rem', fontWeight: 800, color: '#f59e0b', marginTop: 4 }}>
              {counts.moderate}
            </div>
          </div>

          <div
            style={{
              padding: '14px 18px',
              borderRadius: 12,
              background: 'rgba(16, 185, 129, 0.08)',
              border: '1px solid rgba(16, 185, 129, 0.25)',
            }}
          >
            <div style={{ fontSize: '0.78rem', color: '#34d399', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
              Low Risk Baseline
            </div>
            <div style={{ fontSize: '1.65rem', fontWeight: 800, color: '#10b981', marginTop: 4 }}>
              {counts.low}
            </div>
          </div>
        </div>

        {/* Filter & Search Bar */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 12,
            alignItems: 'center',
            justifyContent: 'space-between',
            marginBottom: 20,
            padding: '14px 18px',
            borderRadius: 12,
            background: 'rgba(15, 23, 42, 0.7)',
            border: '1px solid rgba(255, 255, 255, 0.08)',
          }}
        >
          {/* Search Box */}
          <div style={{ position: 'relative', flex: '1 1 260px' }}>
            <Search size={16} color="#94a3b8" style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)' }} />
            <input
              type="text"
              placeholder="Search by Patient ID, Condition, or ICD-10..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                width: '100%',
                padding: '9px 12px 9px 36px',
                borderRadius: 8,
                background: 'rgba(255, 255, 255, 0.05)',
                border: '1px solid rgba(255, 255, 255, 0.12)',
                color: '#f8fafc',
                fontSize: '0.88rem',
                outline: 'none',
                boxSizing: 'border-box',
              }}
            />
          </div>

          {/* Risk Level Filter Buttons */}
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {[
              { id: 'all', label: 'All Risks' },
              { id: 'high', label: 'High Risk' },
              { id: 'moderate', label: 'Moderate' },
              { id: 'low', label: 'Low Risk' },
            ].map((f) => (
              <button
                key={f.id}
                onClick={() => setSelectedRiskFilter(f.id)}
                style={{
                  padding: '7px 13px',
                  borderRadius: 7,
                  fontSize: '0.82rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  border: selectedRiskFilter === f.id ? '1px solid #3b82f6' : '1px solid rgba(255, 255, 255, 0.1)',
                  background: selectedRiskFilter === f.id ? 'rgba(59, 130, 246, 0.22)' : 'rgba(255, 255, 255, 0.03)',
                  color: selectedRiskFilter === f.id ? '#60a5fa' : '#94a3b8',
                  transition: 'all 0.15s ease',
                }}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {/* Error Banner */}
        {error && (
          <div
            style={{
              padding: '12px 16px',
              borderRadius: 8,
              background: 'rgba(239, 68, 68, 0.12)',
              border: '1px solid rgba(239, 68, 68, 0.3)',
              color: '#fca5a5',
              fontSize: '0.88rem',
              marginBottom: 20,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
            }}
          >
            <AlertTriangle size={18} color="#ef4444" />
            {error}
          </div>
        )}

        {/* Assessment Cards List */}
        {loading ? (
          <div style={{ textAlign: 'center', padding: '60px 20px', color: '#94a3b8' }}>
            <div className="spinner-lg" style={{ margin: '0 auto 16px' }} />
            <div>Loading consultation history from database...</div>
          </div>
        ) : filtered.length === 0 ? (
          <div
            style={{
              textAlign: 'center',
              padding: '60px 20px',
              borderRadius: 14,
              background: 'rgba(15, 23, 42, 0.5)',
              border: '1px dashed rgba(255, 255, 255, 0.12)',
            }}
          >
            <Activity size={40} color="#475569" style={{ margin: '0 auto 12px' }} />
            <h3 style={{ fontSize: '1.15rem', color: '#e2e8f0', margin: '0 0 6px 0' }}>
              No Assessments Found
            </h3>
            <p style={{ fontSize: '0.88rem', color: '#94a3b8', margin: '0 0 20px 0', maxWidth: 440, marginLeft: 'auto', marginRight: 'auto' }}>
              {searchQuery || selectedRiskFilter !== 'all'
                ? 'No past assessments matched your current search filters. Try clearing your search query.'
                : 'No saved patient assessments currently exist in the database. Run your first prediction now!'}
            </p>
            <button
              onClick={() => navigate('/')}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 8,
                padding: '10px 20px',
                borderRadius: 8,
                background: 'linear-gradient(135deg, #3b82f6, #2563eb)',
                color: '#ffffff',
                fontWeight: 600,
                fontSize: '0.88rem',
                border: 'none',
                cursor: 'pointer',
              }}
            >
              <Zap size={16} />
              Run New Assessment
            </button>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {filtered.map((item) => {
              const pred = item.riskPrediction || {};
              const vitals = item.extractedData?.vitals || {};
              const labs = item.extractedData?.labs || {};
              const level = (pred.level || 'low').toLowerCase();
              const score = typeof pred.score === 'number' ? pred.score : 0;
              const isExpanded = expandedId === item._id;

              const levelMeta = {
                high: {
                  label: 'HIGH RISK',
                  color: '#ef4444',
                  bg: 'rgba(239, 68, 68, 0.14)',
                  border: 'rgba(239, 68, 68, 0.4)',
                },
                moderate: {
                  label: 'MODERATE RISK',
                  color: '#f59e0b',
                  bg: 'rgba(245, 158, 11, 0.14)',
                  border: 'rgba(245, 158, 11, 0.4)',
                },
                low: {
                  label: 'LOW RISK',
                  color: '#10b981',
                  bg: 'rgba(16, 185, 129, 0.14)',
                  border: 'rgba(16, 185, 129, 0.4)',
                },
              }[level] || {
                label: 'LOW RISK',
                color: '#10b981',
                bg: 'rgba(16, 185, 129, 0.14)',
                border: 'rgba(16, 185, 129, 0.4)',
              };

              const patientLabel = item.customPatientId || item.patientId?.name || 'Patient';
              const age = item.patientId?.age || vitals.age;
              const gender = item.patientId?.gender || vitals.gender;
              const dateStr = item.createdAt ? new Date(item.createdAt).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : 'Recent';

              return (
                <div
                  key={item._id}
                  style={{
                    borderRadius: 14,
                    background: 'rgba(15, 23, 42, 0.75)',
                    border: `1px solid ${isExpanded ? 'rgba(59, 130, 246, 0.45)' : 'rgba(255, 255, 255, 0.08)'}`,
                    transition: 'all 0.18s ease',
                    overflow: 'hidden',
                  }}
                >
                  {/* Card Header / Summary Row */}
                  <div
                    style={{
                      padding: '16px 20px',
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 14,
                      cursor: 'pointer',
                    }}
                    onClick={() => toggleExpand(item._id)}
                  >
                    {/* Patient & Timestamp */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
                      <div
                        style={{
                          width: 42,
                          height: 42,
                          borderRadius: 10,
                          background: levelMeta.bg,
                          border: `1px solid ${levelMeta.border}`,
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                        }}
                      >
                        <User size={20} color={levelMeta.color} />
                      </div>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                          <span style={{ fontSize: '1.05rem', fontWeight: 800, color: '#f8fafc' }}>
                            {patientLabel}
                          </span>
                          {(age || gender) && (
                            <span style={{ fontSize: '0.82rem', color: '#94a3b8' }}>
                              • {age ? `${age} yo` : ''} {gender ? (gender === 'female' || gender === 0 ? 'Female' : 'Male') : ''}
                            </span>
                          )}
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.78rem', color: '#64748b', marginTop: 3 }}>
                          <Clock size={13} />
                          <span>{dateStr}</span>
                          <span style={{ opacity: 0.5 }}>|</span>
                          <span style={{ fontFamily: 'monospace' }}>ID: {String(item._id).slice(-8)}</span>
                        </div>
                      </div>
                    </div>

                    {/* Acuity Badge & Quick Toggle */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                      <div
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 6,
                          padding: '6px 14px',
                          borderRadius: 8,
                          background: levelMeta.bg,
                          border: `1px solid ${levelMeta.border}`,
                          color: levelMeta.color,
                          fontWeight: 800,
                          fontSize: '0.82rem',
                          letterSpacing: '0.03em',
                        }}
                      >
                        <span
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: '50%',
                            background: levelMeta.color,
                            display: 'inline-block',
                          }}
                        />
                        {levelMeta.label} ({Math.round(score * 100)}%)
                      </div>

                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleExpand(item._id);
                        }}
                        style={{
                          background: 'rgba(255, 255, 255, 0.05)',
                          border: '1px solid rgba(255, 255, 255, 0.1)',
                          borderRadius: 8,
                          padding: '6px 8px',
                          color: '#94a3b8',
                          cursor: 'pointer',
                        }}
                        aria-label="Toggle details"
                      >
                        {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                      </button>
                    </div>
                  </div>

                  {/* Condition & Primary Screening Info */}
                  <div
                    style={{
                      padding: '0 20px 14px 20px',
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 10,
                      borderBottom: isExpanded ? '1px solid rgba(255, 255, 255, 0.06)' : 'none',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span style={{ fontSize: '0.88rem', fontWeight: 600, color: '#e2e8f0' }}>
                        {pred.predicted_disease || 'Sepsis Risk Assessment'}
                      </span>
                      {pred.icd10_code && (
                        <span
                          style={{
                            fontSize: '0.74rem',
                            fontWeight: 700,
                            padding: '2px 8px',
                            borderRadius: 6,
                            background: 'rgba(59, 130, 246, 0.15)',
                            color: '#60a5fa',
                            border: '1px solid rgba(59, 130, 246, 0.3)',
                          }}
                        >
                          ICD-10: {pred.icd10_code}
                        </span>
                      )}
                    </div>

                    {/* Physiological Tag Pills */}
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      {(vitals.hr || vitals.heart_rate) && (
                        <span style={{ fontSize: '0.74rem', padding: '2px 7px', borderRadius: 4, background: 'rgba(255,255,255,0.06)', color: '#cbd5e1' }}>
                          HR: {vitals.hr || vitals.heart_rate} bpm
                        </span>
                      )}
                      {(vitals.sbp || vitals.bp_systolic) && (
                        <span style={{ fontSize: '0.74rem', padding: '2px 7px', borderRadius: 4, background: 'rgba(255,255,255,0.06)', color: '#cbd5e1' }}>
                          BP: {vitals.sbp || vitals.bp_systolic}/{vitals.dbp || vitals.bp_diastolic || '--'}
                        </span>
                      )}
                      {(vitals.spo2 || vitals.O2Sat) && (
                        <span style={{ fontSize: '0.74rem', padding: '2px 7px', borderRadius: 4, background: 'rgba(255,255,255,0.06)', color: '#cbd5e1' }}>
                          SpO2: {vitals.spo2 || vitals.O2Sat}%
                        </span>
                      )}
                      {(labs.lactate || labs.Lactate) && (
                        <span style={{ fontSize: '0.74rem', padding: '2px 7px', borderRadius: 4, background: 'rgba(255,255,255,0.06)', color: '#cbd5e1' }}>
                          Lactate: {labs.lactate || labs.Lactate} mmol/L
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Expanded Detail Panel */}
                  {isExpanded && (
                    <div style={{ padding: '18px 20px', background: 'rgba(0, 0, 0, 0.22)' }}>
                      {/* Safety Alert (if any) */}
                      {pred.safety_alert && pred.safety_alert.level !== 'INFO' && (
                        <div
                          style={{
                            padding: '10px 14px',
                            borderRadius: 8,
                            background: pred.safety_alert.level === 'CRITICAL' ? 'rgba(239, 68, 68, 0.14)' : 'rgba(245, 158, 11, 0.14)',
                            border: `1px solid ${pred.safety_alert.level === 'CRITICAL' ? 'rgba(239, 68, 68, 0.35)' : 'rgba(245, 158, 11, 0.35)'}`,
                            color: pred.safety_alert.level === 'CRITICAL' ? '#fca5a5' : '#fcd34d',
                            fontSize: '0.82rem',
                            marginBottom: 14,
                            display: 'flex',
                            alignItems: 'center',
                            gap: 8,
                          }}
                        >
                          <ShieldAlert size={16} color={pred.safety_alert.level === 'CRITICAL' ? '#ef4444' : '#f59e0b'} />
                          <div>
                            <strong>SAFETY ALERT ({pred.safety_alert.level}):</strong> {pred.safety_alert.message}
                          </div>
                        </div>
                      )}

                      {/* Contributing Factors */}
                      <div style={{ marginBottom: 14 }}>
                        <div style={{ fontSize: '0.8rem', fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 8 }}>
                          Key Contributing Factors
                        </div>
                        {item.shapExplanation && item.shapExplanation.length > 0 ? (
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                            {item.shapExplanation.map((f, idx) => (
                              <div
                                key={idx}
                                style={{
                                  padding: '5px 10px',
                                  borderRadius: 6,
                                  background: 'rgba(255, 255, 255, 0.05)',
                                  border: '1px solid rgba(255, 255, 255, 0.1)',
                                  fontSize: '0.78rem',
                                  color: '#e2e8f0',
                                }}
                              >
                                <span style={{ fontWeight: 600 }}>{f.feature}</span>
                                {f.value !== undefined && <span style={{ color: '#94a3b8' }}>: {f.value}</span>}
                                {f.contribution !== undefined && (
                                  <span style={{ marginLeft: 6, color: f.contribution > 0 ? '#f87171' : '#34d399', fontWeight: 700 }}>
                                    ({f.contribution > 0 ? `+${(f.contribution * 100).toFixed(1)}%` : `${(f.contribution * 100).toFixed(1)}%`})
                                  </span>
                                )}
                              </div>
                            ))}
                          </div>
                        ) : (
                          <div style={{ fontSize: '0.82rem', color: '#64748b', fontStyle: 'italic' }}>
                            Model feature attribution not recorded for this consultation.
                          </div>
                        )}
                      </div>

                      {/* Clinical Notes Summary */}
                      {item.messages?.[0]?.content && (
                        <div style={{ marginBottom: 16 }}>
                          <div style={{ fontSize: '0.8rem', fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 6 }}>
                            Clinical Notes Recorded
                          </div>
                          <div
                            style={{
                              padding: '10px 14px',
                              borderRadius: 8,
                              background: 'rgba(255, 255, 255, 0.03)',
                              border: '1px solid rgba(255, 255, 255, 0.08)',
                              fontSize: '0.82rem',
                              color: '#cbd5e1',
                              lineHeight: 1.5,
                            }}
                          >
                            {item.messages[0].content.replace(/^Multimodal evaluation note:\s*/, '')}
                          </div>
                        </div>
                      )}

                      {/* Precautions Toggle & Panel */}
                      <div style={{ marginTop: 12, marginBottom: 14 }}>
                        <button
                          type="button"
                          onClick={() => setPrecautionsExpandedId((prev) => (prev === item._id ? null : item._id))}
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: 8,
                            padding: '6px 14px',
                            borderRadius: 6,
                            background: precautionsExpandedId === item._id ? 'rgba(59, 130, 246, 0.25)' : 'rgba(255, 255, 255, 0.05)',
                            border: precautionsExpandedId === item._id ? '1px solid #3b82f6' : '1px solid rgba(255, 255, 255, 0.1)',
                            color: '#60a5fa',
                            fontSize: '0.8rem',
                            fontWeight: 600,
                            cursor: 'pointer',
                          }}
                        >
                          <ShieldCheck size={14} />
                          <span>{precautionsExpandedId === item._id ? 'Hide Precautions' : 'View Precautions'}</span>
                          {precautionsExpandedId === item._id ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                        </button>

                        {precautionsExpandedId === item._id && (
                          <div
                            style={{
                              marginTop: 10,
                              borderRadius: 8,
                              padding: 14,
                              background: (CLINICAL_PRECAUTIONS[level] || CLINICAL_PRECAUTIONS.low).bg,
                              border: `1px solid ${(CLINICAL_PRECAUTIONS[level] || CLINICAL_PRECAUTIONS.low).border}`,
                            }}
                          >
                            <div style={{ fontSize: '0.84rem', fontWeight: 700, color: (CLINICAL_PRECAUTIONS[level] || CLINICAL_PRECAUTIONS.low).color, marginBottom: 8 }}>
                              {(CLINICAL_PRECAUTIONS[level] || CLINICAL_PRECAUTIONS.low).title}
                            </div>
                            <ul style={{ margin: '0 0 10px 0', paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 6 }}>
                              {(CLINICAL_PRECAUTIONS[level] || CLINICAL_PRECAUTIONS.low).items.map((p, i) => (
                                <li key={i} style={{ fontSize: '0.82rem', color: '#f1f5f9' }}>
                                  {p}
                                </li>
                              ))}
                            </ul>
                            <div style={{ fontSize: '0.74rem', color: '#94a3b8', fontStyle: 'italic' }}>
                              Educational precautions only. Not a prescription or automatic medical directive.
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Bottom Action: Load into Assessment Form */}
                      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, marginTop: 12 }}>
                        <button
                          onClick={() => handleLoadIntoForm(item)}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: 6,
                            padding: '8px 16px',
                            borderRadius: 8,
                            background: 'linear-gradient(135deg, #3b82f6, #2563eb)',
                            color: '#ffffff',
                            fontWeight: 600,
                            fontSize: '0.84rem',
                            border: 'none',
                            cursor: 'pointer',
                            boxShadow: '0 2px 8px rgba(37, 99, 235, 0.25)',
                          }}
                        >
                          <span>Load into Assessment Form</span>
                          <ArrowRight size={15} />
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </main>
    </div>
  );
}
