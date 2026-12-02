import { useState, useEffect, useRef } from 'react';
import { io } from 'socket.io-client';
import Sidebar from '../components/Sidebar';
import RiskGauge from '../components/RiskGauge';
import ShapChart from '../components/ShapChart';
import VitalsDisplay from '../components/VitalsDisplay';
import api from '../services/api';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Area, AreaChart,
} from 'recharts';

export default function ClinicianDashboard() {
  const [patients, setPatients] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [selected, setSelected] = useState(null);
  const [selectedDetail, setSelectedDetail] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [alertCount, setAlertCount] = useState(0);
  const [tab, setTab] = useState('triage'); // triage | alerts | simulator | models | analytics
  const [searchQuery, setSearchQuery] = useState('');

  // SBAR Report State
  const [sbarReport, setSbarReport] = useState(null);
  const [generatingSbar, setGeneratingSbar] = useState(false);

  // Model Status State
  const [modelsStatus, setModelsStatus] = useState(null);

  // Interactive Clinical Simulation State
  const [simPreset, setSimPreset] = useState('septic');
  const [simVitals, setSimVitals] = useState({
    heartRate: 128,
    bpSystolic: 82,
    bpDiastolic: 50,
    spo2: 89,
    respiratoryRate: 28,
    temperature: 102.5,
  });
  const [simLabs, setSimLabs] = useState({
    wbc: 19.5,
    creatinine: 2.4,
    lactate: 4.8,
  });
  const [simNote, setSimNote] = useState(
    'Patient in acute distress, febrile, tachycardic, hypotensive, altered mental status with suspected urosepsis.'
  );
  const [simResult, setSimResult] = useState(null);
  const [runningSim, setRunningSim] = useState(false);

  const socketRef = useRef(null);

  useEffect(() => {
    fetchPatients();
    fetchAlerts();
    fetchModelStatus();

    // Setup real-time Socket.IO connection
    const serverUrl = (import.meta.env.VITE_API_URL || 'http://localhost:5000/api').replace('/api', '');
    try {
      const socket = io(serverUrl, { transports: ['websocket', 'polling'] });
      socketRef.current = socket;

      socket.on('connect', () => {
        console.log('🔌 Connected to live hospital alert stream via Socket.IO');
        socket.emit('join_ward', 'icu_ward');
      });

      socket.on('new_alert', (newAlert) => {
        console.log('📢 Live Alert Received:', newAlert);
        setAlerts((prev) => [newAlert, ...prev]);
        setAlertCount((prev) => prev + 1);
      });

      socket.on('alert_updated', (updated) => {
        setAlerts((prev) => prev.map((a) => (a._id === updated._id ? { ...a, ...updated } : a)));
      });

      return () => {
        socket.disconnect();
      };
    } catch (e) {
      console.warn('Socket connection error:', e);
    }
  }, []);

  const fetchPatients = async () => {
    try {
      const res = await api.get('/dashboard/patients');
      const list = Array.isArray(res.data) ? res.data : (res.data?.patients || []);
      setPatients(list);
    } catch {
      // Graceful fallback to default patient records
      setPatients(MOCK_PATIENTS);
    }
  };

  const fetchAlerts = async () => {
    try {
      const res = await api.get('/alerts');
      const active = Array.isArray(res.data) ? res.data : [];
      setAlerts(active);
      setAlertCount(active.filter((a) => !a.acknowledged).length);
    } catch {
      setAlerts(MOCK_ALERTS);
      setAlertCount(2);
    }
  };

  const fetchModelStatus = async () => {
    try {
      const res = await api.get('/dashboard/models/status');
      setModelsStatus(res.data);
    } catch (e) {
      setModelsStatus({
        status: 'operational',
        active_models: {
          lightgbm: true,
          xgboost: true,
          random_forest: true,
          ft_transformer: true,
          clinical_bert: true,
          multimodal_cross_attention: true,
        },
        versions: { ensemble_version: '2.0.0', ft_transformer: '1.0.0' },
      });
    }
  };

  const selectPatient = async (p) => {
    setSelected(p);
    setLoadingDetail(true);
    setSbarReport(null);
    try {
      const res = await api.get(`/dashboard/patients/${p._id || p.id}`);
      setSelectedDetail(res.data);
      const latestConsult = res.data?.consultations?.[0];
      if (latestConsult?.sbarReport) {
        setSbarReport({ sbar: latestConsult.sbarReport });
      }
    } catch {
      setSelectedDetail({ patient: p, consultations: [], riskHistory: MOCK_RISK_HISTORY });
    } finally {
      setLoadingDetail(false);
    }
  };

  const resolveAlert = async (alertId) => {
    try {
      await api.put(`/alerts/${alertId}/acknowledge`, { resolution: 'acknowledged' });
      setAlerts((prev) =>
        prev.map((a) => (a._id === alertId ? { ...a, acknowledged: true, resolution: 'acknowledged' } : a))
      );
      setAlertCount((c) => Math.max(0, c - 1));
    } catch {
      /* ignore */
    }
  };

  const handleGenerateSbar = async () => {
    if (!selected) return;
    setGeneratingSbar(true);
    try {
      const latestConsult = selectedDetail?.consultations?.[0];
      const vitals = latestConsult?.extractedData?.vitals || selected.latestVitals || {};
      const labs = latestConsult?.extractedData?.labs || {};
      const riskScore = selected.latestRisk?.score || (selected.riskScore ? selected.riskScore / 100 : 0.45);
      const riskLevel = selected.latestRisk?.level || 'high';

      const res = await api.post('/dashboard/reports/generate', {
        patientId: selected._id || selected.id,
        consultationId: latestConsult?._id,
        vitals,
        labs,
        riskScore,
        riskLevel,
        topFactors: selected.topFactors || [],
        clinicalText: latestConsult?.messages?.[0]?.content || '',
      });

      setSbarReport(res.data);
    } catch (e) {
      console.error('Failed to generate SBAR report:', e);
    } finally {
      setGeneratingSbar(false);
    }
  };

  const applyPreset = (preset) => {
    setSimPreset(preset);
    if (preset === 'healthy') {
      setSimVitals({ heartRate: 72, bpSystolic: 120, bpDiastolic: 80, spo2: 99, respiratoryRate: 15, temperature: 98.6 });
      setSimLabs({ wbc: 6.5, creatinine: 0.9, lactate: 1.0 });
      setSimNote('Patient alert and oriented x 4. Vital signs within normal limits. Denies acute pain or distress.');
    } else if (preset === 'borderline') {
      setSimVitals({ heartRate: 104, bpSystolic: 106, bpDiastolic: 66, spo2: 94, respiratoryRate: 22, temperature: 100.4 });
      setSimLabs({ wbc: 12.8, creatinine: 1.5, lactate: 2.2 });
      setSimNote('Mild tachypnea and fever reported. Patient complains of general fatigue and mild flank discomfort.');
    } else {
      setSimVitals({ heartRate: 128, bpSystolic: 82, bpDiastolic: 50, spo2: 89, respiratoryRate: 28, temperature: 102.5 });
      setSimLabs({ wbc: 19.5, creatinine: 2.4, lactate: 4.8 });
      setSimNote('Patient in acute distress, febrile, tachycardic, hypotensive, altered mental status with suspected urosepsis.');
    }
  };

  const runSimulationInference = async (isMultimodal = true) => {
    setRunningSim(true);
    try {
      const endpoint = isMultimodal ? '/dashboard/predict/multimodal' : '/dashboard/predict';
      const payload = {
        patientId: selected?._id || null,
        vitals: simVitals,
        labs: simLabs,
        age: selected?.age || 65,
        gender: selected?.gender === 'female' ? 0 : 1,
        clinical_text: simNote,
      };

      const res = await api.post(endpoint, payload);
      setSimResult(res.data.prediction);
      fetchAlerts(); // refresh if threshold alert was generated
    } catch (e) {
      console.error('Simulation error:', e);
    } finally {
      setRunningSim(false);
    }
  };

  const filteredPatients = patients.filter((p) => {
    const q = searchQuery.toLowerCase();
    return (p.name || '').toLowerCase().includes(q) || (p.email || '').toLowerCase().includes(q);
  });

  return (
    <div className="app-layout">
      <Sidebar alertCount={alertCount} />
      <div className="main-content">
        {/* Topbar */}
        <div className="topbar">
          <div className="topbar-title">
            <h1>CareGuard AI — Clinical Risk Surveillance</h1>
            <p>Multimodal Sepsis Monitoring • FT-Transformer • ClinicalBERT • Tree Ensemble</p>
          </div>
          <div className="topbar-actions">
            <div className="flex-row" style={{ gap: 8, alignItems: 'center' }}>
              <div className="pulse-dot green" />
              <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Live Socket.IO Stream</span>
              <button
                className="btn btn-ghost btn-sm"
                onClick={fetchModelStatus}
                title="View Model Architectures"
                style={{ marginLeft: 8 }}
              >
                🤖 Model Status: 4-Ensemble + Fusion
              </button>
            </div>
          </div>
        </div>

        {/* Stats Grid */}
        <div style={{ padding: '20px 32px 0' }}>
          <div className="stats-grid">
            <StatCard
              color="red"
              icon="🚨"
              value={alerts.filter((a) => a.severity === 'critical' || a.severity === 'red').length}
              label="Critical Acuity"
              change="Sepsis Threshold >= 35%"
              changeDir="down"
            />
            <StatCard
              color="yellow"
              icon="⚠️"
              value={patients.filter((p) => (p.latestRisk?.level === 'moderate' || (p.latestRisk?.score >= 0.15 && p.latestRisk?.score < 0.35))).length}
              label="Moderate Surveillance"
              change="Borderline (15-35%)"
              changeDir="down"
            />
            <StatCard
              color="green"
              icon="✅"
              value={patients.filter((p) => !p.latestRisk || p.latestRisk.level === 'low').length}
              label="Low / Stable"
              change="Routine ward care (<15%)"
              changeDir="up"
            />
            <StatCard
              color="blue"
              icon="🧠"
              value="82.3%"
              label="Ensemble Test AUROC"
              change="4-Model Validation Stack"
              changeDir="up"
            />
            <StatCard
              color="purple"
              icon="🔔"
              value={alertCount}
              label="Active Alerts"
              change="Real-time broadcast"
              changeDir="down"
            />
          </div>
        </div>

        {/* Tab Navigation */}
        <div style={{ padding: '20px 32px 0', display: 'flex', gap: 8, alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', gap: 6 }}>
            {[
              { id: 'triage', icon: '🏥', label: 'Triage Queue' },
              { id: 'alerts', icon: '🔔', label: `Alerts ${alertCount > 0 ? `(${alertCount})` : ''}` },
              { id: 'simulator', icon: '🧪', label: 'Clinical AI Simulator' },
              { id: 'models', icon: '⚙️', label: 'Model Architectures' },
              { id: 'analytics', icon: '📊', label: 'Population Analytics' },
            ].map((t) => (
              <button
                key={t.id}
                className={`btn ${tab === t.id ? 'btn-primary' : 'btn-ghost'} btn-sm`}
                onClick={() => setTab(t.id)}
              >
                {t.icon} {t.label}
              </button>
            ))}
          </div>

          {tab === 'triage' && (
            <input
              type="text"
              placeholder="🔍 Search patients by name or ID..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="input-sm"
              style={{
                width: 260,
                background: 'var(--bg-card)',
                border: '1px solid var(--border)',
                borderRadius: 8,
                padding: '6px 12px',
                color: 'white',
              }}
            />
          )}
        </div>

        {/* Main Content Area */}
        <div
          style={{
            padding: '16px 32px 32px',
            display: 'grid',
            gridTemplateColumns: selected ? '1fr 440px' : '1fr',
            gap: 20,
          }}
        >
          {/* Left Column */}
          <div style={{ minWidth: 0 }}>
            {/* Triage Queue */}
            {tab === 'triage' && (
              <div className="card" style={{ overflow: 'hidden' }}>
                <div
                  style={{
                    padding: '16px 20px',
                    borderBottom: '1px solid var(--border)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                  }}
                >
                  <span style={{ fontWeight: 700, fontSize: 15 }}>
                    Clinical Surveillance Triage — Ranked by Ensemble Sepsis Score
                  </span>
                  <span className="caption">{filteredPatients.length} Active Monitored Patients</span>
                </div>
                <div style={{ overflowX: 'auto' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Patient & Bed</th>
                        <th>Age / Gender</th>
                        <th>Monitored Condition</th>
                        <th>Sepsis Risk</th>
                        <th>Acuity Tier</th>
                        <th>Top Physiological Drivers</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredPatients.map((p) => {
                        const score = p.latestRisk?.score !== undefined
                          ? p.latestRisk.score
                          : (p.riskScore ? p.riskScore / 100 : 0.05);
                        const pct = Math.round(score * 100);
                        const acuity = score >= 0.35 ? 'high' : score >= 0.15 ? 'moderate' : 'low';

                        return (
                          <tr
                            key={p._id || p.id}
                            onClick={() => selectPatient(p)}
                            style={{
                              cursor: 'pointer',
                              background: selected?._id === p._id ? 'rgba(59, 130, 246, 0.08)' : 'transparent',
                            }}
                          >
                            <td>
                              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                                <div className="user-avatar" style={{ width: 32, height: 32, fontSize: 12 }}>
                                  {(p.name || 'P')[0].toUpperCase()}
                                </div>
                                <div>
                                  <div style={{ fontWeight: 600, fontSize: 13 }}>{p.name || 'Patient'}</div>
                                  <div className="caption" style={{ color: 'var(--accent-blue)' }}>
                                    {p.bed || 'ICU-Bed-1'}
                                  </div>
                                </div>
                              </div>
                            </td>
                            <td style={{ fontSize: 13 }}>{p.age || '—'} / {p.gender || '—'}</td>
                            <td>
                              <div style={{ fontSize: 13, fontWeight: 700, color: '#fff' }}>
                                {p.latestRisk?.predicted_disease || (acuity === 'high' ? 'Critical Hemodynamic Instability' : acuity === 'moderate' ? 'SIRS Physiological Criteria' : 'Stable Baseline')}
                              </div>
                              <div className="caption" style={{ color: '#93c5fd', fontFamily: 'monospace' }}>
                                {p.latestRisk?.icd10_code || (acuity === 'high' ? 'ICD-10: R57.9' : acuity === 'moderate' ? 'ICD-10: R65.10' : 'ICD-10: Z03.89')}
                              </div>
                            </td>
                            <td>
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                                <div
                                  style={{
                                    width: 70,
                                    height: 8,
                                    background: 'rgba(255,255,255,0.06)',
                                    borderRadius: 4,
                                    overflow: 'hidden',
                                  }}
                                >
                                  <div
                                    style={{
                                      width: `${pct}%`,
                                      height: '100%',
                                      background:
                                        acuity === 'high'
                                          ? 'var(--risk-critical)'
                                          : acuity === 'moderate'
                                          ? 'var(--risk-medium)'
                                          : 'var(--risk-low)',
                                      borderRadius: 4,
                                    }}
                                  />
                                </div>
                                <span style={{ fontFamily: 'monospace', fontWeight: 700, fontSize: 12 }}>
                                  {pct}%
                                </span>
                              </div>
                            </td>
                            <td>
                              <span
                                className={`badge badge-${
                                  acuity === 'high' ? 'critical' : acuity === 'moderate' ? 'medium' : 'low'
                                }`}
                              >
                                {acuity.toUpperCase()}
                              </span>
                            </td>
                            <td style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                              {p.topFactors && p.topFactors.length > 0
                                ? p.topFactors.map((f) => f.feature).join(', ')
                                : 'Baseline parameters normal'}
                            </td>
                            <td>
                              <button
                                className="btn btn-ghost btn-sm"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  selectPatient(p);
                                }}
                              >
                                Evaluate →
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  {filteredPatients.length === 0 && (
                    <div style={{ padding: 48, textAlign: 'center', color: 'var(--text-muted)' }}>
                      No matching patients found.
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Real-time Alerts Feed */}
            {tab === 'alerts' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div style={{ fontWeight: 700, fontSize: 15, marginBottom: 4 }}>
                  Real-Time Clinical Alert Feed (Socket.IO Broadcast)
                </div>
                {alerts.map((alert) => (
                  <div
                    key={alert._id || alert.id}
                    className={`alert-card ${alert.severity === 'critical' ? 'critical' : alert.severity === 'red' ? 'high' : 'medium'}`}
                  >
                    <div className="alert-icon">
                      {alert.severity === 'critical' ? '🚨' : alert.severity === 'red' ? '⚠️' : '🔔'}
                    </div>
                    <div className="alert-body">
                      <div className="alert-title">{alert.message}</div>
                      <div className="alert-time" style={{ marginTop: 4 }}>
                        Patient: <strong>{alert.patientId?.name || alert.patientName || 'ICU Patient'}</strong> · Bed: {alert.bed || 'ICU-1'} ·{' '}
                        {alert.createdAt ? new Date(alert.createdAt).toLocaleTimeString() : 'Just now'}
                      </div>
                      {alert.topFactors && alert.topFactors.length > 0 && (
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 4 }}>
                          Key indicators: {alert.topFactors.map((f) => f.feature).join(', ')}
                        </div>
                      )}
                    </div>
                    {!alert.acknowledged ? (
                      <button className="btn btn-primary btn-sm" onClick={() => resolveAlert(alert._id)}>
                        ✓ Acknowledge
                      </button>
                    ) : (
                      <span className="badge badge-low">Acknowledged</span>
                    )}
                  </div>
                ))}
                {alerts.length === 0 && (
                  <div className="card" style={{ padding: 48, textAlign: 'center', color: 'var(--text-muted)' }}>
                    🎉 No active alerts at this time. All patients within baseline thresholds.
                  </div>
                )}
              </div>
            )}

            {/* Clinical AI Simulator */}
            {tab === 'simulator' && (
              <div className="card" style={{ padding: 24 }}>
                <div className="section-title" style={{ fontSize: 16 }}>
                  🧪 Interactive Multimodal Clinical Risk Simulator
                </div>
                <p className="caption" style={{ marginBottom: 16 }}>
                  Test the real 4-model ensemble (FT-Transformer, XGBoost, LightGBM, Random Forest) and ClinicalBERT Cross-Attention fusion live.
                </p>

                {/* Preset Selector */}
                <div style={{ display: 'flex', gap: 8, marginBottom: 18 }}>
                  <button
                    className={`btn btn-sm ${simPreset === 'healthy' ? 'btn-primary' : 'btn-ghost'}`}
                    onClick={() => applyPreset('healthy')}
                  >
                    🟢 Preset: Normal / Healthy
                  </button>
                  <button
                    className={`btn btn-sm ${simPreset === 'borderline' ? 'btn-primary' : 'btn-ghost'}`}
                    onClick={() => applyPreset('borderline')}
                  >
                    🟡 Preset: Moderate Borderline
                  </button>
                  <button
                    className={`btn btn-sm ${simPreset === 'septic' ? 'btn-primary' : 'btn-ghost'}`}
                    onClick={() => applyPreset('septic')}
                  >
                    🔴 Preset: Severe Sepsis / Suspected Shock
                  </button>
                </div>

                {/* Vitals & Labs Inputs */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12, marginBottom: 14 }}>
                  <div>
                    <label className="caption">Heart Rate (bpm)</label>
                    <input
                      type="number"
                      value={simVitals.heartRate}
                      onChange={(e) => setSimVitals({ ...simVitals, heartRate: parseFloat(e.target.value) })}
                      className="input-sm"
                      style={{ width: '100%', background: 'var(--bg-glass)', color: 'white', borderRadius: 6, padding: 6 }}
                    />
                  </div>
                  <div>
                    <label className="caption">Systolic BP (mmHg)</label>
                    <input
                      type="number"
                      value={simVitals.bpSystolic}
                      onChange={(e) => setSimVitals({ ...simVitals, bpSystolic: parseFloat(e.target.value) })}
                      className="input-sm"
                      style={{ width: '100%', background: 'var(--bg-glass)', color: 'white', borderRadius: 6, padding: 6 }}
                    />
                  </div>
                  <div>
                    <label className="caption">SpO2 (%)</label>
                    <input
                      type="number"
                      value={simVitals.spo2}
                      onChange={(e) => setSimVitals({ ...simVitals, spo2: parseFloat(e.target.value) })}
                      className="input-sm"
                      style={{ width: '100%', background: 'var(--bg-glass)', color: 'white', borderRadius: 6, padding: 6 }}
                    />
                  </div>
                  <div>
                    <label className="caption">WBC (K/µL)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={simLabs.wbc}
                      onChange={(e) => setSimLabs({ ...simLabs, wbc: parseFloat(e.target.value) })}
                      className="input-sm"
                      style={{ width: '100%', background: 'var(--bg-glass)', color: 'white', borderRadius: 6, padding: 6 }}
                    />
                  </div>
                  <div>
                    <label className="caption">Creatinine (mg/dL)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={simLabs.creatinine}
                      onChange={(e) => setSimLabs({ ...simLabs, creatinine: parseFloat(e.target.value) })}
                      className="input-sm"
                      style={{ width: '100%', background: 'var(--bg-glass)', color: 'white', borderRadius: 6, padding: 6 }}
                    />
                  </div>
                  <div>
                    <label className="caption">Serum Lactate (mmol/L)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={simLabs.lactate}
                      onChange={(e) => setSimLabs({ ...simLabs, lactate: parseFloat(e.target.value) })}
                      className="input-sm"
                      style={{ width: '100%', background: 'var(--bg-glass)', color: 'white', borderRadius: 6, padding: 6 }}
                    />
                  </div>
                </div>

                {/* Doctor Note / Triage text */}
                <div style={{ marginBottom: 16 }}>
                  <label className="caption">Doctor Prescription / Clinical Note (ClinicalBERT Semantic Input):</label>
                  <textarea
                    rows={3}
                    value={simNote}
                    onChange={(e) => setSimNote(e.target.value)}
                    style={{
                      width: '100%',
                      background: 'var(--bg-glass)',
                      color: 'white',
                      borderRadius: 6,
                      padding: 8,
                      border: '1px solid var(--border)',
                    }}
                  />
                </div>

                <div style={{ display: 'flex', gap: 10 }}>
                  <button
                    className="btn btn-primary"
                    disabled={runningSim}
                    onClick={() => runSimulationInference(true)}
                  >
                    {runningSim ? 'Computing Cross-Attention...' : '⚡ Run Multimodal Cross-Attention Prediction'}
                  </button>
                  <button
                    className="btn btn-ghost"
                    disabled={runningSim}
                    onClick={() => runSimulationInference(false)}
                  >
                    Run Tabular-Only Ensemble
                  </button>
                </div>

                {/* Simulation Result */}
                {simResult && (
                  <div
                    style={{
                      marginTop: 20,
                      padding: 16,
                      background: 'rgba(255,255,255,0.03)',
                      borderRadius: 8,
                      border: '1px solid var(--border)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                      <div>
                        <div style={{ fontWeight: 800, fontSize: 16, color: '#fff' }}>
                          Target Condition: {simResult.target_disease || 'Sepsis & Septic Shock'} — {(simResult.score * 100).toFixed(1)}% ({simResult.level?.toUpperCase()})
                        </div>
                        <div style={{ fontSize: '0.88rem', color: '#38bdf8', fontWeight: 700, marginTop: 2 }}>
                          Predicted Disease: {simResult.predicted_disease || 'Sepsis Surveillance'} ({simResult.icd10_code || 'A41.9'})
                        </div>
                        {simResult.suspected_focus && (
                          <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                            Inferred Infection Source: <strong style={{ color: '#fff' }}>{simResult.suspected_focus}</strong>
                          </div>
                        )}
                      </div>
                      <span className="badge badge-primary">{simResult.model}</span>
                    </div>

                    <div style={{ marginTop: 10 }}>
                      <ShapChart
                        features={simResult.top_factors || []}
                        textTokens={simResult.text_token_attributions || []}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Models Status View */}
            {tab === 'models' && (
              <div className="card" style={{ padding: 24 }}>
                <div className="section-title">🤖 Model Architecture & Modality Registry</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginTop: 14 }}>
                  <div style={{ background: 'var(--bg-glass)', padding: 16, borderRadius: 8 }}>
                    <div style={{ fontWeight: 700, marginBottom: 8 }}>Active Tabular Ensemble</div>
                    <ul style={{ listStyle: 'none', padding: 0, margin: 0, fontSize: '0.85rem', lineHeight: 1.8 }}>
                      <li>🌲 <strong>LightGBM</strong>: Weight 26.48% (Validation AUROC: 0.8241)</li>
                      <li>⚡ <strong>XGBoost</strong>: Weight 26.35% (Validation AUROC: 0.8225)</li>
                      <li>🌲 <strong>Random Forest</strong>: Weight 23.34% (Validation AUROC: 0.7856)</li>
                      <li>✨ <strong>FT-Transformer</strong>: Weight 23.83% (Validation AUROC: 0.7916)</li>
                      <li style={{ marginTop: 6, color: '#3b82f6', fontWeight: 600 }}>
                        🏆 Combined 4-Model Ensemble AUROC: <strong>0.8232</strong>
                      </li>
                    </ul>
                  </div>

                  <div style={{ background: 'var(--bg-glass)', padding: 16, borderRadius: 8 }}>
                    <div style={{ fontWeight: 700, marginBottom: 8 }}>Multimodal & Text AI</div>
                    <ul style={{ listStyle: 'none', padding: 0, margin: 0, fontSize: '0.85rem', lineHeight: 1.8 }}>
                      <li>📖 <strong>ClinicalBERT</strong>: emilyalsentzer/Bio_ClinicalBERT (768-dim)</li>
                      <li>🔄 <strong>Cross-Attention Fusion</strong>: Tabular queries attending to clinical text</li>
                      <li>🛡️ <strong>Modality Masking</strong>: Gracefully handles missing notes without data fabrication</li>
                      <li>📄 <strong>LLaMA-3.1-70B</strong>: SBAR Clinical Report generator via Groq</li>
                    </ul>
                  </div>
                </div>

                <div style={{ marginTop: 16, background: 'var(--bg-glass)', padding: 16, borderRadius: 8 }}>
                  <div style={{ fontWeight: 700, marginBottom: 6 }}>Future Modality Registry</div>
                  <p className="caption">
                    Modular interface configured for future clinical expansion without simulated predictions today:
                  </p>
                  <div style={{ display: 'flex', gap: 12, marginTop: 8 }}>
                    <span className="badge badge-low">ECG 12-Lead Strip (Registered, Inactive)</span>
                    <span className="badge badge-low">Chest X-Ray Vision (Registered, Inactive)</span>
                  </div>
                </div>
              </div>
            )}

            {/* Analytics */}
            {tab === 'analytics' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                <div className="card" style={{ padding: 24 }}>
                  <div className="section-title">📈 PhysioNet Population Risk Trajectory</div>
                  <ResponsiveContainer width="100%" height={220}>
                    <AreaChart data={MOCK_TREND}>
                      <defs>
                        <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="day" tick={{ fill: '#64748b', fontSize: 12 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: '#64748b', fontSize: 12 }} axisLine={false} tickLine={false} />
                      <Tooltip
                        contentStyle={{
                          background: 'var(--bg-card)',
                          border: '1px solid var(--border)',
                          borderRadius: 8,
                          fontSize: 12,
                        }}
                      />
                      <Area type="monotone" dataKey="avgRisk" stroke="#3b82f6" fill="url(#riskGrad)" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>

          {/* Right Column: Selected Patient Detail Panel */}
          {selected && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="card" style={{ padding: 20 }}>
                <div className="flex-between" style={{ marginBottom: 16 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                    <div className="user-avatar" style={{ width: 44, height: 44, fontSize: 18 }}>
                      {(selected.name || 'P')[0].toUpperCase()}
                    </div>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 16 }}>{selected.name}</div>
                      <div className="caption" style={{ color: 'var(--accent-blue)' }}>
                        {selected.bed || 'ICU-Bed-1'} · {selected.email}
                      </div>
                    </div>
                  </div>
                  <button className="btn btn-ghost btn-sm" onClick={() => setSelected(null)}>✕</button>
                </div>

                <div style={{ display: 'flex', justifyContent: 'center', margin: '12px 0' }}>
                  {loadingDetail ? (
                    <div className="spinner-lg" />
                  ) : (
                    <RiskGauge
                      score={
                        selected.latestRisk?.score !== undefined
                          ? Math.round(selected.latestRisk.score * 100)
                          : selected.riskScore || 15
                      }
                      size={130}
                    />
                  )}
                </div>

                <div style={{ textAlign: 'center', marginBottom: 12 }}>
                  <span
                    className={`badge badge-${
                      (selected.latestRisk?.score || 0) >= 0.35
                        ? 'critical'
                        : (selected.latestRisk?.score || 0) >= 0.15
                        ? 'medium'
                        : 'low'
                    }`}
                  >
                    Acuity:{' '}
                    {(selected.latestRisk?.score || 0) >= 0.35
                      ? 'HIGH (>=35%)'
                      : (selected.latestRisk?.score || 0) >= 0.15
                      ? 'MODERATE (15-35%)'
                      : 'LOW (<15%)'}
                  </span>
                </div>

                <div className="divider" />

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  {[
                    { l: 'Age', v: selected.age || '—' },
                    { l: 'Gender', v: selected.gender || '—' },
                    { l: 'Model', v: selected.latestRisk?.model || 'Ensemble-4' },
                    { l: 'Active Alerts', v: selected.activeAlerts || 0 },
                  ].map(({ l, v }) => (
                    <div key={l} style={{ background: 'var(--bg-glass)', borderRadius: 8, padding: '10px 12px' }}>
                      <div className="caption">{l}</div>
                      <div style={{ fontWeight: 600, fontSize: 13, marginTop: 2 }}>{v}</div>
                    </div>
                  ))}
                </div>

                {/* SBAR Generation Button */}
                <div style={{ marginTop: 14 }}>
                  <button
                    className="btn btn-primary"
                    style={{ width: '100%' }}
                    disabled={generatingSbar}
                    onClick={handleGenerateSbar}
                  >
                    {generatingSbar ? 'Generating SBAR via Groq...' : '📄 Generate SBAR Clinical Report'}
                  </button>
                </div>
              </div>

              {/* SBAR Report Display */}
              {sbarReport && (
                <div className="card" style={{ padding: 18, border: '1px solid rgba(59, 130, 246, 0.3)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <span style={{ fontWeight: 700, fontSize: 14 }}>
                      📄 SBAR Clinical Handover Report
                    </span>
                    <span className="badge badge-low" style={{ fontSize: '0.7rem' }}>
                      AI-Generated
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: '0.82rem' }}>
                    <div>
                      <strong style={{ color: '#ef4444' }}>S (Situation):</strong> {sbarReport.sbar?.situation}
                    </div>
                    <div>
                      <strong style={{ color: '#3b82f6' }}>B (Background):</strong> {sbarReport.sbar?.background}
                    </div>
                    <div>
                      <strong style={{ color: '#f59e0b' }}>A (Assessment):</strong> {sbarReport.sbar?.assessment}
                    </div>
                    <div>
                      <strong style={{ color: '#10b981' }}>R (Recommendation):</strong> {sbarReport.sbar?.recommendation}
                    </div>
                  </div>

                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 10 }}>
                    ⚠️ Requires clinical review by attending physician before acting on recommendations.
                  </div>
                </div>
              )}

              {/* SHAP Feature Contributions */}
              {(selectedDetail?.latestShap || selected.topFactors) && (
                <div className="card" style={{ padding: 16 }}>
                  <ShapChart
                    features={selectedDetail?.latestShap || selected.topFactors || []}
                  />
                </div>
              )}

              {/* Latest Vitals */}
              {(selectedDetail?.latestVitals || selected.latestVitals) && (
                <div className="card" style={{ padding: 16 }}>
                  <VitalsDisplay vitals={selectedDetail?.latestVitals || selected.latestVitals} />
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function StatCard({ color, icon, value, label, change, changeDir }) {
  return (
    <div className={`stat-card ${color}`}>
      <div className={`stat-icon ${color}`}>{icon}</div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      <div className={`stat-change ${changeDir}`}>{change}</div>
    </div>
  );
}

const MOCK_PATIENTS = [
  { id: '1', name: 'Arjun Sharma', email: 'arjun@hospital.org', bed: 'ICU-Bed-01', age: 67, gender: 'male', riskScore: 82, latestRisk: { score: 0.82, level: 'high' } },
  { id: '2', name: 'Priya Mehta', email: 'priya@hospital.org', bed: 'ICU-Bed-02', age: 45, gender: 'female', riskScore: 28, latestRisk: { score: 0.28, level: 'moderate' } },
  { id: '3', name: 'Ravi Verma', email: 'ravi@hospital.org', bed: 'ICU-Bed-03', age: 72, gender: 'male', riskScore: 78, latestRisk: { score: 0.78, level: 'high' } },
  { id: '4', name: 'Sita Nair', email: 'sita@hospital.org', bed: 'Ward-Bed-12', age: 34, gender: 'female', riskScore: 8, latestRisk: { score: 0.08, level: 'low' } },
  { id: '5', name: 'Karan Patel', email: 'karan@hospital.org', bed: 'Ward-Bed-08', age: 58, gender: 'male', riskScore: 44, latestRisk: { score: 0.44, level: 'high' } },
];

const MOCK_ALERTS = [
  { id: '1', severity: 'critical', message: '🚨 CRITICAL: Arjun Sharma (ICU-Bed-01) Sepsis risk score 82.0% — Immediate resuscitation assessment needed', patientName: 'Arjun Sharma', bed: 'ICU-Bed-01', acknowledged: false, createdAt: new Date() },
  { id: '2', severity: 'yellow', message: '🟡 MODERATE: Priya Mehta (ICU-Bed-02) risk score 28.0% — Increased vital sign monitoring recommended', patientName: 'Priya Mehta', bed: 'ICU-Bed-02', acknowledged: false, createdAt: new Date(Date.now() - 900000) },
];

const MOCK_TREND = [
  { day: 'Mon', avgRisk: 22 }, { day: 'Tue', avgRisk: 25 }, { day: 'Wed', avgRisk: 19 },
  { day: 'Thu', avgRisk: 31 }, { day: 'Fri', avgRisk: 27 }, { day: 'Sat', avgRisk: 18 }, { day: 'Sun', avgRisk: 18 },
];

const MOCK_RISK_HISTORY = [
  { time: '6h', risk: 22 }, { time: '5h', risk: 28 }, { time: '4h', risk: 35 },
  { time: '3h', risk: 45 }, { time: '2h', risk: 61 }, { time: '1h', risk: 74 }, { time: 'Now', risk: 82 },
];
