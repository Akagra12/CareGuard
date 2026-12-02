import React, { useState, useEffect, useRef } from 'react';
import { Link, useLocation } from 'react-router-dom';
import HeaderNav from '../components/HeaderNav';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileSpreadsheet,
  FileText,
  History,
  Info,
  ListChecks,
  Printer,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Upload,
  User,
  X
} from 'lucide-react';
import api from '../services/api';
import {
  parseExcelOrCsv,
  extractVitalsFromRow,
  extractLabsFromRow,
  parseJsonFile,
  parseTextFile,
} from '../utils/fileParsers';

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

export default function RiskAssessmentDemo() {
  // Section A: Patient Information
  const [patientId, setPatientId] = useState('PT-1042');
  const [age, setAge] = useState(68);
  const [gender, setGender] = useState('male');

  // Section B: Patient Medical Details (9 core features)
  const [heartRate, setHeartRate] = useState('');
  const [bpSystolic, setBpSystolic] = useState('');
  const [bpDiastolic, setBpDiastolic] = useState('');
  const [spo2, setSpo2] = useState('');
  const [tempValue, setTempValue] = useState('');
  const [tempUnit, setTempUnit] = useState('F'); // 'F' | 'C'
  const [respiratoryRate, setRespiratoryRate] = useState('');
  const [wbc, setWbc] = useState('');
  const [creatinine, setCreatinine] = useState('');
  const [lactate, setLactate] = useState('');

  // Optional extended labs
  const [showExtendedLabs, setShowExtendedLabs] = useState(false);
  const [platelets, setPlatelets] = useState('');
  const [bun, setBun] = useState('');
  const [glucose, setGlucose] = useState('');
  const [totalBilirubin, setTotalBilirubin] = useState('');

  // Section C: Clinical Notes
  const [clinicalText, setClinicalText] = useState('');
  const [isSyntheticNote, setIsSyntheticNote] = useState(false);

  // Upload feedback messages
  const [vitalsUploadMsg, setVitalsUploadMsg] = useState('');
  const [notesUploadMsg, setNotesUploadMsg] = useState('');

  // Execution state
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState('');
  const [errors, setErrors] = useState({});
  const [apiError, setApiError] = useState('');
  const [activePreset, setActivePreset] = useState(null);

  // Results state
  const [result, setResult] = useState(null);
  const [savedConsultationId, setSavedConsultationId] = useState(null);
  const [assessmentTimestamp, setAssessmentTimestamp] = useState(null);
  const [showPrecautions, setShowPrecautions] = useState(false);

  const resultsRef = useRef(null);
  const location = useLocation();

  // Handle preloading patient data from Assessment History
  useEffect(() => {
    if (location.state?.preload) {
      const p = location.state.preload;
      if (p.patientId) setPatientId(p.patientId);
      if (p.age !== undefined) setAge(p.age);
      if (p.gender !== undefined) setGender(p.gender);
      if (p.vitals) {
        if (p.vitals.hr) setHeartRate(p.vitals.hr);
        if (p.vitals.sbp) setBpSystolic(p.vitals.sbp);
        if (p.vitals.dbp) setBpDiastolic(p.vitals.dbp);
        if (p.vitals.spo2) setSpo2(p.vitals.spo2);
        if (p.vitals.temp) {
          setTempValue(p.vitals.temp);
          setTempUnit(p.vitals.temp > 45 ? 'F' : 'C');
        }
        if (p.vitals.resp) setRespiratoryRate(p.vitals.resp);
      }
      if (p.labs) {
        if (p.labs.wbc) setWbc(p.labs.wbc);
        if (p.labs.creatinine) setCreatinine(p.labs.creatinine);
        if (p.labs.lactate) setLactate(p.labs.lactate);
        if (p.labs.platelets) { setPlatelets(p.labs.platelets); setShowExtendedLabs(true); }
        if (p.labs.bun) { setBun(p.labs.bun); setShowExtendedLabs(true); }
        if (p.labs.glucose) { setGlucose(p.labs.glucose); setShowExtendedLabs(true); }
      }
      if (p.clinicalText) {
        setClinicalText(p.clinicalText);
        setIsSyntheticNote(!!p.isSyntheticNote);
      }
      setErrors({});
      setApiError('');
    }
  }, [location.state]);

  // Auto-calculated Mean Arterial Pressure (MAP)
  const calculatedMap = (Number(bpSystolic) && Number(bpDiastolic))
    ? Math.round((Number(bpSystolic) + 2 * Number(bpDiastolic)) / 3)
    : null;

  // -------------------------------------------------------------------------
  // CLINICAL DEMONSTRATION PRESETS
  // -------------------------------------------------------------------------
  const loadPreset = (presetType) => {
    setErrors({});
    setApiError('');
    setVitalsUploadMsg('');
    setNotesUploadMsg('');
    setActivePreset(presetType);

    if (presetType === 'healthy') {
      setPatientId('PT-HEALTHY-01');
      setAge(34);
      setGender('female');
      setHeartRate(72);
      setBpSystolic(118);
      setBpDiastolic(76);
      setSpo2(99);
      setTempValue(98.6);
      setTempUnit('F');
      setRespiratoryRate(14);
      setWbc(6.4);
      setCreatinine(0.85);
      setLactate(1.1);
      setPlatelets(245);
      setBun(12);
      setGlucose(92);
      setTotalBilirubin(0.6);
      setClinicalText('Patient alert and oriented. Denies fever, no cough, no urinary symptoms. Physical examination unremarkable.');
      setIsSyntheticNote(true);
    } else if (presetType === 'moderate') {
      setPatientId('PT-MODERATE-02');
      setAge(58);
      setGender('male');
      setHeartRate(96);
      setBpSystolic(114);
      setBpDiastolic(72);
      setSpo2(96);
      setTempValue(100.6);
      setTempUnit('F');
      setRespiratoryRate(20);
      setWbc(12.2);
      setCreatinine(1.15);
      setLactate(1.3);
      setPlatelets(180);
      setBun(20);
      setGlucose(120);
      setTotalBilirubin(0.9);
      setClinicalText('Patient presents with fever, cough and mild shortness of breath over past 24 hours. Decreased oral intake.');
      setIsSyntheticNote(true);
    } else if (presetType === 'critical') {
      setPatientId('PT-CRITICAL-03');
      setAge(75);
      setGender('male');
      setHeartRate(126);
      setBpSystolic(82);
      setBpDiastolic(48);
      setSpo2(89);
      setTempValue(102.8);
      setTempUnit('F');
      setRespiratoryRate(28);
      setWbc(22.0);
      setCreatinine(2.8);
      setLactate(4.2);
      setPlatelets(85);
      setBun(42);
      setGlucose(195);
      setTotalBilirubin(2.1);
      setClinicalText('Acutely ill patient with profound hypotension, lethargy, rapid breathing, and mottled extremities. Suspected acute circulatory collapse.');
      setIsSyntheticNote(true);
    }
  };

  const handleClearForm = () => {
    setPatientId('PT-' + Math.floor(1000 + Math.random() * 9000));
    setAge('');
    setGender('male');
    setHeartRate('');
    setBpSystolic('');
    setBpDiastolic('');
    setSpo2('');
    setTempValue('');
    setTempUnit('F');
    setRespiratoryRate('');
    setWbc('');
    setCreatinine('');
    setLactate('');
    setPlatelets('');
    setBun('');
    setGlucose('');
    setTotalBilirubin('');
    setClinicalText('');
    setIsSyntheticNote(false);
    setVitalsUploadMsg('');
    setNotesUploadMsg('');
    setErrors({});
    setApiError('');
    setResult(null);
    setSavedConsultationId(null);
    setActivePreset(null);
  };

  // -------------------------------------------------------------------------
  // FILE UPLOAD HANDLERS
  // -------------------------------------------------------------------------
  const handleMedicalFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setVitalsUploadMsg('');
    setErrors((prev) => ({ ...prev, medicalFile: null }));

    try {
      let rawData = {};
      if (file.name.endsWith('.json')) {
        rawData = await parseJsonFile(file);
      } else {
        rawData = await parseExcelOrCsv(file);
      }

      const vitalsParsed = extractVitalsFromRow(rawData);
      const vObj = vitalsParsed.vitals || vitalsParsed;
      const labsParsed = extractLabsFromRow(rawData);
      const lObj = labsParsed.labs || labsParsed;

      let populatedCount = 0;

      if (vObj.heartRate !== undefined) { setHeartRate(vObj.heartRate); populatedCount++; }
      if (vObj.bpSystolic !== undefined) { setBpSystolic(vObj.bpSystolic); populatedCount++; }
      if (vObj.bpDiastolic !== undefined) { setBpDiastolic(vObj.bpDiastolic); populatedCount++; }
      if (vObj.spo2 !== undefined) { setSpo2(vObj.spo2); populatedCount++; }
      if (vObj.temperature !== undefined) {
        setTempValue(vObj.temperature);
        setTempUnit(vObj.temperature > 50 ? 'F' : 'C');
        populatedCount++;
      }
      if (vObj.respiratoryRate !== undefined) { setRespiratoryRate(vObj.respiratoryRate); populatedCount++; }

      if (lObj.wbc !== undefined) { setWbc(lObj.wbc); populatedCount++; }
      if (lObj.creatinine !== undefined) { setCreatinine(lObj.creatinine); populatedCount++; }
      if (lObj.lactate !== undefined) { setLactate(lObj.lactate); populatedCount++; }
      if (lObj.platelets !== undefined) { setPlatelets(lObj.platelets); setShowExtendedLabs(true); }
      if (lObj.bun !== undefined) { setBun(lObj.bun); setShowExtendedLabs(true); }
      if (lObj.glucose !== undefined) { setGlucose(lObj.glucose); setShowExtendedLabs(true); }

      if (vitalsParsed.age !== undefined && !isNaN(Number(vitalsParsed.age))) setAge(Number(vitalsParsed.age));
      if (vitalsParsed.gender !== undefined) {
        const gStr = String(vitalsParsed.gender).toLowerCase();
        if (gStr.includes('f') || gStr === '0') setGender('female');
        else if (gStr.includes('m') || gStr === '1') setGender('male');
      }
      if (vitalsParsed.patientId) setPatientId(String(vitalsParsed.patientId));

      if (populatedCount === 0) {
        throw new Error('No recognized vitals or lab columns found in spreadsheet.');
      }

      setVitalsUploadMsg(`Successfully loaded ${populatedCount} measurements from ${file.name}`);
    } catch (err) {
      setErrors((prev) => ({ ...prev, medicalFile: err.message }));
    }
  };

  const handleNotesFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setNotesUploadMsg('');
    setErrors((prev) => ({ ...prev, notesFile: null }));

    try {
      let text = '';
      if (file.name.endsWith('.json')) {
        const json = await parseJsonFile(file);
        text = json.clinicalText || json.notes || json.text || JSON.stringify(json);
      } else {
        text = await parseTextFile(file);
      }

      setClinicalText(text.trim());
      setIsSyntheticNote(false);
      setNotesUploadMsg(`Loaded notes from: ${file.name}`);
    } catch (err) {
      setErrors((prev) => ({ ...prev, notesFile: err.message }));
    }
  };

  // -------------------------------------------------------------------------
  // VALIDATION
  // -------------------------------------------------------------------------
  const validateInputs = () => {
    const errs = {};

    if (!patientId || !patientId.trim()) errs.patientId = 'Patient ID is required.';
    const ageNum = Number(age);
    if (!age || isNaN(ageNum) || ageNum < 1 || ageNum > 120) {
      errs.age = 'Enter a valid age (1 - 120).';
    }

    const hrNum = Number(heartRate);
    if (!heartRate || isNaN(hrNum) || hrNum < 30 || hrNum > 250) {
      errs.heartRate = 'Valid HR required (30 - 250 bpm).';
    }

    const sbpNum = Number(bpSystolic);
    if (!bpSystolic || isNaN(sbpNum) || sbpNum < 40 || sbpNum > 260) {
      errs.bpSystolic = 'Valid SBP required (40 - 260 mmHg).';
    }

    const dbpNum = Number(bpDiastolic);
    if (!bpDiastolic || isNaN(dbpNum) || dbpNum < 20 || dbpNum > 180) {
      errs.bpDiastolic = 'Valid DBP required (20 - 180 mmHg).';
    }

    const spo2Num = Number(spo2);
    if (!spo2 || isNaN(spo2Num) || spo2Num < 50 || spo2Num > 100) {
      errs.spo2 = 'Valid SpO₂ required (50 - 100%).';
    }

    const tempNum = Number(tempValue);
    if (!tempValue || isNaN(tempNum)) {
      errs.tempValue = 'Temperature is required.';
    } else {
      if (tempUnit === 'F' && (tempNum < 85 || tempNum > 115)) {
        errs.tempValue = 'Temp in °F should be 85 - 115°F.';
      } else if (tempUnit === 'C' && (tempNum < 29 || tempNum > 45)) {
        errs.tempValue = 'Temp in °C should be 29 - 45°C.';
      }
    }

    const rrNum = Number(respiratoryRate);
    if (!respiratoryRate || isNaN(rrNum) || rrNum < 4 || rrNum > 60) {
      errs.respiratoryRate = 'Valid RR required (4 - 60 /min).';
    }

    const wbcNum = Number(wbc);
    if (!wbc || isNaN(wbcNum) || wbcNum <= 0) {
      errs.wbc = 'Valid WBC count required (> 0).';
    }

    const creatNum = Number(creatinine);
    if (!creatinine || isNaN(creatNum) || creatNum <= 0) {
      errs.creatinine = 'Valid Creatinine required (> 0).';
    }

    const lacNum = Number(lactate);
    if (!lactate || isNaN(lacNum) || lacNum <= 0) {
      errs.lactate = 'Valid Lactate required (> 0).';
    }

    setErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const getNormalizedTempCelsius = () => {
    const val = Number(tempValue);
    if (isNaN(val)) return 37.0;
    if (tempUnit === 'F') {
      return Number(((val - 32) * 5 / 9).toFixed(2));
    }
    return val;
  };

  // -------------------------------------------------------------------------
  // PREDICT PATIENT RISK (CORE ACTION)
  // -------------------------------------------------------------------------
  const handlePredictPatientRisk = async () => {
    setApiError('');
    if (!validateInputs()) {
      return;
    }

    setResult(null);
    setSavedConsultationId(null);
    setLoading(true);
    setLoadingStep('Evaluating patient measurements through multimodal neural architecture...');

    const tempC = getNormalizedTempCelsius();
    const tempF = tempUnit === 'F' ? Number(tempValue) : Number(((tempC * 9 / 5) + 32).toFixed(1));

    const payload = {
      patientId: patientId.trim(),
      age: Number(age),
      gender: gender === 'female' ? 0 : 1,
      vitals: {
        heartRate: Number(heartRate),
        bpSystolic: Number(bpSystolic),
        bpDiastolic: Number(bpDiastolic),
        ...(calculatedMap ? { map: calculatedMap } : {}),
        spo2: Number(spo2),
        temperature: tempF,
        respiratoryRate: Number(respiratoryRate),
      },
      labs: {
        wbc: Number(wbc),
        creatinine: Number(creatinine),
        lactate: Number(lactate),
        ...(platelets ? { platelets: Number(platelets) } : {}),
        ...(bun ? { bun: Number(bun) } : {}),
        ...(glucose ? { glucose: Number(glucose) } : {}),
        ...(totalBilirubin ? { total_bilirubin: Number(totalBilirubin) } : {}),
      },
      clinical_text: (clinicalText || '').trim(),
    };

    try {
      const res = await api.post('/dashboard/predict/multimodal', payload);
      const prediction = res.data?.prediction;

      if (!prediction) {
        throw new Error('Prediction service returned an empty or invalid response.');
      }

      setResult(prediction);
      setSavedConsultationId(res.data?.consultationId || null);
      setAssessmentTimestamp(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) + ', ' + new Date().toLocaleDateString());

      // Scroll to results
      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: 'smooth' });
      }, 100);
    } catch (err) {
      console.error('[CareGuard] Prediction error:', err);
      const msg = err.response?.data?.error || err.response?.data?.message || err.message || 'AI Prediction service unavailable.';
      setApiError(msg);
    } finally {
      setLoading(false);
      setLoadingStep('');
    }
  };

  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg-base, #0b1120)', color: 'var(--text-primary, #f8fafc)', paddingBottom: 60 }}>
      <HeaderNav />

      <main style={{ maxWidth: 960, margin: '24px auto', padding: '0 20px' }}>
        {/* Page Title & Preset Bar */}
        <div style={{ marginBottom: 24, display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 16 }}>
          <div>
            <h1 style={{ fontSize: '1.85rem', fontWeight: 800, margin: '0 0 6px 0', color: '#ffffff', letterSpacing: '-0.02em' }}>
              Patient Risk Assessment
            </h1>
            <p style={{ fontSize: '0.92rem', color: '#94a3b8', margin: 0 }}>
              Enter patient measurements or load clinical records to predict sepsis risk and suspected conditions.
            </p>
          </div>

          {/* Quick Demo Presets */}
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.8rem', color: '#64748b', fontWeight: 600 }}>Demo Presets:</span>
            <button
              onClick={() => loadPreset('healthy')}
              style={{
                padding: '6px 12px',
                borderRadius: 8,
                background: activePreset === 'healthy' ? 'rgba(34, 197, 94, 0.25)' : 'rgba(34, 197, 94, 0.1)',
                border: '1px solid rgba(34, 197, 94, 0.35)',
                color: '#4ade80',
                fontSize: '0.82rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              🟢 Healthy
            </button>
            <button
              onClick={() => loadPreset('moderate')}
              style={{
                padding: '6px 12px',
                borderRadius: 8,
                background: activePreset === 'moderate' ? 'rgba(234, 179, 8, 0.25)' : 'rgba(234, 179, 8, 0.1)',
                border: '1px solid rgba(234, 179, 8, 0.35)',
                color: '#facc15',
                fontSize: '0.82rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              🟡 Moderate Sepsis
            </button>
            <button
              onClick={() => loadPreset('critical')}
              style={{
                padding: '6px 12px',
                borderRadius: 8,
                background: activePreset === 'critical' ? 'rgba(239, 68, 68, 0.25)' : 'rgba(239, 68, 68, 0.1)',
                border: '1px solid rgba(239, 68, 68, 0.35)',
                color: '#f87171',
                fontSize: '0.82rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              🔴 Critical Shock
            </button>
            <button
              onClick={handleClearForm}
              title="Clear form"
              style={{
                padding: '6px 10px',
                borderRadius: 8,
                background: 'rgba(255, 255, 255, 0.05)',
                border: '1px solid rgba(255, 255, 255, 0.12)',
                color: '#cbd5e1',
                fontSize: '0.82rem',
                cursor: 'pointer',
              }}
            >
              Clear
            </button>
          </div>
        </div>

        {/* Global Error Notice if any */}
        {apiError && (
          <div
            style={{
              padding: '14px 18px',
              borderRadius: 10,
              background: 'rgba(239, 68, 68, 0.12)',
              border: '1px solid rgba(239, 68, 68, 0.4)',
              color: '#fca5a5',
              fontSize: '0.9rem',
              marginBottom: 20,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 12,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <AlertTriangle size={18} color="#ef4444" />
              <span>{apiError}</span>
            </div>
            <button
              onClick={handlePredictPatientRisk}
              style={{
                padding: '5px 12px',
                borderRadius: 6,
                background: '#ef4444',
                color: '#fff',
                border: 'none',
                fontSize: '0.8rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              Retry Prediction
            </button>
          </div>
        )}

        {/* ================================================================= */}
        {/* SECTION A: PATIENT INFORMATION */}
        {/* ================================================================= */}
        <section style={cardStyle}>
          <div style={sectionHeaderStyle}>
            <div style={badgeIconStyle('#3b82f6')}><User size={18} color="#60a5fa" /></div>
            <div>
              <h2 style={{ fontSize: '1.05rem', fontWeight: 700, margin: 0, color: '#ffffff' }}>
                Section A: Patient Information
              </h2>
              <p style={{ fontSize: '0.8rem', color: '#94a3b8', margin: '2px 0 0 0' }}>
                Basic demographic identifiers for this evaluation encounter.
              </p>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 16 }}>
            <div>
              <label style={labelStyle}>Patient ID *</label>
              <input
                type="text"
                value={patientId}
                onChange={(e) => setPatientId(e.target.value)}
                placeholder="e.g. PT-1042"
                style={inputStyle(errors.patientId)}
              />
              {errors.patientId && <span style={errorTextStyle}>{errors.patientId}</span>}
            </div>

            <div>
              <label style={labelStyle}>Patient Age (years) *</label>
              <input
                type="number"
                value={age}
                onChange={(e) => setAge(e.target.value)}
                placeholder="e.g. 68"
                min="1"
                max="120"
                style={inputStyle(errors.age)}
              />
              {errors.age && <span style={errorTextStyle}>{errors.age}</span>}
            </div>

            <div>
              <label style={labelStyle}>Biological Sex *</label>
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  onClick={() => setGender('male')}
                  style={{
                    flex: 1,
                    padding: '9px 12px',
                    borderRadius: 8,
                    border: gender === 'male' ? '1px solid #3b82f6' : '1px solid rgba(255,255,255,0.12)',
                    background: gender === 'male' ? 'rgba(59, 130, 246, 0.2)' : 'rgba(255,255,255,0.03)',
                    color: gender === 'male' ? '#60a5fa' : '#94a3b8',
                    fontWeight: 600,
                    cursor: 'pointer',
                    fontSize: '0.88rem',
                  }}
                >
                  Male
                </button>
                <button
                  type="button"
                  onClick={() => setGender('female')}
                  style={{
                    flex: 1,
                    padding: '9px 12px',
                    borderRadius: 8,
                    border: gender === 'female' ? '1px solid #3b82f6' : '1px solid rgba(255,255,255,0.12)',
                    background: gender === 'female' ? 'rgba(59, 130, 246, 0.2)' : 'rgba(255,255,255,0.03)',
                    color: gender === 'female' ? '#60a5fa' : '#94a3b8',
                    fontWeight: 600,
                    cursor: 'pointer',
                    fontSize: '0.88rem',
                  }}
                >
                  Female
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* ================================================================= */}
        {/* SECTION B: PATIENT MEDICAL DETAILS */}
        {/* ================================================================= */}
        <section style={cardStyle}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 16 }}>
            <div style={sectionHeaderStyle}>
              <div style={badgeIconStyle('#10b981')}><Activity size={18} color="#34d399" /></div>
              <div>
                <h2 style={{ fontSize: '1.05rem', fontWeight: 700, margin: 0, color: '#ffffff' }}>
                  Section B: Patient Medical Details
                </h2>
                <p style={{ fontSize: '0.8rem', color: '#94a3b8', margin: '2px 0 0 0' }}>
                  Enter vital signs and core laboratory measurements manually or upload a medical record.
                </p>
              </div>
            </div>

            {/* File Upload Button for Medical Spreadsheet / JSON */}
            <div>
              <label
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '7px 14px',
                  borderRadius: 8,
                  background: 'rgba(59, 130, 246, 0.12)',
                  border: '1px solid rgba(59, 130, 246, 0.3)',
                  color: '#60a5fa',
                  fontSize: '0.82rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                }}
              >
                <Upload size={14} />
                Upload Records (CSV / Excel / JSON)
                <input
                  type="file"
                  accept=".csv, .xlsx, .xls, .json"
                  onChange={handleMedicalFileUpload}
                  style={{ display: 'none' }}
                />
              </label>
            </div>
          </div>

          {/* Upload Status message */}
          {vitalsUploadMsg && (
            <div style={{ padding: '8px 12px', borderRadius: 6, background: 'rgba(34, 197, 94, 0.12)', border: '1px solid rgba(34, 197, 94, 0.3)', color: '#4ade80', fontSize: '0.82rem', marginBottom: 16 }}>
              ✓ {vitalsUploadMsg}
            </div>
          )}
          {errors.medicalFile && (
            <div style={{ padding: '8px 12px', borderRadius: 6, background: 'rgba(239, 68, 68, 0.12)', border: '1px solid rgba(239, 68, 68, 0.3)', color: '#f87171', fontSize: '0.82rem', marginBottom: 16 }}>
              ⚠ {errors.medicalFile}
            </div>
          )}

          {/* 9 Core Medical Measurements Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 16 }}>
            {/* 1. Heart Rate */}
            <div>
              <label style={labelStyle}>Heart Rate (bpm) *</label>
              <input
                type="number"
                value={heartRate}
                onChange={(e) => setHeartRate(e.target.value)}
                placeholder="Normal: 60 - 100"
                style={inputStyle(errors.heartRate)}
              />
              {errors.heartRate && <span style={errorTextStyle}>{errors.heartRate}</span>}
            </div>

            {/* 2. Systolic BP */}
            <div>
              <label style={labelStyle}>Systolic Blood Pressure (mmHg) *</label>
              <input
                type="number"
                value={bpSystolic}
                onChange={(e) => setBpSystolic(e.target.value)}
                placeholder="Normal: 90 - 120"
                style={inputStyle(errors.bpSystolic)}
              />
              {errors.bpSystolic && <span style={errorTextStyle}>{errors.bpSystolic}</span>}
            </div>

            {/* 3. Diastolic BP + Live MAP */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <label style={labelStyle}>Diastolic BP (mmHg) *</label>
                {calculatedMap && (
                  <span style={{ fontSize: '0.74rem', color: calculatedMap < 65 ? '#f87171' : '#60a5fa', fontWeight: 600 }}>
                    MAP: {calculatedMap} mmHg
                  </span>
                )}
              </div>
              <input
                type="number"
                value={bpDiastolic}
                onChange={(e) => setBpDiastolic(e.target.value)}
                placeholder="Normal: 60 - 80"
                style={inputStyle(errors.bpDiastolic)}
              />
              {errors.bpDiastolic && <span style={errorTextStyle}>{errors.bpDiastolic}</span>}
            </div>

            {/* 4. Oxygen Saturation */}
            <div>
              <label style={labelStyle}>Oxygen Saturation (SpO₂ %) *</label>
              <input
                type="number"
                value={spo2}
                onChange={(e) => setSpo2(e.target.value)}
                placeholder="Normal: 95 - 100"
                style={inputStyle(errors.spo2)}
              />
              {errors.spo2 && <span style={errorTextStyle}>{errors.spo2}</span>}
            </div>

            {/* 5. Temperature with Unit Toggle */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <label style={labelStyle}>Body Temperature *</label>
                <div style={{ display: 'flex', gap: 2, background: 'rgba(255,255,255,0.06)', borderRadius: 4, padding: 2 }}>
                  <button
                    type="button"
                    onClick={() => {
                      if (tempUnit === 'C' && tempValue) {
                        setTempValue(Number(((Number(tempValue) * 9 / 5) + 32).toFixed(1)));
                      }
                      setTempUnit('F');
                    }}
                    style={{
                      border: 'none',
                      background: tempUnit === 'F' ? '#3b82f6' : 'transparent',
                      color: '#fff',
                      fontSize: '0.72rem',
                      fontWeight: 700,
                      padding: '2px 6px',
                      borderRadius: 3,
                      cursor: 'pointer',
                    }}
                  >
                    °F
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (tempUnit === 'F' && tempValue) {
                        setTempValue(Number(((Number(tempValue) - 32) * 5 / 9).toFixed(1)));
                      }
                      setTempUnit('C');
                    }}
                    style={{
                      border: 'none',
                      background: tempUnit === 'C' ? '#3b82f6' : 'transparent',
                      color: '#fff',
                      fontSize: '0.72rem',
                      fontWeight: 700,
                      padding: '2px 6px',
                      borderRadius: 3,
                      cursor: 'pointer',
                    }}
                  >
                    °C
                  </button>
                </div>
              </div>
              <input
                type="number"
                step="0.1"
                value={tempValue}
                onChange={(e) => setTempValue(e.target.value)}
                placeholder={tempUnit === 'F' ? 'Normal: 98.6 °F' : 'Normal: 37.0 °C'}
                style={inputStyle(errors.tempValue)}
              />
              {errors.tempValue && <span style={errorTextStyle}>{errors.tempValue}</span>}
            </div>

            {/* 6. Respiratory Rate */}
            <div>
              <label style={labelStyle}>Respiratory Rate (breaths/min) *</label>
              <input
                type="number"
                value={respiratoryRate}
                onChange={(e) => setRespiratoryRate(e.target.value)}
                placeholder="Normal: 12 - 20"
                style={inputStyle(errors.respiratoryRate)}
              />
              {errors.respiratoryRate && <span style={errorTextStyle}>{errors.respiratoryRate}</span>}
            </div>

            {/* 7. WBC */}
            <div>
              <label style={labelStyle}>White Blood Cells (WBC K/µL) *</label>
              <input
                type="number"
                step="0.1"
                value={wbc}
                onChange={(e) => setWbc(e.target.value)}
                placeholder="Normal: 4.0 - 11.0"
                style={inputStyle(errors.wbc)}
              />
              {errors.wbc && <span style={errorTextStyle}>{errors.wbc}</span>}
            </div>

            {/* 8. Serum Creatinine */}
            <div>
              <label style={labelStyle}>Serum Creatinine (mg/dL) *</label>
              <input
                type="number"
                step="0.1"
                value={creatinine}
                onChange={(e) => setCreatinine(e.target.value)}
                placeholder="Normal: 0.6 - 1.2"
                style={inputStyle(errors.creatinine)}
              />
              {errors.creatinine && <span style={errorTextStyle}>{errors.creatinine}</span>}
            </div>

            {/* 9. Blood Lactate */}
            <div>
              <label style={labelStyle}>Blood Lactate (mmol/L) *</label>
              <input
                type="number"
                step="0.1"
                value={lactate}
                onChange={(e) => setLactate(e.target.value)}
                placeholder="Normal: 0.5 - 2.0"
                style={inputStyle(errors.lactate)}
              />
              {errors.lactate && <span style={errorTextStyle}>{errors.lactate}</span>}
            </div>
          </div>

          {/* Optional Extended Labs Toggle */}
          <div style={{ marginTop: 14 }}>
            <button
              type="button"
              onClick={() => setShowExtendedLabs(!showExtendedLabs)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                background: 'none',
                border: 'none',
                color: '#60a5fa',
                fontSize: '0.82rem',
                fontWeight: 600,
                cursor: 'pointer',
                padding: '4px 0',
              }}
            >
              {showExtendedLabs ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
              {showExtendedLabs ? 'Hide Additional Clinical Labs' : 'Show Additional Clinical Labs (Platelets, BUN, Glucose, Bilirubin)'}
            </button>

            {showExtendedLabs && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 14, marginTop: 12, padding: 14, background: 'rgba(0,0,0,0.2)', borderRadius: 8, border: '1px solid rgba(255,255,255,0.05)' }}>
                <div>
                  <label style={labelStyle}>Platelets (K/µL)</label>
                  <input
                    type="number"
                    value={platelets}
                    onChange={(e) => setPlatelets(e.target.value)}
                    placeholder="e.g. 250"
                    style={inputStyle(false)}
                  />
                </div>
                <div>
                  <label style={labelStyle}>BUN (mg/dL)</label>
                  <input
                    type="number"
                    value={bun}
                    onChange={(e) => setBun(e.target.value)}
                    placeholder="e.g. 15"
                    style={inputStyle(false)}
                  />
                </div>
                <div>
                  <label style={labelStyle}>Blood Glucose (mg/dL)</label>
                  <input
                    type="number"
                    value={glucose}
                    onChange={(e) => setGlucose(e.target.value)}
                    placeholder="e.g. 100"
                    style={inputStyle(false)}
                  />
                </div>
                <div>
                  <label style={labelStyle}>Total Bilirubin (mg/dL)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={totalBilirubin}
                    onChange={(e) => setTotalBilirubin(e.target.value)}
                    placeholder="e.g. 0.8"
                    style={inputStyle(false)}
                  />
                </div>
              </div>
            )}
          </div>
        </section>

        {/* ================================================================= */}
        {/* SECTION C: CLINICAL NOTES */}
        {/* ================================================================= */}
        <section style={cardStyle}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
            <div style={sectionHeaderStyle}>
              <div style={badgeIconStyle('#8b5cf6')}><FileText size={18} color="#c084fc" /></div>
              <div>
                <h2 style={{ fontSize: '1.05rem', fontWeight: 700, margin: 0, color: '#ffffff' }}>
                  Section C: Clinical Notes
                </h2>
                <p style={{ fontSize: '0.8rem', color: '#94a3b8', margin: '2px 0 0 0' }}>
                  Enter symptoms, clinical observations, medical history, or nursing notes (optional).
                </p>
              </div>
            </div>

            {/* File Upload for Notes */}
            <div>
              <label
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '7px 14px',
                  borderRadius: 8,
                  background: 'rgba(139, 92, 246, 0.12)',
                  border: '1px solid rgba(139, 92, 246, 0.3)',
                  color: '#c084fc',
                  fontSize: '0.82rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                }}
              >
                <Upload size={14} />
                Upload Notes (.txt or .json)
                <input
                  type="file"
                  accept=".txt, .json"
                  onChange={handleNotesFileUpload}
                  style={{ display: 'none' }}
                />
              </label>
            </div>
          </div>

          {/* Upload Status message */}
          {notesUploadMsg && (
            <div style={{ padding: '8px 12px', borderRadius: 6, background: 'rgba(139, 92, 246, 0.12)', border: '1px solid rgba(139, 92, 246, 0.3)', color: '#c084fc', fontSize: '0.82rem', marginBottom: 12 }}>
              ✓ {notesUploadMsg}
            </div>
          )}

          <textarea
            value={clinicalText}
            onChange={(e) => {
              setClinicalText(e.target.value);
              setIsSyntheticNote(false);
            }}
            placeholder="e.g., Patient is lethargic, febrile with shivering, productive cough with greenish sputum, burning dysuria, and worsening shortness of breath over the past 24 hours..."
            rows={4}
            style={{
              width: '100%',
              padding: '12px 14px',
              borderRadius: 8,
              border: '1px solid rgba(255,255,255,0.12)',
              background: 'rgba(0,0,0,0.3)',
              color: '#ffffff',
              fontSize: '0.9rem',
              lineHeight: 1.5,
              resize: 'vertical',
              boxSizing: 'border-box',
              outline: 'none',
              fontFamily: 'inherit',
            }}
          />

          {/* Distinguish real user notes vs synthetic demo vignettes */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 8, fontSize: '0.78rem' }}>
            <span style={{ color: '#64748b' }}>
              {clinicalText.length > 0 ? `${clinicalText.length} characters` : 'No clinical notes provided'}
            </span>
            {clinicalText.length > 0 && isSyntheticNote && (
              <span style={{ color: '#f59e0b', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Info size={13} />
                Synthetic demonstration vignette (PhysioNet 2019 contains no raw EHR text)
              </span>
            )}
            {clinicalText.length > 0 && !isSyntheticNote && (
              <span style={{ color: '#34d399', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <CheckCircle2 size={13} />
                User-provided clinical narrative
              </span>
            )}
          </div>
        </section>

        {/* ================================================================= */}
        {/* ONE PRIMARY ACTION BUTTON */}
        {/* ================================================================= */}
        <div style={{ margin: '32px 0 40px 0', textAlign: 'center' }}>
          <button
            type="button"
            onClick={handlePredictPatientRisk}
            disabled={loading}
            style={{
              width: '100%',
              maxWidth: 420,
              padding: '16px 28px',
              borderRadius: 12,
              background: loading ? '#475569' : 'linear-gradient(135deg, #2563eb, #1d4ed8)',
              border: 'none',
              color: '#ffffff',
              fontSize: '1.08rem',
              fontWeight: 800,
              letterSpacing: '0.04em',
              textTransform: 'uppercase',
              cursor: loading ? 'not-allowed' : 'pointer',
              boxShadow: '0 8px 24px rgba(37, 99, 235, 0.4)',
              transition: 'all 0.2s ease',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 10,
            }}
          >
            {loading ? (
              <>
                <RefreshCw size={20} className="animate-spin" />
                <span>Evaluating Patient...</span>
              </>
            ) : (
              <>
                <Sparkles size={20} />
                <span>PREDICT PATIENT RISK</span>
              </>
            )}
          </button>

          {loading && loadingStep && (
            <div style={{ marginTop: 12, fontSize: '0.85rem', color: '#93c5fd' }}>
              {loadingStep}
            </div>
          )}
        </div>

        {/* ================================================================= */}
        {/* SECTION 4: SIMPLIFIED RESULTS DISPLAY */}
        {/* ================================================================= */}
        {result && (
          <div ref={resultsRef} style={{ animation: 'fadeIn 0.3s ease' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Stethoscope size={22} color="#60a5fa" />
                <h2 style={{ fontSize: '1.4rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                  Assessment Results
                </h2>
              </div>
              <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                <span style={{ fontSize: '0.82rem', color: '#64748b' }}>
                  Assessed: {assessmentTimestamp}
                </span>
                <button
                  onClick={() => window.print()}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                    padding: '6px 12px',
                    borderRadius: 6,
                    background: 'rgba(255,255,255,0.05)',
                    border: '1px solid rgba(255,255,255,0.12)',
                    color: '#cbd5e1',
                    fontSize: '0.8rem',
                    cursor: 'pointer',
                  }}
                >
                  <Printer size={14} />
                  Print
                </button>
              </div>
            </div>

            {/* A. Risk Assessment Card */}
            <div
              style={{
                borderRadius: 14,
                padding: 24,
                background:
                  result.level === 'high'
                    ? 'linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(15, 23, 42, 0.8))'
                    : result.level === 'moderate'
                    ? 'linear-gradient(135deg, rgba(234, 179, 8, 0.15), rgba(15, 23, 42, 0.8))'
                    : 'linear-gradient(135deg, rgba(34, 197, 94, 0.15), rgba(15, 23, 42, 0.8))',
                border: `1px solid ${
                  result.level === 'high' ? 'rgba(239, 68, 68, 0.45)' : result.level === 'moderate' ? 'rgba(234, 179, 8, 0.45)' : 'rgba(34, 197, 94, 0.45)'
                }`,
                marginBottom: 20,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 16 }}>
                <div>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
                    Predicted Risk Category
                  </div>
                  <div
                    style={{
                      fontSize: '2rem',
                      fontWeight: 900,
                      marginTop: 4,
                      color: result.level === 'high' ? '#f87171' : result.level === 'moderate' ? '#facc15' : '#4ade80',
                      display: 'flex',
                      alignItems: 'center',
                      gap: 12,
                      flexWrap: 'wrap',
                    }}
                  >
                    <span>
                      {result.level === 'high' ? 'HIGH RISK' : result.level === 'moderate' ? 'MODERATE RISK' : 'LOW RISK'}
                    </span>
                    <span
                      style={{
                        fontSize: '0.9rem',
                        padding: '4px 10px',
                        borderRadius: 9999,
                        background: 'rgba(0,0,0,0.3)',
                        border: '1px solid currentColor',
                        fontWeight: 700,
                      }}
                    >
                      {(result.score * 100).toFixed(1)}% Probability
                    </span>
                  </div>

                  {/* Independent Physiological Safety & Clinical Escalation Indicators */}
                  <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                    {/* Physiological Safety Status */}
                    {(() => {
                      const safetyStatus = result.physiological_safety_status || result.safety_alert?.level || 'NORMAL';
                      const isCrit = safetyStatus === 'CRITICAL';
                      const isWarn = safetyStatus === 'WARNING';
                      return (
                        <span
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: 5,
                            fontSize: '0.78rem',
                            fontWeight: 700,
                            padding: '3px 10px',
                            borderRadius: 6,
                            background: isCrit ? 'rgba(239, 68, 68, 0.2)' : isWarn ? 'rgba(234, 179, 8, 0.2)' : 'rgba(34, 197, 94, 0.2)',
                            color: isCrit ? '#f87171' : isWarn ? '#facc15' : '#4ade80',
                            border: `1px solid ${isCrit ? 'rgba(239, 68, 68, 0.4)' : isWarn ? 'rgba(234, 179, 8, 0.4)' : 'rgba(34, 197, 94, 0.4)'}`,
                          }}
                        >
                          <Activity size={13} />
                          Physiological Safety: {safetyStatus}
                        </span>
                      );
                    })()}

                    {/* Clinical Escalation Urgency */}
                    {(() => {
                      const escalation = result.clinical_escalation || (result.level === 'high' ? 'URGENT' : result.level === 'moderate' ? 'TIMELY' : 'ROUTINE');
                      const isUrg = escalation === 'URGENT';
                      const isTime = escalation === 'TIMELY';
                      return (
                        <span
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: 5,
                            fontSize: '0.78rem',
                            fontWeight: 700,
                            padding: '3px 10px',
                            borderRadius: 6,
                            background: isUrg ? 'rgba(225, 29, 72, 0.2)' : isTime ? 'rgba(245, 158, 11, 0.2)' : 'rgba(59, 130, 246, 0.2)',
                            color: isUrg ? '#fb7185' : isTime ? '#fbbf24' : '#60a5fa',
                            border: `1px solid ${isUrg ? 'rgba(225, 29, 72, 0.4)' : isTime ? 'rgba(245, 158, 11, 0.4)' : 'rgba(59, 130, 246, 0.4)'}`,
                          }}
                        >
                          <AlertTriangle size={13} />
                          Clinical Escalation: {escalation}
                        </span>
                      );
                    })()}
                  </div>

                  <div style={{ fontSize: '0.84rem', color: '#cbd5e1', marginTop: 8 }}>
                    Calibrated statistical probability from multimodal ensemble (PhysioNet challenge ICU baseline: 7.27%).
                  </div>
                </div>

                {/* Visual Risk Indicator Bar */}
                <div style={{ minWidth: 180, textAlign: 'right' }}>
                  <div style={{ fontSize: '0.78rem', color: '#94a3b8', marginBottom: 6 }}>
                    Screening Thresholds: Low &lt; 15% · Mod 15–35% · High ≥ 35%
                  </div>
                  <div style={{ width: '100%', height: 10, borderRadius: 5, background: 'rgba(255,255,255,0.1)', overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${Math.min(100, Math.max(5, result.score * 100))}%`,
                        height: '100%',
                        background: result.level === 'high' ? '#ef4444' : result.level === 'moderate' ? '#eab308' : '#22c55e',
                        borderRadius: 5,
                        transition: 'width 0.5s ease',
                      }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* B. Predicted Disease / Condition */}
            <div style={resultCardStyle}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
                <div>
                  <div style={resultSectionTitleStyle}>
                    <Stethoscope size={16} color="#60a5fa" />
                    Suspected Clinical Condition
                  </div>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: '#ffffff', marginTop: 4 }}>
                    {result.predicted_disease || 'Low Sepsis Risk Baseline'}
                  </div>
                  <div style={{ fontSize: '0.82rem', color: '#93c5fd', fontFamily: 'monospace', marginTop: 2 }}>
                    ICD-10 Screening Code: {result.icd10_code || 'Z03.89'}
                  </div>
                </div>
                <div
                  style={{
                    padding: '4px 10px',
                    borderRadius: 6,
                    background: 'rgba(59, 130, 246, 0.12)',
                    border: '1px solid rgba(59, 130, 246, 0.3)',
                    color: '#60a5fa',
                    fontSize: '0.78rem',
                    fontWeight: 600,
                  }}
                >
                  Screening Consideration Only
                </div>
              </div>
              <p style={{ fontSize: '0.88rem', color: '#cbd5e1', margin: '8px 0 0 0', lineHeight: 1.5 }}>
                {result.clinical_interpretation || 'Patient vital signs and core laboratory values remain near expected screening baseline.'}
              </p>
              {clinicalText && (
                <div style={{ marginTop: 10, padding: '8px 12px', borderRadius: 6, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)', fontSize: '0.82rem', color: '#cbd5e1' }}>
                  <span style={{ color: '#94a3b8' }}>Submitted Clinical Note:</span> "{clinicalText}"
                  {result.suspected_focus && (
                    <span style={{ marginLeft: 8, color: '#60a5fa', fontWeight: 600 }}>
                      (Inferred Focus: {result.suspected_focus})
                    </span>
                  )}
                </div>
              )}
              <div style={{ marginTop: 10, fontSize: '0.76rem', color: '#94a3b8', fontStyle: 'italic' }}>
                Note: This screening estimate is for decision support only. Definitive Sepsis-3 diagnosis requires licensed clinical examination, blood cultures, and complete hospital evaluation.
              </div>
            </div>

            {/* C. Why This Prediction? (Contributing Factors) */}
            <div style={resultCardStyle}>
              <div style={resultSectionTitleStyle}>
                <Sparkles size={16} color="#38bdf8" />
                Why This Prediction? (Key Contributing Factors)
              </div>
              {result.top_factors && result.top_factors.length > 0 ? (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 10, marginTop: 12 }}>
                  {result.top_factors.slice(0, 5).map((factor, idx) => (
                    <div
                      key={idx}
                      style={{
                        padding: '10px 14px',
                        borderRadius: 8,
                        background: 'rgba(0,0,0,0.25)',
                        border: '1px solid rgba(255,255,255,0.06)',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: 8,
                      }}
                    >
                      <div>
                        <div style={{ fontSize: '0.86rem', fontWeight: 600, color: '#f1f5f9' }}>
                          {factor.feature}
                        </div>
                        <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>
                          Value: {factor.value !== undefined ? factor.value : 'Recorded'}
                        </div>
                      </div>
                      {factor.contribution !== undefined && (
                        <span
                          style={{
                            fontSize: '0.76rem',
                            fontWeight: 700,
                            padding: '3px 8px',
                            borderRadius: 4,
                            background: factor.contribution > 0 ? 'rgba(239, 68, 68, 0.15)' : 'rgba(34, 197, 94, 0.15)',
                            border: `1px solid ${factor.contribution > 0 ? 'rgba(239, 68, 68, 0.3)' : 'rgba(34, 197, 94, 0.3)'}`,
                            color: factor.contribution > 0 ? '#f87171' : '#4ade80',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {factor.contribution > 0
                            ? `+${factor.contribution.toFixed(2)} (Elevates Risk)`
                            : `${factor.contribution.toFixed(2)} (Protective)`}
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: '0.88rem', color: '#94a3b8', marginTop: 8 }}>
                  Model feature explanation unavailable for this assessment.
                </div>
              )}
            </div>

            {/* D. Safety Warning (Only when applicable: CRITICAL or WARNING) */}
            {result.safety_alert && result.safety_alert.level !== 'NORMAL' && (
              <div
                style={{
                  borderRadius: 12,
                  padding: 18,
                  marginBottom: 20,
                  background:
                    result.safety_alert.level === 'CRITICAL'
                      ? 'rgba(239, 68, 68, 0.12)'
                      : 'rgba(234, 179, 8, 0.12)',
                  border: `1px solid ${
                    result.safety_alert.level === 'CRITICAL' ? 'rgba(239, 68, 68, 0.45)' : 'rgba(234, 179, 8, 0.45)'
                  }`,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
                  <ShieldAlert size={20} color={result.safety_alert.level === 'CRITICAL' ? '#f87171' : '#facc15'} />
                  <strong style={{ fontSize: '0.98rem', color: result.safety_alert.level === 'CRITICAL' ? '#f87171' : '#facc15' }}>
                    {result.safety_alert.title || 'Independent Clinical Safety Warning'}
                  </strong>
                </div>

                {result.safety_alert.triggered_indicators && result.safety_alert.triggered_indicators.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
                    {result.safety_alert.triggered_indicators.map((ind, i) => (
                      <span
                        key={i}
                        style={{
                          fontSize: '0.76rem',
                          padding: '3px 8px',
                          borderRadius: 4,
                          background: 'rgba(0,0,0,0.3)',
                          border: '1px solid rgba(255,255,255,0.1)',
                          color: '#fff',
                        }}
                      >
                        ⚠ {ind}
                      </span>
                    ))}
                  </div>
                )}

                <p style={{ fontSize: '0.86rem', color: '#cbd5e1', margin: '0 0 6px 0', lineHeight: 1.5 }}>
                  {result.safety_alert.rationale}
                </p>
                <div style={{ fontSize: '0.82rem', color: '#fca5a5', fontWeight: 600 }}>
                  Recommended Action: {result.safety_alert.escalation_advice}
                </div>
              </div>
            )}

            {/* E. VIEW PRECAUTIONS Action & Clinical Precautions Panel */}
            <div style={{ marginBottom: 20 }}>
              <div style={{ display: 'flex', justifyContent: 'center' }}>
                <button
                  type="button"
                  onClick={() => setShowPrecautions((prev) => !prev)}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 10,
                    padding: '12px 28px',
                    borderRadius: 10,
                    background: showPrecautions
                      ? 'rgba(59, 130, 246, 0.25)'
                      : 'linear-gradient(135deg, #2563eb, #1d4ed8)',
                    border: showPrecautions
                      ? '1px solid #3b82f6'
                      : '1px solid rgba(255,255,255,0.15)',
                    color: '#ffffff',
                    fontSize: '0.96rem',
                    fontWeight: 700,
                    letterSpacing: '0.02em',
                    cursor: 'pointer',
                    boxShadow: '0 4px 14px rgba(37, 99, 235, 0.35)',
                    transition: 'all 0.18s ease',
                  }}
                >
                  <ShieldCheck size={18} color="#60a5fa" />
                  <span>{showPrecautions ? 'HIDE PRECAUTIONS' : 'VIEW PRECAUTIONS'}</span>
                  {showPrecautions ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                </button>
              </div>

              {/* Dynamic Precautions Grounded in Sepsis Risk Category */}
              {showPrecautions && (
                <div
                  style={{
                    marginTop: 16,
                    borderRadius: 12,
                    padding: 22,
                    background: (result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).bg,
                    border: `1px solid ${(result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).border}`,
                    animation: 'fadeIn 0.2s ease',
                  }}
                >
                  {/* Physiological Instability Override Alert Banner if Critical */}
                  {result.safety_alert?.level === 'CRITICAL' && (
                    <div
                      style={{
                        padding: '12px 16px',
                        borderRadius: 8,
                        background: 'rgba(239, 68, 68, 0.25)',
                        border: '1px solid rgba(239, 68, 68, 0.6)',
                        color: '#fca5a5',
                        marginBottom: 16,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 10,
                        fontSize: '0.88rem',
                      }}
                    >
                      <AlertTriangle size={20} color="#f87171" style={{ flexShrink: 0 }} />
                      <div>
                        <strong style={{ color: '#ffffff' }}>CRITICAL PHYSIOLOGICAL INSTABILITY OVERRIDE:</strong>{' '}
                        While the statistical model probability ({((result.score || 0) * 100).toFixed(1)}%) categorizes baseline risk as{' '}
                        <strong style={{ textTransform: 'uppercase' }}>{result.level}</strong>, the patient exhibits severe physiological shock/instability. 
                        <strong> Urgent clinical escalation and high-risk emergency precautions take immediate precedence.</strong>
                      </div>
                    </div>
                  )}

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <ListChecks size={20} color={(result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).color} />
                      <strong style={{ fontSize: '1.08rem', color: '#ffffff' }}>
                        {(result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).title}
                      </strong>
                    </div>
                    <span
                      style={{
                        padding: '4px 12px',
                        borderRadius: 6,
                        background: 'rgba(0,0,0,0.3)',
                        border: `1px solid ${(result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).color}`,
                        color: (result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).color,
                        fontSize: '0.78rem',
                        fontWeight: 700,
                        letterSpacing: '0.04em',
                      }}
                    >
                      {(result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).badge}
                    </span>
                  </div>

                  <ul style={{ margin: '0 0 16px 0', paddingLeft: 22, display: 'flex', flexDirection: 'column', gap: 9 }}>
                    {(result.safety_alert?.level === 'CRITICAL' ? CLINICAL_PRECAUTIONS.high : (CLINICAL_PRECAUTIONS[result.level] || CLINICAL_PRECAUTIONS.low)).items.map((prec, i) => (
                      <li key={i} style={{ fontSize: '0.92rem', color: '#f1f5f9', lineHeight: 1.5 }}>
                        {prec}
                      </li>
                    ))}
                  </ul>

                  <div
                    style={{
                      padding: '10px 14px',
                      borderRadius: 8,
                      background: 'rgba(0,0,0,0.28)',
                      border: '1px solid rgba(255,255,255,0.08)',
                      fontSize: '0.78rem',
                      color: '#94a3b8',
                      lineHeight: 1.45,
                    }}
                  >
                    <strong>Educational Disclaimer:</strong> These are general educational precautions, not prescriptions or automatic treatment instructions. Clinical judgment and institutional emergency/sepsis protocols must always take immediate precedence.
                  </div>
                </div>
              )}
            </div>

            {/* Persistence Confirmation & History Link */}
            {savedConsultationId && (
              <div
                style={{
                  padding: '12px 16px',
                  borderRadius: 10,
                  background: 'rgba(34, 197, 94, 0.08)',
                  border: '1px solid rgba(34, 197, 94, 0.25)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: 12,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <CheckCircle2 size={16} color="#34d399" />
                  <span style={{ fontSize: '0.84rem', color: '#94a3b8' }}>
                    Assessment permanently saved to database (Consultation ID: <code style={{ color: '#60a5fa' }}>{savedConsultationId.slice(-8)}</code>)
                  </span>
                </div>
                <Link
                  to="/history"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                    padding: '6px 14px',
                    borderRadius: 6,
                    background: 'rgba(59, 130, 246, 0.15)',
                    border: '1px solid rgba(59, 130, 246, 0.35)',
                    color: '#60a5fa',
                    fontSize: '0.82rem',
                    fontWeight: 600,
                    textDecoration: 'none',
                  }}
                >
                  <History size={14} />
                  View in Assessment History
                </Link>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

// -------------------------------------------------------------------------
// STYLES
// -------------------------------------------------------------------------
const cardStyle = {
  background: 'rgba(15, 23, 42, 0.65)',
  border: '1px solid rgba(255, 255, 255, 0.08)',
  borderRadius: 12,
  padding: 20,
  marginBottom: 20,
};

const sectionHeaderStyle = {
  display: 'flex',
  alignItems: 'center',
  gap: 10,
};

const badgeIconStyle = (color) => ({
  width: 32,
  height: 32,
  borderRadius: 8,
  background: `${color}1a`,
  border: `1px solid ${color}40`,
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
});

const labelStyle = {
  display: 'block',
  fontSize: '0.8rem',
  fontWeight: 600,
  color: '#cbd5e1',
  marginBottom: 6,
};

const inputStyle = (hasError) => ({
  width: '100%',
  padding: '9px 12px',
  borderRadius: 8,
  border: hasError ? '1px solid #ef4444' : '1px solid rgba(255, 255, 255, 0.12)',
  background: 'rgba(0, 0, 0, 0.3)',
  color: '#ffffff',
  fontSize: '0.88rem',
  boxSizing: 'border-box',
  outline: 'none',
  transition: 'border-color 0.15s ease',
});

const errorTextStyle = {
  display: 'block',
  fontSize: '0.74rem',
  color: '#f87171',
  marginTop: 4,
};

const resultCardStyle = {
  background: 'rgba(15, 23, 42, 0.6)',
  border: '1px solid rgba(255, 255, 255, 0.08)',
  borderRadius: 12,
  padding: 18,
  marginBottom: 16,
};

const resultSectionTitleStyle = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  fontSize: '0.84rem',
  fontWeight: 700,
  color: '#94a3b8',
  textTransform: 'uppercase',
  letterSpacing: '0.04em',
};
