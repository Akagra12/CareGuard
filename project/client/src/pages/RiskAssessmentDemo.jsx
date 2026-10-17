import React, { useState } from 'react';
import HeaderNav from '../components/HeaderNav';
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  FileCode,
  FileSpreadsheet,
  FileText,
  Info,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Stethoscope,
  TrendingUp
} from 'lucide-react';
import api from '../services/api';
import {
  parseExcelOrCsv,
  extractVitalsFromRow,
  extractLabsFromRow,
  parseJsonFile,
  parseTextFile,
} from '../utils/fileParsers';
import ShapChart from '../components/ShapChart';

export default function RiskAssessmentDemo() {
  // 1. Patient Information
  const [patientId, setPatientId] = useState('P-9021');
  const [patientTimestamp, setPatientTimestamp] = useState('');
  const [age, setAge] = useState(74);
  const [gender, setGender] = useState('male'); // male | female | other

  // 2. Vitals
  const [vitalsTab, setVitalsTab] = useState('manual'); // manual | upload
  const [heartRate, setHeartRate] = useState(128);
  const [bpSystolic, setBpSystolic] = useState(82);
  const [bpDiastolic, setBpDiastolic] = useState(50);
  const [spo2, setSpo2] = useState(89);
  const [tempValue, setTempValue] = useState(102.5);
  const [tempUnit, setTempUnit] = useState('F'); // F | C
  const [respiratoryRate, setRespiratoryRate] = useState(28);

  // 3. Laboratory Values
  const [labsTab, setLabsTab] = useState('manual'); // manual | upload
  const [wbc, setWbc] = useState(19.5);
  const [creatinine, setCreatinine] = useState(2.4);
  const [lactate, setLactate] = useState(4.8);

  // 4. Clinical Notes
  const [notesTab, setNotesTab] = useState('type'); // type | upload
  const [clinicalText, setClinicalText] = useState(
    'Patient presents in acute distress with high fever, refractory hypotension, tachycardia, and altered mental status. Suspected urosepsis with progression toward septic shock.'
  );

  // File upload feedback messages
  const [vitalsUploadMsg, setVitalsUploadMsg] = useState('');
  const [labsUploadMsg, setLabsUploadMsg] = useState('');
  const [notesUploadMsg, setNotesUploadMsg] = useState('');

  // Validation errors
  const [errors, setErrors] = useState({});

  // Prediction execution state
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState('');
  const [apiError, setApiError] = useState('');
  const [result, setResult] = useState(null);
  const [sbarReport, setSbarReport] = useState(null);
  const [assessmentTimestamp, setAssessmentTimestamp] = useState(null);

  // Copy feedback state
  const [copiedSbar, setCopiedSbar] = useState(false);

  // ----------------------------------------------------
  // PRESET LOADERS
  // ----------------------------------------------------
  const loadPreset = (presetType) => {
    // Clear out any previous results to prevent stale displays
    setErrors({});
    setApiError('');
    setResult(null);
    setSbarReport(null);
    setAssessmentTimestamp(null);
    setPatientTimestamp('');

    if (presetType === 'septic') {
      setPatientId('P-9021');
      setAge(74);
      setGender('male');
      setHeartRate(128);
      setBpSystolic(82);
      setBpDiastolic(50);
      setSpo2(89);
      setTempValue(102.5);
      setTempUnit('F');
      setRespiratoryRate(28);
      setWbc(19.5);
      setCreatinine(2.4);
      setLactate(4.8);
      setClinicalText(
        'Patient presents in acute distress with high fever, refractory hypotension, tachycardia, and altered mental status. Suspected urosepsis with progression toward septic shock.'
      );
    } else if (presetType === 'borderline') {
      setPatientId('P-4105');
      setAge(58);
      setGender('female');
      setHeartRate(104);
      setBpSystolic(106);
      setBpDiastolic(66);
      setSpo2(94);
      setTempValue(100.4);
      setTempUnit('F');
      setRespiratoryRate(22);
      setWbc(12.8);
      setCreatinine(1.5);
      setLactate(2.2);
      setClinicalText(
        'Patient reports progressive fatigue, productive cough, mild tachypnea and flank discomfort. Vital signs show mild tachycardia and borderline oxygen saturation.'
      );
    } else if (presetType === 'healthy') {
      setPatientId('P-1042');
      setAge(34);
      setGender('female');
      setHeartRate(72);
      setBpSystolic(120);
      setBpDiastolic(80);
      setSpo2(99);
      setTempValue(98.6);
      setTempUnit('F');
      setRespiratoryRate(15);
      setWbc(6.5);
      setCreatinine(0.9);
      setLactate(1.0);
      setClinicalText(
        'Patient alert and oriented x 4. Denies acute distress, chest pain or shortness of breath. Bedside vital signs and laboratory evaluation unremarkable.'
      );
    }
  };

  const handleClear = () => {
    setPatientId('');
    setPatientTimestamp('');
    setAge('');
    setGender('male');
    setHeartRate('');
    setBpSystolic('');
    setBpDiastolic('');
    setSpo2('');
    setTempValue('');
    setRespiratoryRate('');
    setWbc('');
    setCreatinine('');
    setLactate('');
    setClinicalText('');
    setErrors({});
    setApiError('');
    setResult(null);
    setSbarReport(null);
    setAssessmentTimestamp(null);
    setVitalsUploadMsg('');
    setLabsUploadMsg('');
    setNotesUploadMsg('');
  };

  // ----------------------------------------------------
  // FILE UPLOAD HANDLERS
  // ----------------------------------------------------
  const handleVitalsFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setVitalsUploadMsg('');
    setErrors((prev) => ({ ...prev, vitalsFile: null }));

    try {
      const row = await parseExcelOrCsv(file);
      const parsed = extractVitalsFromRow(row);
      const vitalsObj = parsed.vitals || parsed;

      if (!vitalsObj || Object.keys(vitalsObj).length === 0) {
        throw new Error('No recognized vitals columns found in file. Expected heartRate, bpSystolic, bpDiastolic, spo2, temperature, respiratoryRate.');
      }

      if (vitalsObj.heartRate !== undefined) setHeartRate(vitalsObj.heartRate);
      if (vitalsObj.bpSystolic !== undefined) setBpSystolic(vitalsObj.bpSystolic);
      if (vitalsObj.bpDiastolic !== undefined) setBpDiastolic(vitalsObj.bpDiastolic);
      if (vitalsObj.spo2 !== undefined) setSpo2(vitalsObj.spo2);
      if (vitalsObj.temperature !== undefined) {
        setTempValue(vitalsObj.temperature);
        setTempUnit(vitalsObj.temperature > 50 ? 'F' : 'C');
      }
      if (vitalsObj.respiratoryRate !== undefined) setRespiratoryRate(vitalsObj.respiratoryRate);

      if (parsed.age !== undefined && !isNaN(Number(parsed.age))) setAge(Number(parsed.age));
      if (parsed.gender !== undefined) {
        const gStr = String(parsed.gender).toLowerCase();
        if (gStr.includes('f') || gStr === '0') setGender('female');
        else if (gStr.includes('m') || gStr === '1') setGender('male');
      }
      if (parsed.patientId) setPatientId(String(parsed.patientId));
      if (parsed.timestamp) setPatientTimestamp(String(parsed.timestamp));

      setVitalsUploadMsg(`Loaded: ${file.name}${parsed.patientId ? ` · Patient: ${parsed.patientId}` : ''}`);
    } catch (err) {
      setErrors((prev) => ({ ...prev, vitalsFile: err.message }));
    }
  };

  const handleLabsFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLabsUploadMsg('');
    setErrors((prev) => ({ ...prev, labsFile: null }));

    try {
      let rawData = {};
      if (file.name.endsWith('.json')) {
        rawData = await parseJsonFile(file);
      } else {
        rawData = await parseExcelOrCsv(file);
      }
      const parsed = extractLabsFromRow(rawData);
      const labsObj = parsed.labs || parsed;

      if (!labsObj || Object.keys(labsObj).length === 0) {
        throw new Error('No recognized lab columns found in file. Expected wbc, creatinine, lactate.');
      }

      if (labsObj.wbc !== undefined) setWbc(labsObj.wbc);
      if (labsObj.creatinine !== undefined) setCreatinine(labsObj.creatinine);
      if (labsObj.lactate !== undefined) setLactate(labsObj.lactate);

      if (parsed.patientId && (!patientId || patientId === 'P-9021')) {
        setPatientId(String(parsed.patientId));
      }
      if (parsed.timestamp && !patientTimestamp) {
        setPatientTimestamp(String(parsed.timestamp));
      }

      setLabsUploadMsg(`Loaded: ${file.name}${parsed.patientId ? ` · Patient: ${parsed.patientId}` : ''}`);
    } catch (err) {
      setErrors((prev) => ({ ...prev, labsFile: err.message }));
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
      setNotesUploadMsg(`Loaded: ${file.name}`);
    } catch (err) {
      setErrors((prev) => ({ ...prev, notesFile: err.message }));
    }
  };

  // ----------------------------------------------------
  // DATA VALIDATION
  // ----------------------------------------------------
  const validateForm = () => {
    const errs = {};

    if (!patientId || !patientId.trim()) {
      errs.patientId = 'Please enter a Patient ID.';
    }

    const ageNum = Number(age);
    if (isNaN(ageNum) || ageNum < 1 || ageNum > 120) {
      errs.age = 'Please enter a valid age between 1 and 120.';
    }

    const hrNum = Number(heartRate);
    if (isNaN(hrNum) || hrNum < 30 || hrNum > 250) {
      errs.heartRate = 'Please enter a valid heart rate (30 - 250 bpm).';
    }

    const sbpNum = Number(bpSystolic);
    if (isNaN(sbpNum) || sbpNum < 40 || sbpNum > 260) {
      errs.bpSystolic = 'Please enter a valid systolic BP (40 - 260 mmHg).';
    }

    const dbpNum = Number(bpDiastolic);
    if (isNaN(dbpNum) || dbpNum < 20 || dbpNum > 180) {
      errs.bpDiastolic = 'Please enter a valid diastolic BP (20 - 180 mmHg).';
    }

    const spo2Num = Number(spo2);
    if (isNaN(spo2Num) || spo2Num < 50 || spo2Num > 100) {
      errs.spo2 = 'Please enter a valid SpO₂ percentage (50 - 100%).';
    }

    const tempNum = Number(tempValue);
    if (isNaN(tempNum)) {
      errs.tempValue = 'Please enter a valid temperature.';
    } else {
      if (tempUnit === 'F' && (tempNum < 85 || tempNum > 115)) {
        errs.tempValue = 'Temperature in °F should typically be between 85°F and 115°F.';
      } else if (tempUnit === 'C' && (tempNum < 29 || tempNum > 45)) {
        errs.tempValue = 'Temperature in °C should typically be between 29°C and 45°C.';
      }
    }

    const rrNum = Number(respiratoryRate);
    if (isNaN(rrNum) || rrNum < 4 || rrNum > 60) {
      errs.respiratoryRate = 'Please enter a valid respiratory rate (4 - 60 /min).';
    }

    const wbcNum = Number(wbc);
    if (isNaN(wbcNum) || wbcNum <= 0) {
      errs.wbc = 'Please enter a valid WBC count (> 0).';
    }

    const creatNum = Number(creatinine);
    if (isNaN(creatNum) || creatNum <= 0) {
      errs.creatinine = 'Please enter a valid Creatinine level (> 0).';
    }

    const lacNum = Number(lactate);
    if (isNaN(lacNum) || lacNum <= 0) {
      errs.lactate = 'Please enter a valid Lactate level (> 0).';
    }

    setErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const getNormalizedTemperature = () => {
    const val = Number(tempValue);
    if (isNaN(val)) return 98.6;
    if (tempUnit === 'C') {
      return Number(((val * 9) / 5 + 32).toFixed(1));
    }
    return val;
  };

  // ----------------------------------------------------
  // RUN RISK ASSESSMENT
  // ----------------------------------------------------
  const handleRunAssessment = async () => {
    setApiError('');
    if (!validateForm()) {
      return;
    }

    // Explicitly reset result and timestamp to ensure no stale data displays
    setResult(null);
    setSbarReport(null);
    setAssessmentTimestamp(null);
    setLoading(true);

    const normTemp = getNormalizedTemperature();
    const genderNumeric = gender === 'female' ? 0 : 1;

    const normalizedPayload = {
      patientId: patientId.trim(),
      age: Number(age),
      gender: genderNumeric,
      vitals: {
        heartRate: Number(heartRate),
        bpSystolic: Number(bpSystolic),
        bpDiastolic: Number(bpDiastolic),
        spo2: Number(spo2),
        temperature: normTemp,
        respiratoryRate: Number(respiratoryRate),
      },
      labs: {
        wbc: Number(wbc),
        creatinine: Number(creatinine),
        lactate: Number(lactate),
      },
      clinical_text: (clinicalText || '').trim(),
    };

    try {
      setLoadingStep('Running Multimodal Cross-Attention Model (FT-Transformer + ClinicalBERT)...');
      const predRes = await api.post('/dashboard/predict/multimodal', normalizedPayload);
      const prediction = predRes.data?.prediction;

      if (!prediction) {
        throw new Error('Unexpected response format from AI service.');
      }

      setResult(prediction);
      setAssessmentTimestamp(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) + ', ' + new Date().toLocaleDateString());

      // SBAR Report Generation
      setLoadingStep('Generating Patient-Friendly SBAR Clinical Summary...');
      try {
        const sbarRes = await api.post('/dashboard/reports/generate', {
          patientId: patientId.trim(),
          age: Number(age),
          gender: gender,
          vitals: normalizedPayload.vitals,
          labs: normalizedPayload.labs,
          riskScore: prediction.score,
          riskLevel: prediction.level?.toUpperCase() || 'MODERATE',
          topFactors: prediction.top_factors || [],
          clinicalText: normalizedPayload.clinical_text,
        });
        setSbarReport(sbarRes.data?.sbar || null);
      } catch (sbarErr) {
        console.warn('SBAR generation non-fatal fallback:', sbarErr);
        // Deterministic patient-friendly fallback SBAR
        const acuity = prediction.level?.toUpperCase() || 'MODERATE';
        const scorePct = (prediction.score * 100).toFixed(1);

        const concerningList = [];
        if (Number(heartRate) > 100) concerningList.push(`a fast heart rate of ${heartRate} beats per minute`);
        if (Number(bpSystolic) < 90) concerningList.push(`low blood pressure (${bpSystolic}/${bpDiastolic} mmHg)`);
        if (Number(spo2) < 93) concerningList.push(`a lower oxygen level of ${spo2}%`);
        if (normTemp >= 100.4) concerningList.push(`a fever (${tempValue}°${tempUnit})`);
        if (Number(lactate) > 2.0) concerningList.push(`elevated blood lactate (${lactate} mmol/L)`);

        const concerningText = concerningList.length > 0 ? `, including ${concerningList.join(', ')}` : '';

        const bgPoints = [
          `• Heart rate: ${heartRate} beats per minute (how fast the heart is beating).`,
          `• Blood pressure: ${bpSystolic}/${bpDiastolic} mmHg (the pressure of blood flowing through the body).`,
          `• Oxygen level (SpO₂): ${spo2}% (how much oxygen is being carried in the blood).`,
          `• Body temperature: ${tempValue}°${tempUnit}.`,
          `• Breathing rate: ${respiratoryRate} breaths per minute (respiratory rate).`,
          `• White blood cell count (WBC): ${wbc} K/µL (cells that help the body fight infection).`,
          `• Creatinine: ${creatinine} mg/dL (a blood measurement commonly used to assess kidney function).`,
          `• Lactate: ${lactate} mmol/L (a substance measured in blood that helps assess physical stress or oxygen delivery).`,
        ];
        if (clinicalText && clinicalText.trim()) {
          bgPoints.push(`• Clinical notes: "${clinicalText.trim()}"`);
        }

        const topFactorsText = (prediction.top_factors || []).length > 0
          ? ` Key contributing factors identified by the screening model include: ${(prediction.top_factors || []).slice(0, 3).map(f => `${f.feature} (${f.value})`).join(', ')}.`
          : '';

        let recText = '';
        if (acuity === 'HIGH' || acuity === 'CRITICAL') {
          recText =
            "1. Please share this report with your healthcare professional immediately for a full bedside checkup.\n" +
            "2. If experiencing severe breathing difficulty, confusion, fainting, or rapidly worsening symptoms, seek emergency medical care immediately.\n" +
            "3. Follow your healthcare team's instructions regarding continuous vital sign monitoring and repeat laboratory tests.";
        } else if (acuity === 'MODERATE') {
          recText =
            "1. Please share this report with a doctor or nurse for clinical review within the next 1 to 2 hours.\n" +
            "2. Continue monitoring vital signs and watch closely for any changing or worsening symptoms.\n" +
            "3. If new symptoms emerge, such as severe chills, dizziness, or shortness of breath, seek prompt medical care.";
        } else {
          recText =
            "1. Share this report with your healthcare professional during routine checkups.\n" +
            "2. Continue standard monitoring as recommended by your care team.\n" +
            "3. Remember that a low score does not guarantee the absence of infection. If the patient feels unwell or symptoms worsen, seek professional medical advice promptly.";
        }

        setSbarReport({
          situation: `Patient ${patientId.trim()}'s current screening shows a calibrated risk probability of ${scorePct}% (${acuity} risk category)${concerningText}. The screening model has flagged a potential risk that needs review by a doctor or nurse.`,
          background: `Relevant patient measurements recorded for this assessment:\n${bgPoints.join('\n')}`,
          assessment: `The HealthGuard AI screening model evaluated the patient's vitals and laboratory results, assigning a calibrated probability of ${scorePct}% (${acuity} risk category).${topFactorsText} Please note: This is an early screening alert, NOT a confirmed diagnosis. This tool cannot confirm or rule out sepsis or any medical condition.`,
          recommendation: recText,
        });
      }
    } catch (err) {
      console.error('Assessment execution failed:', err);
      if (err.code === 'ECONNREFUSED' || err.message?.includes('Network Error')) {
        setApiError('AI service is currently unavailable. Please make sure the FastAPI and backend services are running.');
      } else {
        setApiError(err.response?.data?.error || err.message || 'Prediction failed. Please check inputs and try again.');
      }
    } finally {
      setLoading(false);
      setLoadingStep('');
    }
  };

  // ----------------------------------------------------
  // COPY SBAR TO CLIPBOARD
  // ----------------------------------------------------
  const handleCopySbar = () => {
    if (!sbarReport) return;
    const sbarText = `================================================================================
HEALTHGUARD AI — PATIENT-FRIENDLY CLINICAL SCREENING REPORT
================================================================================
Patient ID: ${patientId || 'N/A'}${patientTimestamp ? ` | Recorded: ${patientTimestamp}` : ''}
Calibrated Risk Probability: ${result ? (result.score * 100).toFixed(1) + '%' : 'N/A'} (${result?.level?.toUpperCase() || ''})
Assessment Date & Time: ${assessmentTimestamp || new Date().toLocaleString()}

[S] — SITUATION (What is happening?)
${sbarReport.situation || ''}

[B] — BACKGROUND (What information do we have?)
${sbarReport.background || ''}

[A] — ASSESSMENT (What does the screening indicate?)
${sbarReport.assessment || ''}

[R] — RECOMMENDATION (What should happen next?)
${sbarReport.recommendation || ''}

--------------------------------------------------------------------------------
WHAT DOES THIS REPORT MEAN?
1. AI-Assisted Screening Alert: This is an AI screening result designed to help medical staff and patients notice early warning signs.
2. Not a Confirmed Diagnosis: This tool cannot diagnose sepsis or any condition. Only a qualified doctor can make a diagnosis after clinical examination.
3. Holistic Clinical Review: A healthcare professional must interpret this result alongside actual symptoms and medical history.
4. Low Risk Is Not a Guarantee: A low risk score means current readings did not trigger high-risk flags, but does not guarantee the patient is free from infection. Always seek medical care if symptoms worsen.

Notice: HealthGuard AI is an investigational AI prototype for education and research. It does NOT replace professional clinical judgment.
================================================================================`;

    const triggerSuccess = () => {
      setCopiedSbar(true);
      setTimeout(() => setCopiedSbar(false), 3000);
    };

    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(sbarText)
        .then(triggerSuccess)
        .catch(() => {
          fallbackCopyText(sbarText);
          triggerSuccess();
        });
    } else {
      fallbackCopyText(sbarText);
      triggerSuccess();
    }
  };

  const fallbackCopyText = (text) => {
    try {
      const textArea = document.createElement('textarea');
      textArea.value = text;
      textArea.style.position = 'fixed';
      textArea.style.left = '-999999px';
      textArea.style.top = '-999999px';
      document.body.appendChild(textArea);
      textArea.focus();
      textArea.select();
      document.execCommand('copy');
      document.body.removeChild(textArea);
    } catch (err) {
      console.warn('Fallback copy failed:', err);
    }
  };

  const getRiskCategoryBadge = (score) => {
    const s = Number(score);
    if (s >= 0.35) {
      return { label: 'HIGH RISK', color: '#ef4444', bg: 'rgba(239, 68, 68, 0.15)', border: '#ef4444' };
    }
    if (s >= 0.15) {
      return { label: 'MODERATE RISK', color: '#eab308', bg: 'rgba(234, 179, 8, 0.15)', border: '#eab308' };
    }
    return { label: 'LOW RISK', color: '#22c55e', bg: 'rgba(34, 197, 94, 0.15)', border: '#22c55e' };
  };

  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg-base)', color: 'var(--text-primary)', paddingBottom: 80 }}>
      {/* Unified Top Navigation */}
      <HeaderNav />

      <main style={{ maxWidth: 1200, margin: '28px auto', padding: '0 24px' }}>
        {/* Subtitle Banner */}
        <div
          style={{
            marginBottom: 22,
            padding: '14px 20px',
            background: 'rgba(15, 23, 42, 0.7)',
            borderRadius: 14,
            border: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div style={{ fontSize: '0.92rem', color: 'var(--text-secondary)' }}>
            AI-assisted early risk screening using patient vitals, laboratory values, and clinical notes.
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
            <Info size={15} />
            PhysioNet ICU 40,336 Patient Benchmark Cohort
          </div>
        </div>

        {/* Quick Demo Preset Loaders */}
        <div
          style={{
            marginBottom: 26,
            padding: '16px 20px',
            background: 'var(--bg-surface)',
            borderRadius: 14,
            border: '1px solid rgba(59, 130, 246, 0.25)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 14,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sparkles size={18} color="#60a5fa" />
            <span style={{ fontSize: '0.92rem', fontWeight: 700, color: '#ffffff' }}>
              Quick Demo Presets:
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
            <button
              onClick={() => loadPreset('septic')}
              style={{
                background: 'rgba(239, 68, 68, 0.15)',
                color: '#f87171',
                border: '1px solid rgba(239, 68, 68, 0.4)',
                padding: '8px 16px',
                borderRadius: 8,
                fontSize: '0.86rem',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              🔴 Septic Shock (High Risk)
            </button>

            <button
              onClick={() => loadPreset('borderline')}
              style={{
                background: 'rgba(234, 179, 8, 0.15)',
                color: '#facc15',
                border: '1px solid rgba(234, 179, 8, 0.4)',
                padding: '8px 16px',
                borderRadius: 8,
                fontSize: '0.86rem',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              🟡 Borderline (Moderate Risk)
            </button>

            <button
              onClick={() => loadPreset('healthy')}
              style={{
                background: 'rgba(34, 197, 94, 0.15)',
                color: '#4ade80',
                border: '1px solid rgba(34, 197, 94, 0.4)',
                padding: '8px 16px',
                borderRadius: 8,
                fontSize: '0.86rem',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              🟢 Healthy Baseline (Low Risk)
            </button>

            <button
              onClick={handleClear}
              style={{
                background: 'var(--bg-glass)',
                color: 'var(--text-secondary)',
                border: '1px solid var(--border)',
                padding: '8px 14px',
                borderRadius: 8,
                fontSize: '0.86rem',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <RefreshCw size={14} />
              Clear Form
            </button>
          </div>
        </div>

        {/* Global Error Banner */}
        {apiError && (
          <div
            style={{
              padding: '14px 18px',
              borderRadius: 12,
              background: 'rgba(239, 68, 68, 0.15)',
              border: '1px solid rgba(239, 68, 68, 0.4)',
              color: '#fca5a5',
              fontSize: '0.9rem',
              marginBottom: 24,
              display: 'flex',
              alignItems: 'center',
              gap: 12,
            }}
          >
            <AlertTriangle size={20} color="#ef4444" />
            <div>{apiError}</div>
          </div>
        )}

        {/* ============================================================
            INPUT GRIDS
            ============================================================ */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 20, marginBottom: 24 }}>
          {/* 1. PATIENT INFORMATION */}
          <div style={cardStyle}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
              <Stethoscope size={20} color="#38bdf8" />
              <h2 style={{ fontSize: '1.05rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                1. Patient Information
              </h2>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div>
                <label style={labelStyle}>Patient ID</label>
                <input
                  type="text"
                  value={patientId}
                  onChange={(e) => setPatientId(e.target.value)}
                  placeholder="e.g. P-9021"
                  style={inputStyle(errors.patientId)}
                />
                {errors.patientId && <div style={errorStyle}>{errors.patientId}</div>}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
                <div>
                  <label style={labelStyle}>Age (years)</label>
                  <input
                    type="number"
                    value={age}
                    onChange={(e) => setAge(e.target.value)}
                    placeholder="74"
                    min="1"
                    max="120"
                    style={inputStyle(errors.age)}
                  />
                  {errors.age && <div style={errorStyle}>{errors.age}</div>}
                </div>

                <div>
                  <label style={labelStyle}>Gender</label>
                  <select
                    value={gender}
                    onChange={(e) => setGender(e.target.value)}
                    style={inputStyle(false)}
                  >
                    <option value="male">Male</option>
                    <option value="female">Female</option>
                    <option value="other">Other</option>
                  </select>
                </div>
              </div>
            </div>
          </div>

          {/* 2. VITALS INPUT */}
          <div style={cardStyle}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Activity size={20} color="#f43f5e" />
                <h2 style={{ fontSize: '1.05rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                  2. Patient Vitals
                </h2>
              </div>

              <div style={toggleContainerStyle}>
                <button
                  onClick={() => setVitalsTab('manual')}
                  style={toggleButtonStyle(vitalsTab === 'manual')}
                >
                  Manual Entry
                </button>
                <button
                  onClick={() => setVitalsTab('upload')}
                  style={toggleButtonStyle(vitalsTab === 'upload')}
                >
                  Upload Excel
                </button>
              </div>
            </div>

            {vitalsTab === 'manual' ? (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 12 }}>
                <div>
                  <label style={labelStyle}>Heart Rate (bpm)</label>
                  <input
                    type="number"
                    value={heartRate}
                    onChange={(e) => setHeartRate(e.target.value)}
                    placeholder="128"
                    style={inputStyle(errors.heartRate)}
                  />
                  {errors.heartRate && <div style={errorStyle}>{errors.heartRate}</div>}
                </div>

                <div>
                  <label style={labelStyle}>Systolic BP (mmHg)</label>
                  <input
                    type="number"
                    value={bpSystolic}
                    onChange={(e) => setBpSystolic(e.target.value)}
                    placeholder="82"
                    style={inputStyle(errors.bpSystolic)}
                  />
                  {errors.bpSystolic && <div style={errorStyle}>{errors.bpSystolic}</div>}
                </div>

                <div>
                  <label style={labelStyle}>Diastolic BP (mmHg)</label>
                  <input
                    type="number"
                    value={bpDiastolic}
                    onChange={(e) => setBpDiastolic(e.target.value)}
                    placeholder="50"
                    style={inputStyle(errors.bpDiastolic)}
                  />
                  {errors.bpDiastolic && <div style={errorStyle}>{errors.bpDiastolic}</div>}
                </div>

                <div>
                  <label style={labelStyle}>SpO₂ (%)</label>
                  <input
                    type="number"
                    value={spo2}
                    onChange={(e) => setSpo2(e.target.value)}
                    placeholder="89"
                    style={inputStyle(errors.spo2)}
                  />
                  {errors.spo2 && <div style={errorStyle}>{errors.spo2}</div>}
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <label style={{ ...labelStyle, marginBottom: 0 }}>Temperature</label>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button
                        type="button"
                        onClick={() => setTempUnit('F')}
                        style={unitButtonStyle(tempUnit === 'F')}
                      >
                        °F
                      </button>
                      <button
                        type="button"
                        onClick={() => setTempUnit('C')}
                        style={unitButtonStyle(tempUnit === 'C')}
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
                    placeholder={tempUnit === 'F' ? '102.5' : '39.2'}
                    style={inputStyle(errors.tempValue)}
                  />
                  {errors.tempValue && <div style={errorStyle}>{errors.tempValue}</div>}
                </div>

                <div>
                  <label style={labelStyle}>Respiratory Rate (/min)</label>
                  <input
                    type="number"
                    value={respiratoryRate}
                    onChange={(e) => setRespiratoryRate(e.target.value)}
                    placeholder="28"
                    style={inputStyle(errors.respiratoryRate)}
                  />
                  {errors.respiratoryRate && <div style={errorStyle}>{errors.respiratoryRate}</div>}
                </div>
              </div>
            ) : (
              <div style={uploadBoxStyle}>
                <FileSpreadsheet size={32} color="#60a5fa" style={{ marginBottom: 8 }} />
                <div style={{ fontSize: '0.88rem', fontWeight: 700, marginBottom: 4 }}>Upload Vitals Spreadsheet</div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 12 }}>
                  Supports single-patient .xlsx, .xls, or .csv file
                </div>
                <input
                  type="file"
                  accept=".xlsx,.xls,.csv"
                  onChange={handleVitalsFileUpload}
                  style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}
                />
                {vitalsUploadMsg && (
                  <div style={{ fontSize: '0.82rem', color: '#34d399', marginTop: 10, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}>
                    <CheckCircle2 size={15} /> {vitalsUploadMsg}
                  </div>
                )}
                {errors.vitalsFile && <div style={{ ...errorStyle, marginTop: 10 }}>{errors.vitalsFile}</div>}
              </div>
            )}
          </div>

          {/* 3. LABORATORY VALUES */}
          <div style={cardStyle}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Activity size={20} color="#a855f7" />
                <h2 style={{ fontSize: '1.05rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                  3. Laboratory Values
                </h2>
              </div>

              <div style={toggleContainerStyle}>
                <button
                  onClick={() => setLabsTab('manual')}
                  style={toggleButtonStyle(labsTab === 'manual')}
                >
                  Manual Entry
                </button>
                <button
                  onClick={() => setLabsTab('upload')}
                  style={toggleButtonStyle(labsTab === 'upload')}
                >
                  Upload File
                </button>
              </div>
            </div>

            {labsTab === 'manual' ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div>
                  <label style={labelStyle}>White Blood Cells — WBC (K/µL)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={wbc}
                    onChange={(e) => setWbc(e.target.value)}
                    placeholder="19.5"
                    style={inputStyle(errors.wbc)}
                  />
                  {errors.wbc && <div style={errorStyle}>{errors.wbc}</div>}
                </div>

                <div>
                  <label style={labelStyle}>Serum Creatinine (mg/dL)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={creatinine}
                    onChange={(e) => setCreatinine(e.target.value)}
                    placeholder="2.4"
                    style={inputStyle(errors.creatinine)}
                  />
                  {errors.creatinine && <div style={errorStyle}>{errors.creatinine}</div>}
                </div>

                <div>
                  <label style={labelStyle}>Blood Lactate (mmol/L)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={lactate}
                    onChange={(e) => setLactate(e.target.value)}
                    placeholder="4.8"
                    style={inputStyle(errors.lactate)}
                  />
                  {errors.lactate && <div style={errorStyle}>{errors.lactate}</div>}
                </div>
              </div>
            ) : (
              <div style={uploadBoxStyle}>
                <FileCode size={32} color="#a855f7" style={{ marginBottom: 8 }} />
                <div style={{ fontSize: '0.88rem', fontWeight: 700, marginBottom: 4 }}>Upload Laboratory File</div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 12 }}>
                  Supports Excel (.xlsx, .csv) or JSON format
                </div>
                <input
                  type="file"
                  accept=".xlsx,.xls,.csv,.json"
                  onChange={handleLabsFileUpload}
                  style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}
                />
                {labsUploadMsg && (
                  <div style={{ fontSize: '0.82rem', color: '#34d399', marginTop: 10, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}>
                    <CheckCircle2 size={15} /> {labsUploadMsg}
                  </div>
                )}
                {errors.labsFile && <div style={{ ...errorStyle, marginTop: 10 }}>{errors.labsFile}</div>}
              </div>
            )}
          </div>
        </div>

        {/* 4. CLINICAL NOTES SECTION */}
        <div style={{ ...cardStyle, marginBottom: 28 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <FileText size={20} color="#38bdf8" />
              <h2 style={{ fontSize: '1.05rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                4. Clinical Notes & Observations
              </h2>
            </div>

            <div style={toggleContainerStyle}>
              <button
                onClick={() => setNotesTab('type')}
                style={toggleButtonStyle(notesTab === 'type')}
              >
                Type Notes
              </button>
              <button
                onClick={() => setNotesTab('upload')}
                style={toggleButtonStyle(notesTab === 'upload')}
              >
                Upload TXT / JSON
              </button>
            </div>
          </div>

          {notesTab === 'type' ? (
            <div>
              <textarea
                value={clinicalText}
                onChange={(e) => setClinicalText(e.target.value)}
                placeholder="Enter doctor impressions, nursing observations, clinical signs or prescriptions... (Optional: If omitted, zero-masking is applied)"
                rows={4}
                style={{
                  width: '100%',
                  padding: '12px 16px',
                  borderRadius: 10,
                  background: 'var(--bg-base)',
                  border: '1px solid var(--border)',
                  color: '#ffffff',
                  fontSize: '0.92rem',
                  lineHeight: 1.6,
                  resize: 'vertical',
                }}
              />
              <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: 6 }}>
                Bio_ClinicalBERT encodes this natural language into a 768-dim sequence and cross-attends with bedside vitals.
              </div>
            </div>
          ) : (
            <div style={uploadBoxStyle}>
              <FileText size={32} color="#38bdf8" style={{ marginBottom: 8 }} />
              <div style={{ fontSize: '0.88rem', fontWeight: 700, marginBottom: 4 }}>Upload Clinical Note File</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 12 }}>
                Supports plain text (.txt) or JSON format
              </div>
              <input
                type="file"
                accept=".txt,.json"
                onChange={handleNotesFileUpload}
                style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}
              />
              {notesUploadMsg && (
                <div style={{ fontSize: '0.82rem', color: '#34d399', marginTop: 10, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} /> {notesUploadMsg}
                </div>
              )}
              {errors.notesFile && <div style={{ ...errorStyle, marginTop: 10 }}>{errors.notesFile}</div>}
            </div>
          )}
        </div>

        {/* ============================================================
            5. NORMALIZED PATIENT DATA SUMMARY & RUN CTA
            ============================================================ */}
        <div
          style={{
            background: 'linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 27, 75, 0.6))',
            borderRadius: 18,
            border: '1px solid rgba(59, 130, 246, 0.4)',
            padding: 24,
            marginBottom: 32,
            boxShadow: '0 12px 36px rgba(0,0,0,0.45)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
            <div>
              <div style={{ fontSize: '1.15rem', fontWeight: 800, color: '#ffffff' }}>
                Normalized Patient Data Summary
              </div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                Review structured physiological indicators and clinical text before triggering AI inference.
              </div>
            </div>

            <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              Target: <strong style={{ color: '#60a5fa' }}>Multimodal Fusion Head</strong>
            </div>
          </div>

          {/* Quick Metrics Bar */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 12, marginBottom: 20 }}>
            <div style={statCardStyle}>
              <div style={statLabelStyle}>Patient / Demographics</div>
              <div style={statValueStyle}>{patientId || '—'} · {age || '—'}y ({gender}){patientTimestamp ? ` · Rec: ${patientTimestamp}` : ''}</div>
            </div>

            <div style={statCardStyle}>
              <div style={statLabelStyle}>Heart Rate / Blood Pressure</div>
              <div style={statValueStyle}>{heartRate || '—'} bpm · {bpSystolic || '—'}/{bpDiastolic || '—'}</div>
            </div>

            <div style={statCardStyle}>
              <div style={statLabelStyle}>Oxygen / Resp Rate</div>
              <div style={statValueStyle}>SpO₂ {spo2 || '—'}% · RR {respiratoryRate || '—'}/min</div>
            </div>

            <div style={statCardStyle}>
              <div style={statLabelStyle}>Temperature / WBC</div>
              <div style={statValueStyle}>{tempValue || '—'}°{tempUnit} · WBC {wbc || '—'}</div>
            </div>

            <div style={statCardStyle}>
              <div style={statLabelStyle}>Lactate / Creatinine</div>
              <div style={statValueStyle}>Lac {lactate || '—'} · Cr {creatinine || '—'}</div>
            </div>
          </div>

          {/* Note Preview */}
          <div
            style={{
              background: 'rgba(0,0,0,0.35)',
              borderRadius: 10,
              padding: '10px 14px',
              fontSize: '0.86rem',
              color: 'var(--text-secondary)',
              marginBottom: 22,
              border: '1px solid rgba(255,255,255,0.06)',
            }}
          >
            <strong style={{ color: '#ffffff' }}>Note Preview:</strong>{' '}
            {clinicalText && clinicalText.trim()
              ? clinicalText.length > 140
                ? clinicalText.slice(0, 140) + '...'
                : clinicalText
              : '<No clinical text provided: Zero-masking will be activated for text modality>'}
          </div>

          {/* ACTION BUTTON */}
          <div style={{ textAlign: 'center' }}>
            <button
              onClick={handleRunAssessment}
              disabled={loading}
              style={{
                background: loading ? 'rgba(59, 130, 246, 0.5)' : 'linear-gradient(135deg, #3b82f6, #06b6d4)',
                color: '#ffffff',
                border: 'none',
                padding: '16px 48px',
                borderRadius: 12,
                fontSize: '1.1rem',
                fontWeight: 800,
                letterSpacing: '0.02em',
                cursor: loading ? 'not-allowed' : 'pointer',
                boxShadow: '0 0 28px rgba(59, 130, 246, 0.45)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 12,
                transition: 'var(--transition)',
              }}
            >
              {loading ? (
                <>
                  <RefreshCw size={22} className="spinner" style={{ animation: 'spin 1s linear infinite' }} />
                  Running Risk Assessment...
                </>
              ) : (
                <>
                  <Activity size={22} />
                  Run Risk Assessment
                </>
              )}
            </button>

            {loading && loadingStep && (
              <div style={{ marginTop: 14, fontSize: '0.88rem', color: '#38bdf8', fontWeight: 600 }}>
                {loadingStep}
              </div>
            )}
          </div>
        </div>

        {/* ============================================================
            6. RESULT SCREEN & EXPLAINABILITY (Rendered upon prediction)
            ============================================================ */}
        {result && (
          <div
            id="assessment-result"
            style={{
              background: 'var(--bg-surface)',
              borderRadius: 20,
              border: '1px solid rgba(59, 130, 246, 0.45)',
              padding: 32,
              marginTop: 24,
              boxShadow: '0 20px 54px rgba(0,0,0,0.5)',
              animation: 'fadeIn 0.5s ease-out',
            }}
          >
            {/* Result Header */}
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: 14,
                borderBottom: '1px solid var(--border)',
                paddingBottom: 20,
                marginBottom: 26,
              }}
            >
              <div>
                <div style={{ fontSize: '1.4rem', fontWeight: 900, color: '#fff' }}>
                  Risk Assessment Result
                </div>
                <div style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', marginTop: 3 }}>
                  Evaluated at: <strong>{assessmentTimestamp}</strong> · Patient ID: <strong>{patientId}</strong>{patientTimestamp ? ` · Recorded: ${patientTimestamp}` : ''}
                </div>
              </div>

              {/* Acuity Badge */}
              {(() => {
                const b = getRiskCategoryBadge(result.score);
                return (
                  <div
                    style={{
                      background: b.bg,
                      color: b.color,
                      border: `2px solid ${b.border}`,
                      padding: '10px 22px',
                      borderRadius: 12,
                      fontWeight: 900,
                      fontSize: '1.15rem',
                      letterSpacing: '0.04em',
                      display: 'flex',
                      alignItems: 'center',
                      gap: 10,
                      boxShadow: `0 0 20px ${b.bg}`,
                    }}
                  >
                    <AlertTriangle size={20} />
                    {b.label}
                  </div>
                );
              })()}
            </div>

            {/* Score & Gauge Section */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
                gap: 24,
                marginBottom: 30,
                alignItems: 'center',
              }}
            >
              {/* Score Display Card */}
              <div
                style={{
                  background: 'var(--bg-base)',
                  borderRadius: 14,
                  padding: 24,
                  border: '1px solid var(--border)',
                  textAlign: 'center',
                }}
              >
                <div style={{ fontSize: '0.92rem', color: 'var(--text-secondary)', fontWeight: 600 }}>
                  Calibrated Risk Probability
                </div>
                <div
                  style={{
                    fontSize: '3.6rem',
                    fontWeight: 900,
                    margin: '8px 0',
                    color:
                      result.score >= 0.35 ? '#ef4444' : result.score >= 0.15 ? '#eab308' : '#22c55e',
                    fontFamily: 'monospace',
                  }}
                >
                  {(result.score * 100).toFixed(1)}%
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Calibrated via Isotonic Regression on held-out ICU validation split
                </div>

                {/* Acuity Meter Bar */}
                <div style={{ marginTop: 18 }}>
                  <div style={{ height: 10, background: 'rgba(255,255,255,0.08)', borderRadius: 5, overflow: 'hidden', position: 'relative' }}>
                    <div
                      style={{
                        height: '100%',
                        width: `${Math.min(100, Math.max(3, result.score * 100))}%`,
                        background:
                          result.score >= 0.35
                            ? 'linear-gradient(90deg, #f97316, #ef4444)'
                            : result.score >= 0.15
                            ? 'linear-gradient(90deg, #eab308, #f59e0b)'
                            : 'linear-gradient(90deg, #10b981, #22c55e)',
                        borderRadius: 5,
                        transition: 'width 0.8s ease',
                      }}
                    />
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 6 }}>
                    <span>0%</span>
                    <span>Low (&lt;15%)</span>
                    <span>Mod (15–35%)</span>
                    <span>High (&ge;35%)</span>
                    <span>100%</span>
                  </div>
                </div>
              </div>

              {/* Research Protocol Notice */}
              <div
                style={{
                  background: 'var(--bg-base)',
                  borderRadius: 14,
                  padding: 24,
                  border: '1px solid var(--border)',
                }}
              >
                <div style={{ fontSize: '0.98rem', fontWeight: 800, color: '#fff', marginBottom: 8 }}>
                  Operational Screening Thresholds
                </div>
                <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
                  Acuity categorization: <strong>Low Risk (&lt;15%)</strong>, <strong>Moderate Risk (15%–35%)</strong>, and <strong>High Risk (&ge;35%)</strong>.
                </p>

                {/* Calibrated Interpretation Callout */}
                {(() => {
                  const scorePct = (result.score * 100).toFixed(1);
                  const foldElev = ((result.score * 100) / 7.27).toFixed(1);
                  const hasNotes = Boolean(
                    result.modalities_used?.includes('clinical_text') ||
                    (clinicalText && clinicalText.trim().length > 3)
                  );
                  return (
                    <div style={{ marginTop: 12, padding: '10px 14px', background: 'rgba(234, 179, 8, 0.08)', borderRadius: 8, border: '1px solid rgba(234, 179, 8, 0.25)', fontSize: '0.82rem', color: '#fde047', lineHeight: 1.5 }}>
                      <strong>Understanding Calibrated Acuity:</strong> Because background ICU sepsis prevalence is ~7.27%, this calibrated score of <strong>{scorePct}%</strong> represents a substantial <strong>{foldElev}× relative risk elevation over baseline population incidence</strong> ({hasNotes ? 'Multimodal: Vitals + Labs + Clinical Notes' : 'Structured Data Only: Vitals + Labs, Clinical Notes Omitted'}).
                    </div>
                  );
                })()}

                <div style={{ marginTop: 12, padding: '8px 12px', background: 'rgba(59, 130, 246, 0.08)', borderRadius: 8, border: '1px solid rgba(59, 130, 246, 0.2)', fontSize: '0.8rem', color: '#93c5fd' }}>
                  <strong>Active Architecture:</strong> {result.model || 'FT-Transformer + ClinicalBERT Multimodal Cross-Attention'}
                </div>
              </div>
            </div>

            {/* ============================================================
                EXPLAINABILITY: WHY DID THE MODEL PRODUCE THIS RESULT?
                ============================================================ */}
            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 26, marginBottom: 30 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
                <TrendingUp size={22} color="#38bdf8" />
                <h3 style={{ fontSize: '1.2rem', fontWeight: 900, margin: 0, color: '#fff' }}>
                  Why did the model produce this result?
                </h3>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 20 }}>
                {/* Structured Data Factors (SHAP) */}
                <div style={subCardStyle}>
                  <div style={{ fontSize: '0.94rem', fontWeight: 800, color: '#fff', marginBottom: 4 }}>
                    Structured Physiological Contributors (TreeSHAP)
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: 14 }}>
                    Exact mathematical feature attributions from the trained XGBoost booster:
                  </div>

                  {result.top_factors && result.top_factors.length > 0 ? (
                    <ShapChart features={result.top_factors} textTokens={result.token_attributions || []} />
                  ) : (
                    <div style={{ fontSize: '0.86rem', color: 'var(--text-muted)' }}>
                      No abnormal physiological deviation detected.
                    </div>
                  )}

                  <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 10, lineHeight: 1.4 }}>
                    Notice: Feature attributions represent mathematical model weights towards risk prediction; they do not imply direct biological causation.
                  </div>
                </div>

                {/* Clinical Text Signals (ClinicalBERT) */}
                <div style={subCardStyle}>
                  <div style={{ fontSize: '0.94rem', fontWeight: 800, color: '#fff', marginBottom: 4 }}>
                    {result.token_attributions && result.token_attributions.length > 0
                      ? 'Clinical Text Linguistic Signals (Bio_ClinicalBERT)'
                      : 'Submitted Clinical Note Preview'}
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: 14 }}>
                    {result.token_attributions && result.token_attributions.length > 0
                      ? 'Attended linguistic tokens derived from Riemann-sum Integrated Gradients:'
                      : 'Submitted clinical narrative (token-level attribution is not available for this assessment):'}
                  </div>

                  {clinicalText && clinicalText.trim() ? (
                    <div>
                      <div style={{ fontSize: '0.88rem', background: 'rgba(255,255,255,0.03)', padding: 14, borderRadius: 10, border: '1px solid var(--border)', lineHeight: 1.6 }}>
                        {clinicalText}
                      </div>

                      {(!result.token_attributions || result.token_attributions.length === 0) && (
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 8 }}>
                          Notice: Token-level attribution was not computed for this run. The text above is displayed as a reference note preview and is not a model explanation.
                        </div>
                      )}

                      {result.token_attributions && result.token_attributions.length > 0 && (
                        <div style={{ marginTop: 14 }}>
                          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 8 }}>
                            Top Attended Tokens (Integrated Gradients):
                          </div>
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                            {result.token_attributions.slice(0, 15).map((tok, idx) => (
                              <span
                                key={idx}
                                style={{
                                  padding: '4px 10px',
                                  borderRadius: 6,
                                  fontSize: '0.8rem',
                                  background: 'rgba(239, 68, 68, 0.15)',
                                  color: '#f87171',
                                  border: '1px solid rgba(239, 68, 68, 0.35)',
                                  fontWeight: 600,
                                }}
                              >
                                {tok.token?.replace('##', '')}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div style={{ fontSize: '0.86rem', color: 'var(--text-muted)', padding: '16px 0' }}>
                      No clinical notes provided for this patient. Modality-masking (`text_mask = 0`) was active; risk score was calculated exclusively from structured physiological vitals & labs.
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* ============================================================
                AI-GENERATED SBAR CLINICAL SUMMARY (2x2 Desktop Layout)
                ============================================================ */}
            {sbarReport && (
              <div style={{ borderTop: '1px solid var(--border)', paddingTop: 26, marginBottom: 26 }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <FileText size={22} color="#a855f7" />
                      <h3 style={{ fontSize: '1.2rem', fontWeight: 900, margin: 0, color: '#fff' }}>
                        AI-Generated SBAR Clinical Handover Report
                      </h3>
                    </div>
                    <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: 2 }}>
                      Generated from model outputs and submitted patient observations.
                    </div>
                  </div>

                  {/* Copy SBAR Action Button */}
                  <button
                    onClick={handleCopySbar}
                    style={{
                      background: copiedSbar ? 'rgba(16, 185, 129, 0.2)' : 'rgba(59, 130, 246, 0.15)',
                      color: copiedSbar ? '#34d399' : '#60a5fa',
                      border: copiedSbar ? '1px solid #10b981' : '1px solid rgba(59, 130, 246, 0.35)',
                      padding: '8px 16px',
                      borderRadius: 8,
                      fontSize: '0.86rem',
                      fontWeight: 700,
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      gap: 8,
                      transition: 'var(--transition)',
                    }}
                  >
                    {copiedSbar ? (
                      <>
                        <Check size={16} />
                        SBAR Copied!
                      </>
                    ) : (
                      <>
                        <Copy size={16} />
                        Copy SBAR Report
                      </>
                    )}
                  </button>
                </div>

                {/* 2-by-2 Grid Layout for SBAR */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: 18 }}>
                  {/* S — Situation */}
                  <div style={sbarCardStyle('#38bdf8')}>
                    <div style={{ fontSize: '0.88rem', fontWeight: 900, color: '#38bdf8', marginBottom: 8, letterSpacing: '0.04em' }}>
                      S — SITUATION (What is happening?)
                    </div>
                    <div style={{ fontSize: '0.9rem', color: 'var(--text-primary)', lineHeight: 1.6, whiteSpace: 'pre-line' }}>
                      {sbarReport.situation}
                    </div>
                  </div>

                  {/* B — Background */}
                  <div style={sbarCardStyle('#a855f7')}>
                    <div style={{ fontSize: '0.88rem', fontWeight: 900, color: '#a855f7', marginBottom: 8, letterSpacing: '0.04em' }}>
                      B — BACKGROUND (What information do we have?)
                    </div>
                    <div style={{ fontSize: '0.9rem', color: 'var(--text-primary)', lineHeight: 1.6, whiteSpace: 'pre-line' }}>
                      {sbarReport.background}
                    </div>
                  </div>

                  {/* A — Assessment */}
                  <div style={sbarCardStyle('#f59e0b')}>
                    <div style={{ fontSize: '0.88rem', fontWeight: 900, color: '#f59e0b', marginBottom: 8, letterSpacing: '0.04em' }}>
                      A — ASSESSMENT (What does the screening indicate?)
                    </div>
                    <div style={{ fontSize: '0.9rem', color: 'var(--text-primary)', lineHeight: 1.6, whiteSpace: 'pre-line' }}>
                      {sbarReport.assessment}
                    </div>
                  </div>

                  {/* R — Recommendation */}
                  <div style={sbarCardStyle('#10b981')}>
                    <div style={{ fontSize: '0.88rem', fontWeight: 900, color: '#10b981', marginBottom: 8, letterSpacing: '0.04em' }}>
                      R — RECOMMENDATION (What should happen next?)
                    </div>
                    <div style={{ fontSize: '0.9rem', color: 'var(--text-primary)', lineHeight: 1.6, whiteSpace: 'pre-line' }}>
                      {sbarReport.recommendation}
                    </div>
                  </div>
                </div>

                {/* WHAT DOES THIS REPORT MEAN? (Plain-English Explainer for Patients and Family) */}
                <div
                  style={{
                    marginTop: 22,
                    background: 'rgba(30, 41, 59, 0.7)',
                    borderRadius: 14,
                    border: '1px solid rgba(148, 163, 184, 0.25)',
                    padding: 22,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
                    <Info size={20} color="#38bdf8" />
                    <h4 style={{ fontSize: '1.05rem', fontWeight: 800, margin: 0, color: '#ffffff' }}>
                      What does this report mean?
                    </h4>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 14 }}>
                    <div style={{ background: 'rgba(15, 23, 42, 0.6)', padding: 14, borderRadius: 10, border: '1px solid rgba(255,255,255,0.05)' }}>
                      <div style={{ fontSize: '0.86rem', fontWeight: 800, color: '#38bdf8', marginBottom: 4 }}>
                        1. AI-Assisted Screening Alert
                      </div>
                      <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                        This is an automated screening calculation to help doctors and patients identify subtle signs of physical stress early.
                      </div>
                    </div>

                    <div style={{ background: 'rgba(15, 23, 42, 0.6)', padding: 14, borderRadius: 10, border: '1px solid rgba(255,255,255,0.05)' }}>
                      <div style={{ fontSize: '0.86rem', fontWeight: 800, color: '#f59e0b', marginBottom: 4 }}>
                        2. Not a Confirmed Diagnosis
                      </div>
                      <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                        This tool cannot diagnose sepsis or any medical condition. Only a qualified doctor or healthcare team can make a medical diagnosis.
                      </div>
                    </div>

                    <div style={{ background: 'rgba(15, 23, 42, 0.6)', padding: 14, borderRadius: 10, border: '1px solid rgba(255,255,255,0.05)' }}>
                      <div style={{ fontSize: '0.86rem', fontWeight: 800, color: '#a855f7', marginBottom: 4 }}>
                        3. Needs Doctor Interpretation
                      </div>
                      <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                        A healthcare professional must interpret this result alongside your actual physical symptoms, vital trends, and medical history.
                      </div>
                    </div>

                    <div style={{ background: 'rgba(15, 23, 42, 0.6)', padding: 14, borderRadius: 10, border: '1px solid rgba(255,255,255,0.05)' }}>
                      <div style={{ fontSize: '0.86rem', fontWeight: 800, color: '#10b981', marginBottom: 4 }}>
                        4. Low Score Is Not an Absolute Guarantee
                      </div>
                      <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                        A low score does not guarantee you are free from infection. If you feel noticeably unwell or your symptoms worsen, seek medical care right away.
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* SAFETY DISCLAIMER */}
            <div
              style={{
                marginTop: 24,
                padding: '14px 20px',
                borderRadius: 12,
                background: 'rgba(255, 255, 255, 0.03)',
                border: '1px solid var(--border)',
                display: 'flex',
                alignItems: 'center',
                gap: 14,
              }}
            >
              <ShieldAlert size={22} color="#94a3b8" />
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                <strong style={{ color: '#ffffff' }}>Investigational Research Notice:</strong> HealthGuard AI is an investigational screening prototype for research and college project demonstration. It has not been clinically validated and does not replace professional clinical judgment. Predictive scores and attributions reflect statistical patterns in hospital data and do not constitute a medical diagnosis or treatment prescription.
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

// ----------------------------------------------------
// COMPONENT STYLES
// ----------------------------------------------------
const cardStyle = {
  background: 'var(--bg-surface)',
  borderRadius: 16,
  border: '1px solid var(--border)',
  padding: 22,
};

const subCardStyle = {
  background: 'var(--bg-base)',
  borderRadius: 12,
  padding: 20,
  border: '1px solid var(--border)',
};

const sbarCardStyle = (borderColor) => ({
  background: 'var(--bg-base)',
  borderRadius: 12,
  padding: 20,
  border: '1px solid var(--border)',
  borderLeft: `4px solid ${borderColor}`,
});

const labelStyle = {
  fontSize: '0.82rem',
  fontWeight: 600,
  color: 'var(--text-secondary)',
  display: 'block',
  marginBottom: 6,
};

const inputStyle = (hasError) => ({
  width: '100%',
  padding: '9px 12px',
  borderRadius: 8,
  background: 'var(--bg-base)',
  border: hasError ? '1px solid #ef4444' : '1px solid var(--border)',
  color: '#ffffff',
  fontSize: '0.9rem',
});

const errorStyle = {
  fontSize: '0.78rem',
  color: '#f87171',
  marginTop: 4,
};

const toggleContainerStyle = {
  display: 'flex',
  background: 'var(--bg-base)',
  borderRadius: 8,
  padding: 3,
  border: '1px solid var(--border)',
};

const toggleButtonStyle = (isActive) => ({
  padding: '5px 12px',
  borderRadius: 6,
  fontSize: '0.78rem',
  background: isActive ? 'var(--primary)' : 'transparent',
  color: isActive ? '#fff' : 'var(--text-secondary)',
  border: 'none',
  cursor: 'pointer',
  fontWeight: 600,
});

const unitButtonStyle = (isActive) => ({
  background: isActive ? 'var(--primary)' : 'transparent',
  color: '#fff',
  border: 'none',
  fontSize: '0.74rem',
  borderRadius: 4,
  padding: '2px 6px',
  cursor: 'pointer',
  fontWeight: 600,
});

const uploadBoxStyle = {
  border: '2px dashed var(--border)',
  borderRadius: 12,
  padding: 20,
  textAlign: 'center',
  background: 'var(--bg-base)',
};

const statCardStyle = {
  background: 'var(--bg-surface)',
  padding: '12px 16px',
  borderRadius: 10,
  border: '1px solid var(--border)',
};

const statLabelStyle = {
  fontSize: '0.76rem',
  color: 'var(--text-muted)',
};

const statValueStyle = {
  fontSize: '0.94rem',
  fontWeight: 700,
  color: '#ffffff',
  marginTop: 3,
};
