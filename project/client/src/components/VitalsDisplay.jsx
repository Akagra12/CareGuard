/* Extracted vitals/labs chip display */
export default function VitalsDisplay({ vitals = {} }) {
  const VITALS_META = {
    HR: { label: 'Heart Rate', unit: 'bpm', normal: [60, 100] },
    heartRate: { label: 'Heart Rate', unit: 'bpm', normal: [60, 100] },
    MAP: { label: 'MAP', unit: 'mmHg', normal: [70, 100] },
    SBP: { label: 'Systolic BP', unit: 'mmHg', normal: [90, 140] },
    bpSystolic: { label: 'Systolic BP', unit: 'mmHg', normal: [90, 140] },
    DBP: { label: 'Diastolic BP', unit: 'mmHg', normal: [60, 90] },
    bpDiastolic: { label: 'Diastolic BP', unit: 'mmHg', normal: [60, 90] },
    Temp: { label: 'Temperature', unit: '°F', normal: [97.0, 99.5] },
    temperature: { label: 'Temperature', unit: '°F', normal: [97.0, 99.5] },
    temp: { label: 'Temperature', unit: '°F', normal: [97.0, 99.5] },
    Resp: { label: 'Resp Rate', unit: '/min', normal: [12, 20] },
    respiratoryRate: { label: 'Resp Rate', unit: '/min', normal: [12, 20] },
    O2Sat: { label: 'SpO₂', unit: '%', normal: [95, 100] },
    spo2: { label: 'SpO₂', unit: '%', normal: [95, 100] },
    Creatinine: { label: 'Creatinine', unit: 'mg/dL', normal: [0.7, 1.3] },
    creatinine: { label: 'Creatinine', unit: 'mg/dL', normal: [0.7, 1.3] },
    WBC: { label: 'WBC (TLC)', unit: 'K/μL', normal: [4.0, 11.0] },
    wbc: { label: 'WBC (TLC)', unit: 'K/μL', normal: [4.0, 11.0] },
    hemoglobin: { label: 'Hemoglobin', unit: 'g/dL', normal: [13.0, 17.5] },
    hb: { label: 'Hemoglobin', unit: 'g/dL', normal: [13.0, 17.5] },
    platelets: { label: 'Platelet Count', unit: 'K/μL', normal: [150, 450] },
    rbc: { label: 'RBC Count', unit: 'M/μL', normal: [4.0, 5.5] },
    hematocrit: { label: 'Hematocrit (PCV)', unit: '%', normal: [38, 50] },
    Lactate: { label: 'Lactate', unit: 'mmol/L', normal: [0.5, 2] },
    lactate: { label: 'Lactate', unit: 'mmol/L', normal: [0.5, 2] },
    Glucose: { label: 'Glucose', unit: 'mg/dL', normal: [70, 140] },
    glucose: { label: 'Glucose', unit: 'mg/dL', normal: [70, 140] },
    pH: { label: 'pH', unit: '', normal: [7.35, 7.45] },
    BUN: { label: 'BUN', unit: 'mg/dL', normal: [7, 25] },
    bun: { label: 'BUN', unit: 'mg/dL', normal: [7, 25] },
  };

  const entries = Object.entries(vitals).filter(([, v]) => v !== null && v !== undefined && !isNaN(v));
  if (entries.length === 0) return null;

  return (
    <div>
      <div className="section-title">🩺 Extracted Clinical Values</div>
      <div className="vitals-grid">
        {entries.map(([key, val]) => {
          const meta = VITALS_META[key] || { label: key.replace(/_/g, ' '), unit: '', normal: null };
          const numVal = parseFloat(val);
          const isAbnormal = meta.normal && (numVal < meta.normal[0] || numVal > meta.normal[1]);
          return (
            <div key={key} className={`vital-chip ${isAbnormal ? 'abnormal' : ''}`}>
              <div className="vital-name">{meta.label}</div>
              <div className="vital-value">{isNaN(numVal) ? val : numVal.toFixed(1)}</div>
              <div className="vital-unit">{meta.unit} {isAbnormal ? '⚠️' : ''}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
