import os
import numpy as np
import pandas as pd
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

_metadata = None

def get_metadata():
    global _metadata
    if _metadata is None:
        meta_path = os.path.join(MODEL_DIR, 'model_metadata.pkl')
        if os.path.exists(meta_path):
            try:
                _metadata = joblib.load(meta_path)
            except Exception as e:
                print(f"[WARN] Failed to load model_metadata.pkl: {e}")
    return _metadata

# Human-readable labels for SHAP / explainability
FEATURE_LABELS = {
    'icu_hours': 'ICU Stay Duration',
    'HR_mean': 'Heart Rate (Mean)',
    'HR_min': 'Heart Rate (Min)',
    'HR_max': 'Heart Rate (Max)',
    'HR_last': 'Heart Rate',
    'HR_rising': 'Elevated Heart Rate (>100)',
    'O2Sat_mean': 'Oxygen Saturation (Mean)',
    'O2Sat_min': 'Oxygen Saturation (Min)',
    'O2Sat_last': 'Oxygen Saturation (SpO₂)',
    'O2Sat_declining': 'Low Oxygen Saturation (<95%)',
    'Temp_mean': 'Temperature (Mean)',
    'Temp_last': 'Body Temperature',
    'Temp_max': 'Peak Temperature',
    'SBP_mean': 'Systolic BP (Mean)',
    'SBP_last': 'Blood Pressure (Systolic)',
    'DBP_mean': 'Diastolic BP (Mean)',
    'DBP_last': 'Blood Pressure (Diastolic)',
    'MAP_mean': 'Mean Arterial Pressure',
    'Resp_mean': 'Respiratory Rate (Mean)',
    'Resp_last': 'Respiratory Rate',
    'WBC_last': 'White Blood Cells (WBC)',
    'WBC_mean': 'White Blood Cells (Mean)',
    'Creatinine_last': 'Serum Creatinine',
    'Creatinine_mean': 'Creatinine (Mean)',
    'Lactate_last': 'Blood Lactate Level',
    'Lactate_mean': 'Lactate (Mean)',
    'Platelets_last': 'Platelet Count',
    'Hgb_last': 'Hemoglobin Level',
    'ShockIndex': 'Shock Index (HR/SBP)',
    'qSOFA_resp': 'qSOFA Tachypnea (RR≥22)',
    'qSOFA_sbp': 'qSOFA Hypotension (SBP≤100)',
    'Age': 'Patient Age',
    'Age_over_65': 'Age over 65',
}

def build_feature_dataframe(vitals: dict, labs: dict, age: int = 50, gender: int = 1) -> pd.DataFrame:
    """
    Build 80-feature DataFrame matching model_metadata.pkl from raw vitals and labs.
    """
    meta = get_metadata()
    feature_names = meta.get('feature_names', []) if meta else []

    hr = vitals.get('heartRate', np.nan)
    sbp = vitals.get('bpSystolic', np.nan)
    dbp = vitals.get('bpDiastolic', np.nan)
    spo2 = vitals.get('spo2', np.nan)
    resp = vitals.get('respiratoryRate', np.nan)
    temp = vitals.get('temperature', np.nan)

    # Convert Fahrenheit to Celsius if needed
    if temp is not None and not np.isnan(temp) and temp > 50:
        temp = (temp - 32) * 5 / 9

    # Derived clinical metrics
    map_val = (2 * dbp + sbp) / 3 if (not np.isnan(dbp) and not np.isnan(sbp)) else np.nan
    shock_idx = (hr / sbp) if (not np.isnan(hr) and not np.isnan(sbp) and sbp > 0) else np.nan

    wbc = labs.get('wbc', np.nan)
    creat = labs.get('creatinine', np.nan)
    hgb = labs.get('hemoglobin', np.nan)
    plat = labs.get('platelets', np.nan)
    lactate = labs.get('lactate', np.nan)
    bun = labs.get('bun', np.nan)
    glucose = labs.get('glucose', np.nan)

    patient_age = age if age is not None else 50
    patient_gender = gender if gender is not None else 1

    fdict = {
        'icu_hours': 1.0,
        'HR_mean': hr, 'HR_min': hr, 'HR_max': hr, 'HR_std': 0.0, 'HR_last': hr, 'HR_delta': 0.0,
        'O2Sat_mean': spo2, 'O2Sat_min': spo2, 'O2Sat_max': spo2, 'O2Sat_std': 0.0, 'O2Sat_last': spo2, 'O2Sat_delta': 0.0,
        'Temp_mean': temp, 'Temp_min': temp, 'Temp_max': temp, 'Temp_std': 0.0, 'Temp_last': temp, 'Temp_delta': 0.0,
        'SBP_mean': sbp, 'SBP_min': sbp, 'SBP_max': sbp, 'SBP_std': 0.0, 'SBP_last': sbp, 'SBP_delta': 0.0,
        'MAP_mean': map_val, 'MAP_min': map_val, 'MAP_max': map_val, 'MAP_std': 0.0, 'MAP_last': map_val, 'MAP_delta': 0.0,
        'Resp_mean': resp, 'Resp_min': resp, 'Resp_max': resp, 'Resp_std': 0.0, 'Resp_last': resp, 'Resp_delta': 0.0,
        'WBC_last': wbc, 'WBC_mean': wbc,
        'Creatinine_last': creat, 'Creatinine_mean': creat,
        'Hgb_last': hgb, 'Hgb_mean': hgb,
        'Platelets_last': plat, 'Platelets_mean': plat,
        'BUN_last': bun, 'BUN_mean': bun,
        'Glucose_last': glucose, 'Glucose_mean': glucose,
        'Bilirubin_total_last': np.nan, 'Bilirubin_total_mean': np.nan,
        'Calcium_last': np.nan, 'Calcium_mean': np.nan,
        'Potassium_last': np.nan, 'Potassium_mean': np.nan,
        'pH_last': np.nan, 'pH_mean': np.nan,
        'Age': patient_age, 'Gender': patient_gender,
        'ShockIndex': shock_idx,
        'missing_rate': 0.3,
        'DBP_mean': dbp, 'DBP_min': dbp, 'DBP_max': dbp, 'DBP_std': 0.0, 'DBP_last': dbp, 'DBP_delta': 0.0,
        'Lactate_last': lactate, 'Lactate_mean': lactate,
        'TroponinI_last': np.nan, 'TroponinI_mean': np.nan,
        'qSOFA_resp': 1.0 if (not np.isnan(resp) and resp >= 22) else 0.0,
        'qSOFA_sbp': 1.0 if (not np.isnan(sbp) and sbp <= 100) else 0.0,
        'HR_range': 0.0, 'SBP_range': 0.0, 'Resp_range': 0.0, 'O2Sat_range': 0.0,
        'O2Sat_declining': 1.0 if (not np.isnan(spo2) and spo2 < 95) else 0.0,
        'HR_rising': 1.0 if (not np.isnan(hr) and hr > 100) else 0.0,
        'Age_over_65': 1.0 if patient_age > 65 else 0.0
    }

    if feature_names:
        row = [fdict.get(fn, np.nan) for fn in feature_names]
        return pd.DataFrame([row], columns=feature_names)
    else:
        return pd.DataFrame([fdict])
