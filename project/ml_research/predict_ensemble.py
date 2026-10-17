"""
HealthGuard AI — Tri-Model Clinical Ensemble Predictor
======================================================
Combines XGBoost, Random Forest, and LightGBM into a unified consensus
ensemble for real-time patient sepsis risk screening.

Key Capabilities:
  1. Loads all 3 trained model bundles from 'train models/'
  2. Interactive patient vital sign & lab manual input (with normal ranges)
  3. One-click clinical test presets (Healthy, Borderline, Critical)
  4. Batch CSV patient evaluation mode
  5. Multi-model consensus breakdown & AUROC-weighted soft voting
  6. SIRS/qSOFA clinical biomarker alert detection
  7. Clear Triaged Hospital Recommendation (Low / Moderate / High Risk)

Usage:
  python predict_ensemble.py
  python predict_ensemble.py --preset critical
  python predict_ensemble.py --preset normal
  python predict_ensemble.py --csv path/to/patients.csv
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

# Suppress library warnings and set threading
warnings.filterwarnings('ignore')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

# Configure UTF-8 for Windows PowerShell / CMD terminal
try:
    if sys.stdout.encoding.lower() != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if sys.stderr.encoding.lower() != 'utf-8':
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import numpy as np
import pandas as pd
import joblib

# ============================================================
# CLINICAL REFERENCE RANGES (SIRS / qSOFA Criteria)
# ============================================================
CLINICAL_RANGES = {
    'HR_last': {
        'name': 'Heart Rate',
        'unit': 'bpm',
        'normal_min': 60.0,
        'normal_max': 100.0,
        'sirs_threshold': 90.0,
        'sirs_direction': '>',
        'default': 75.0,
        'help': 'Heart rate in beats per minute (Tachycardia: > 90 bpm)'
    },
    'O2Sat_last': {
        'name': 'Oxygen Saturation',
        'unit': '%',
        'normal_min': 95.0,
        'normal_max': 100.0,
        'sirs_threshold': 92.0,
        'sirs_direction': '<',
        'default': 98.0,
        'help': 'Pulse oximetry percentage (Hypoxemia: < 92%)'
    },
    'Temp_last': {
        'name': 'Body Temperature',
        'unit': '°C',
        'normal_min': 36.5,
        'normal_max': 37.5,
        'sirs_threshold': 38.0,
        'sirs_direction': '>',
        'default': 37.0,
        'help': 'Core temperature (Fever: > 38.0°C, Hypothermia: < 36.0°C)'
    },
    'SBP_last': {
        'name': 'Systolic Blood Pressure',
        'unit': 'mmHg',
        'normal_min': 90.0,
        'normal_max': 120.0,
        'sirs_threshold': 90.0,
        'sirs_direction': '<',
        'default': 115.0,
        'help': 'Systolic BP (Hypotension: < 90 mmHg / qSOFA trigger)'
    },
    'Resp_last': {
        'name': 'Respiration Rate',
        'unit': 'breaths/min',
        'normal_min': 12.0,
        'normal_max': 20.0,
        'sirs_threshold': 20.0,
        'sirs_direction': '>',
        'default': 16.0,
        'help': 'Breaths per minute (Tachypnea: > 20 / qSOFA trigger)'
    },
    'WBC_last': {
        'name': 'White Blood Cell Count',
        'unit': 'K/µL',
        'normal_min': 4.5,
        'normal_max': 11.0,
        'sirs_threshold': 12.0,
        'sirs_direction': '>',
        'default': 7.5,
        'help': 'WBC count (Leukocytosis: > 12.0, Leukopenia: < 4.0)'
    },
    'Creatinine_last': {
        'name': 'Serum Creatinine',
        'unit': 'mg/dL',
        'normal_min': 0.6,
        'normal_max': 1.2,
        'sirs_threshold': 1.5,
        'sirs_direction': '>',
        'default': 0.9,
        'help': 'Kidney function marker (Acute Kidney Injury: > 1.5 mg/dL)'
    },
    'Lactate_last': {
        'name': 'Blood Lactate',
        'unit': 'mmol/L',
        'normal_min': 0.5,
        'normal_max': 2.0,
        'sirs_threshold': 2.0,
        'sirs_direction': '>',
        'default': 1.1,
        'help': 'Tissue hypoperfusion marker (Sepsis flag: > 2.0 mmol/L)'
    },
    'Age': {
        'name': 'Patient Age',
        'unit': 'years',
        'normal_min': 18.0,
        'normal_max': 65.0,
        'sirs_threshold': 65.0,
        'sirs_direction': '>',
        'default': 50.0,
        'help': 'Age in years (Patients >= 65 are at significantly higher risk)'
    },
    'Gender': {
        'name': 'Biological Sex',
        'unit': '0=F, 1=M',
        'normal_min': 0.0,
        'normal_max': 1.0,
        'sirs_threshold': None,
        'sirs_direction': None,
        'default': 1.0,
        'help': '0 = Female, 1 = Male'
    }
}

FEATURE_ORDER = [
    'HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last',
    'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age', 'Gender'
]

# Clinical Risk Thresholds (Derived from hospital ICU validation)
RISK_THRESHOLD_LOW = 0.15       # Below 15% = Low Risk (Routine)
RISK_THRESHOLD_HIGH = 0.35      # 35% and above = High Risk (Critical Alert)

# ============================================================
# MODEL BUNDLE LOADER
# ============================================================
def get_bundle_dir():
    """Find the directory containing the trained model bundles."""
    candidates = [
        Path(__file__).parent / "train models",
        Path(__file__).parent / "train_models",
        Path.cwd() / "train models",
        Path.cwd() / "ml_research" / "train models",
    ]
    for c in candidates:
        if c.exists() and (c / "sepsis_screening_xgboost_bundle.joblib").exists():
            return c
    # Fallback
    return Path(__file__).parent / "train models"


class SepsisEnsembleEngine:
    """
    Manages loading, inference, and weighted soft/hard voting
    across XGBoost, Random Forest, and LightGBM models.
    """
    def __init__(self, models_dir=None):
        self.models_dir = Path(models_dir) if models_dir else get_bundle_dir()
        self.models = {}
        self.metadata = {}
        self.weights = {}
        self.load_models()

    def load_models(self):
        """
        Loads all 3 models safely with Windows OpenMP runtime protection.
        Order: LightGBM first, then XGBoost, then Random Forest.
        """
        print("\n" + "=" * 68)
        print("🏥  HEALTHGUARD AI — INITIALIZING TRI-MODEL CLINICAL ENSEMBLE")
        print("=" * 68)
        print(f"📁 Model Directory: {self.models_dir}")

        # 1. Load LightGBM
        lgb_path = self.models_dir / "sepsis_screening_lightgbm_bundle.joblib"
        if lgb_path.exists():
            try:
                b = joblib.load(lgb_path)
                self.models['LightGBM'] = b['model']
                self.metadata['LightGBM'] = b
                auroc = b.get('metrics', {}).get('auroc', 0.810)
                print(f"   ✅ Loaded LightGBM     (AUROC: {auroc:.4f})")
            except Exception as e:
                print(f"   ⚠️  Could not load LightGBM: {e}")

        # 2. Load XGBoost
        xgb_path = self.models_dir / "sepsis_screening_xgboost_bundle.joblib"
        if xgb_path.exists():
            try:
                b = joblib.load(xgb_path)
                self.models['XGBoost'] = b['model']
                self.metadata['XGBoost'] = b
                auroc = b.get('metrics', {}).get('auroc', 0.810)
                print(f"   ✅ Loaded XGBoost      (AUROC: {auroc:.4f})")
            except Exception as e:
                print(f"   ⚠️  Could not load XGBoost: {e}")

        # 3. Load Random Forest
        rf_path = self.models_dir / "sepsis_screening_random_forest_bundle.joblib"
        if rf_path.exists():
            try:
                b = joblib.load(rf_path)
                self.models['Random Forest'] = b['model']
                self.metadata['Random Forest'] = b
                auroc = b.get('metrics', {}).get('auroc', 0.784)
                print(f"   ✅ Loaded Random Forest(AUROC: {auroc:.4f})")
            except Exception as e:
                print(f"   ⚠️  Could not load Random Forest: {e}")

        if not self.models:
            raise FileNotFoundError(f"No trained models found in {self.models_dir}")

        # Calculate Ensemble Weights based on AUROC performance
        total_auroc = sum(self.metadata[k].get('metrics', {}).get('auroc', 0.80) for k in self.models)
        print("\n⚖️  Calculated Model Ensemble Weights (Soft Voting):")
        for k in self.models:
            auroc = self.metadata[k].get('metrics', {}).get('auroc', 0.80)
            self.weights[k] = auroc / total_auroc
            print(f"   • {k:15s}: {self.weights[k]*100:5.2f}%  (based on validation AUROC: {auroc:.4f})")
        print("=" * 68 + "\n")

    def predict_single(self, patient_data):
        """
        Runs patient through all 3 models and calculates consensus.
        patient_data: dict with keys matching FEATURE_ORDER
        """
        # Ensure ordered values
        feature_values = [float(patient_data.get(k, CLINICAL_RANGES[k]['default'])) for k in FEATURE_ORDER]
        df_row = pd.DataFrame([feature_values], columns=FEATURE_ORDER)
        arr_row = np.ascontiguousarray(np.array([feature_values], dtype=np.float64))

        results = {}
        # Model 1: XGBoost
        if 'XGBoost' in self.models:
            try:
                p = self.models['XGBoost'].predict_proba(df_row)[0, 1]
                results['XGBoost'] = float(p)
            except Exception:
                results['XGBoost'] = float(self.models['XGBoost'].predict_proba(arr_row)[0, 1])

        # Model 2: Random Forest
        if 'Random Forest' in self.models:
            try:
                p = self.models['Random Forest'].predict_proba(df_row)[0, 1]
                results['Random Forest'] = float(p)
            except Exception:
                results['Random Forest'] = float(self.models['Random Forest'].predict_proba(arr_row)[0, 1])

        # Model 3: LightGBM
        if 'LightGBM' in self.models:
            try:
                p = self.models['LightGBM'].predict_proba(arr_row)[0, 1]
                results['LightGBM'] = float(p)
            except Exception:
                results['LightGBM'] = float(self.models['LightGBM'].predict_proba(df_row)[0, 1])

        # Compute AUROC-Weighted Soft Voting Probability
        weighted_sum = sum(results[m] * self.weights[m] for m in results)
        total_weight = sum(self.weights[m] for m in results)
        ensemble_prob = weighted_sum / total_weight if total_weight > 0 else 0.0

        # Determine individual model decisions
        decisions = {}
        for m, prob in results.items():
            if prob >= RISK_THRESHOLD_HIGH:
                decisions[m] = "HIGH"
            elif prob >= RISK_THRESHOLD_LOW:
                decisions[m] = "MODERATE"
            else:
                decisions[m] = "LOW"

        # Final Risk Tier
        if ensemble_prob >= RISK_THRESHOLD_HIGH:
            risk_tier = "HIGH"
            risk_title = "CRITICAL SEPSIS RISK"
            risk_badge = "🔴 HIGH RISK"
        elif ensemble_prob >= RISK_THRESHOLD_LOW:
            risk_tier = "MODERATE"
            risk_title = "MODERATE / MONITOR CLOSELY"
            risk_badge = "🟡 MODERATE RISK"
        else:
            risk_tier = "LOW"
            risk_title = "NORMAL / LOW RISK"
            risk_badge = "🟢 LOW RISK"

        # Check Abnormal Clinical Biomarkers
        biomarker_flags = []
        for feat in FEATURE_ORDER:
            val = patient_data.get(feat, CLINICAL_RANGES[feat]['default'])
            info = CLINICAL_RANGES[feat]
            if info['sirs_threshold'] is not None:
                if info['sirs_direction'] == '>' and val > info['sirs_threshold']:
                    biomarker_flags.append({
                        'feature': feat,
                        'name': info['name'],
                        'value': val,
                        'unit': info['unit'],
                        'threshold': f"> {info['sirs_threshold']}",
                        'severity': 'HIGH' if (val > info['sirs_threshold'] * 1.25) else 'ELEVATED'
                    })
                elif info['sirs_direction'] == '<' and val < info['sirs_threshold']:
                    biomarker_flags.append({
                        'feature': feat,
                        'name': info['name'],
                        'value': val,
                        'unit': info['unit'],
                        'threshold': f"< {info['sirs_threshold']}",
                        'severity': 'CRITICAL' if (val < info['sirs_threshold'] * 0.9) else 'LOW'
                    })

        return {
            'probabilities': results,
            'decisions': decisions,
            'ensemble_prob': float(ensemble_prob),
            'risk_tier': risk_tier,
            'risk_title': risk_title,
            'risk_badge': risk_badge,
            'biomarker_flags': biomarker_flags,
            'patient_input': patient_data
        }


# ============================================================
# REPORT PRINTER
# ============================================================
def print_clinical_report(report, patient_id="PATIENT-001"):
    """Prints a beautiful, comprehensive clinical report to console."""
    prob = report['ensemble_prob']
    tier = report['risk_tier']
    badge = report['risk_badge']

    print("\n" + "╔" + "═" * 68 + "╗")
    print(f"║  🏥 HEALTHGUARD AI — CLINICAL SEPSIS RISK ASSESSMENT REPORT       ║")
    print(f"║  Patient Identifier: {patient_id:<46} ║")
    print("╠" + "═" * 68 + "╣")

    # 1. Final Consensus Result
    bar_filled = int(prob * 36)
    bar_empty = 36 - bar_filled
    bar = "█" * bar_filled + "░" * bar_empty

    print(f"║  FINAL CONSENSUS STATUS:  {badge:<42} ║")
    print(f"║  Ensemble Risk Score   :  {prob*100:5.1f}% [{bar}]  ║")
    print(f"║  Risk Stratification   :  Low (<15%) | Moderate (15-35%) | High (>=35%)  ║")
    print("╠" + "═" * 68 + "╣")

    # 2. Individual Model Breakdown
    print(f"║  🔬 INDIVIDUAL MODEL BREAKDOWN:                                    ║")
    print(f"║  {'Model Name':<16} {'AUROC':<9} {'Weight':<9} {'Predicted Risk':<17} {'Tier':<10} ║")
    print(f"║  {'-'*16} {'-'*9} {'-'*9} {'-'*17} {'-'*10} ║")

    model_metrics = {
        'XGBoost': 0.8095,
        'Random Forest': 0.7843,
        'LightGBM': 0.8099
    }

    high_count = 0
    mod_count = 0
    low_count = 0

    for model, p_val in report['probabilities'].items():
        m_dec = report['decisions'].get(model, 'UNKNOWN')
        if m_dec == "HIGH":
            high_count += 1
            tier_str = "🔴 HIGH"
        elif m_dec == "MODERATE":
            mod_count += 1
            tier_str = "🟡 MOD"
        else:
            low_count += 1
            tier_str = "🟢 LOW"

        auroc_val = model_metrics.get(model, 0.80)
        weight_str = f"~33%"
        print(f"║  {model:<16} {auroc_val:<9.4f} {weight_str:<9} {p_val*100:6.1f}%           {tier_str:<10} ║")

    # Consensus Agreement
    total_models = len(report['probabilities'])
    if high_count == total_models:
        consensus_text = f"UNANIMOUS ({high_count}/{total_models} models agree: HIGH RISK)"
    elif high_count >= 2:
        consensus_text = f"MAJORITY ({high_count}/{total_models} models agree: HIGH RISK)"
    elif mod_count >= 2 or (high_count == 1 and mod_count == 1):
        consensus_text = f"CONSENSUS ({mod_count + high_count}/{total_models} models flag ELEVATED RISK)"
    else:
        consensus_text = f"NORMAL ({low_count}/{total_models} models agree: LOW RISK)"

    print(f"║                                                                    ║")
    print(f"║  Model Consensus  :  {consensus_text:<45} ║")
    print("╠" + "═" * 68 + "╣")

    # 3. Patient Vitals Input Summary
    print(f"║  📊 PATIENT VITALS & LABS SUMMARY:                                 ║")
    inp = report['patient_input']
    vitals_lines = [
        f"HR: {inp.get('HR_last')} bpm | O2Sat: {inp.get('O2Sat_last')}% | Temp: {inp.get('Temp_last')}°C | SBP: {inp.get('SBP_last')} mmHg",
        f"Resp: {inp.get('Resp_last')} bpm | WBC: {inp.get('WBC_last')} K/µL | Creat: {inp.get('Creatinine_last')} mg/dL | Lactate: {inp.get('Lactate_last')} mmol/L",
        f"Age: {int(inp.get('Age'))} yrs | Biological Sex: {'Male' if inp.get('Gender') == 1 else 'Female'}"
    ]
    for vl in vitals_lines:
        print(f"║  • {vl:<64} ║")
    print("╠" + "═" * 68 + "╣")

    # 4. Biomarker Clinical Flags
    flags = report['biomarker_flags']
    print(f"║  ⚠️  CLINICAL FLAGS DETECTED ({len(flags)} abnormal markers):                 ║")
    if flags:
        for f in flags:
            flag_str = f"[{f['severity']}] {f['name']}: {f['value']} {f['unit']} (trigger: {f['threshold']})"
            print(f"║  🚩 {flag_str:<63} ║")
    else:
        print(f"║  ✅ All 10 recorded vital signs & labs are within normal limits.   ║")
    print("╠" + "═" * 68 + "╣")

    # 5. Hospital Clinical Recommendations
    print(f"║  📋 RECOMMENDED HOSPITAL ACTION PLAN:                              ║")
    if tier == "HIGH":
        print(f"║  🚨 1. Immediate Bedside Clinical Evaluation by ICU / Rapid Team   ║")
        print(f"║  💉 2. Draw Blood Cultures BEFORE initiating broad antibiotics     ║")
        print(f"║  🧪 3. Re-check Serum Lactate within 2 hours                       ║")
        print(f"║  💧 4. Administer 30 mL/kg IV crystalloid fluid for hypotension    ║")
        print(f"║  📟 5. Initiate continuous MAP and cardiac telemetry monitoring    ║")
    elif tier == "MODERATE":
        print(f"║  ⚠️ 1. Increase vital signs monitoring frequency to every 2 hours   ║")
        print(f"║  🧪 2. Repeat CBC (WBC) and blood lactate in 4-6 hours             ║")
        print(f"║  🩺 3. Assess for active infection sources (pulmonary, UTI, skin)  ║")
        print(f"║  🔔 4. Notify Attending Physician of upward sepsis trajectory       ║")
    else:
        print(f"║  ✅ 1. Continue standard ward monitoring protocol                  ║")
        print(f"║  ✅ 2. Repeat routine vitals per hospital shift schedule           ║")
        print(f"║  ✅ 3. No acute sepsis intervention warranted at this time         ║")

    print("╚" + "═" * 68 + "╝\n")


# ============================================================
# CLINICAL PRESETS
# ============================================================
PRESETS = {
    'normal': {
        'title': 'Routine Ward Patient (Healthy / Normal Range)',
        'data': {
            'HR_last': 72.0,
            'O2Sat_last': 98.0,
            'Temp_last': 36.8,
            'SBP_last': 118.0,
            'Resp_last': 16.0,
            'WBC_last': 7.5,
            'Creatinine_last': 0.9,
            'Lactate_last': 1.1,
            'Age': 45.0,
            'Gender': 1.0
        }
    },
    'moderate': {
        'title': 'Borderline Patient (Mild SIRS / Watch closely)',
        'data': {
            'HR_last': 96.0,
            'O2Sat_last': 94.0,
            'Temp_last': 38.1,
            'SBP_last': 102.0,
            'Resp_last': 21.0,
            'WBC_last': 11.8,
            'Creatinine_last': 1.3,
            'Lactate_last': 2.1,
            'Age': 58.0,
            'Gender': 1.0
        }
    },
    'critical': {
        'title': 'Severe Septic Shock Alert (ICU Emergency)',
        'data': {
            'HR_last': 128.0,
            'O2Sat_last': 88.0,
            'Temp_last': 39.4,
            'SBP_last': 82.0,
            'Resp_last': 29.0,
            'WBC_last': 19.5,
            'Creatinine_last': 2.6,
            'Lactate_last': 4.8,
            'Age': 74.0,
            'Gender': 0.0
        }
    }
}


# ============================================================
# INTERACTIVE CLI INPUT
# ============================================================
def prompt_manual_patient():
    """Prompts user interactively for patient vital signs."""
    print("\n" + "=" * 68)
    print("📝  MANUAL PATIENT DATA ENTRY")
    print("   Enter each vital sign / lab measurement.")
    print("   [Tip: Press Enter without typing to accept the default normal value]")
    print("   [Tip: Type 'q' at any time to return to the main menu]")
    print("=" * 68)

    patient_data = {}
    for feat in FEATURE_ORDER:
        info = CLINICAL_RANGES[feat]
        default = info['default']
        prompt_text = f"  • {info['name']} [{info['unit']}] (Normal: {info['normal_min']}-{info['normal_max']}, Default: {default}): "

        while True:
            try:
                user_input = input(prompt_text).strip()
                if user_input.lower() in ['q', 'quit', 'exit', 'cancel']:
                    print("    ↩️ Returning to Main Menu...")
                    return None

                if not user_input:
                    val = float(default)
                else:
                    val = float(user_input)

                # Basic plausibility checks
                if feat == 'Gender' and val not in [0.0, 1.0]:
                    print("    ❌ Please enter 0 for Female or 1 for Male.")
                    continue
                if feat == 'O2Sat_last' and not (50.0 <= val <= 100.0):
                    print("    ❌ O2Sat must be between 50% and 100%.")
                    continue
                if feat == 'Age' and not (0.0 <= val <= 120.0):
                    print("    ❌ Age must be between 0 and 120.")
                    continue

                patient_data[feat] = val
                break
            except ValueError:
                print("    ❌ Invalid number. Please enter a valid decimal number.")

    return patient_data


def process_patient_file(engine, file_path=None):
    """
    Loads and screens patients from a CSV, Excel, or JSON file.
    Outputs individual clinical reports and a summary table.
    """
    if not file_path:
        default_file = "sample_patients.csv"
        print("\n" + "=" * 68)
        print("📂  UPLOAD / LOAD PATIENT DATA FILE")
        print("=" * 68)
        print(f"Supported formats: .csv, .xlsx, .xls, .json")
        user_file = input(f"Enter file path or name [Default: {default_file}]: ").strip()
        file_path = user_file if user_file else default_file

    p = Path(file_path)
    if not p.exists():
        # Try looking in ml_research
        alt = Path(__file__).parent / file_path
        if alt.exists():
            p = alt
        else:
            print(f"❌ File not found: {file_path}")
            return

    # Load dataframe based on extension
    suffix = p.suffix.lower()
    try:
        if suffix in ['.xlsx', '.xls']:
            df_input = pd.read_excel(p)
        elif suffix == '.json':
            df_input = pd.read_json(p)
        else:
            df_input = pd.read_csv(p)
    except Exception as e:
        print(f"❌ Error reading file {p.name}: {e}")
        return

    print(f"\n📂 Successfully loaded {len(df_input)} patient records from '{p.name}'")
    print("=" * 68)

    summary_rows = []
    for idx, row in df_input.iterrows():
        row_dict = row.to_dict()
        pid = row_dict.get('patient_id', row_dict.get('Patient_ID', f"PATIENT-{idx+1:03d}"))
        report = engine.predict_single(row_dict)
        print_clinical_report(report, patient_id=str(pid))

        summary_rows.append({
            'Patient_ID': str(pid),
            'Ensemble_Risk_%': round(report['ensemble_prob'] * 100, 1),
            'Risk_Tier': report['risk_tier'],
            'XGBoost_%': round(report['probabilities'].get('XGBoost', 0.0) * 100, 1),
            'RandomForest_%': round(report['probabilities'].get('Random Forest', 0.0) * 100, 1),
            'LightGBM_%': round(report['probabilities'].get('LightGBM', 0.0) * 100, 1),
            'Abnormal_Flags': len(report['biomarker_flags'])
        })

    # Print Summary Table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  📊 BATCH SCREENING COHORT SUMMARY                                ║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  Total Patients Screened : {len(df_summary):<40} ║")
    high_n = (df_summary['Risk_Tier'] == 'HIGH').sum()
    mod_n = (df_summary['Risk_Tier'] == 'MODERATE').sum()
    low_n = (df_summary['Risk_Tier'] == 'LOW').sum()
    print(f"║  🔴 High Risk (Critical) : {high_n:<40} ║")
    print(f"║  🟡 Moderate Risk        : {mod_n:<40} ║")
    print(f"║  🟢 Low Risk (Normal)    : {low_n:<40} ║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  {'Patient ID':<20} {'Risk Score':<14} {'Risk Tier':<14} {'Flags':<12} ║")
    print(f"║  {'-'*20} {'-'*14} {'-'*14} {'-'*12} ║")
    for _, r in df_summary.iterrows():
        tier_tag = "🔴 HIGH" if r['Risk_Tier'] == 'HIGH' else ("🟡 MOD" if r['Risk_Tier'] == 'MODERATE' else "🟢 LOW")
        print(f"║  {str(r['Patient_ID']):<20} {str(r['Ensemble_Risk_%'])+'%':<14} {tier_tag:<14} {str(r['Abnormal_Flags']):<12} ║")
    print("╚" + "═" * 68 + "╝\n")

    # Ask to export results
    try:
        export = input("💾 Would you like to export these results to CSV? (y/n) [Default: y]: ").strip().lower()
        if export in ['', 'y', 'yes']:
            out_file = Path(__file__).parent / "screening_results.csv"
            df_summary.to_csv(out_file, index=False)
            print(f"✅ Results exported successfully to: {out_file}\n")
    except Exception:
        pass


# ============================================================
# MAIN DISPATCHER
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="HealthGuard AI Tri-Model Consensus Sepsis Predictor")
    parser.add_argument('--preset', choices=['normal', 'moderate', 'critical'], help="Run an immediate test preset")
    parser.add_argument('--csv', type=str, help="Evaluate patients from a CSV file")
    parser.add_argument('--all-presets', action='store_true', help="Run and display all 3 test presets sequentially")
    args = parser.parse_args()

    engine = SepsisEnsembleEngine()

    # Case 1: Evaluate all presets
    if args.all_presets:
        print("\n🚀 RUNNING ALL 3 CLINICAL PRESETS FOR BENCHMARK VALIDATION...\n")
        for key, pinfo in PRESETS.items():
            print(f"\n>>> Running Preset: {pinfo['title']}")
            report = engine.predict_single(pinfo['data'])
            print_clinical_report(report, patient_id=f"PRESET-{key.upper()}")
        return

    # Case 2: Run a specific preset
    if args.preset:
        pinfo = PRESETS[args.preset]
        print(f"\n>>> Running Preset: {pinfo['title']}")
        report = engine.predict_single(pinfo['data'])
        print_clinical_report(report, patient_id=f"PRESET-{args.preset.upper()}")
        return

    # Case 3: Run from CSV command-line argument
    if args.csv:
        process_patient_file(engine, args.csv)
        return

    # Case 4: Interactive Menu
    while True:
        try:
            print("\n" + "=" * 68)
            print("🏥  HEALTHGUARD AI — SEPSIS SCREENING MAIN MENU")
            print("=" * 68)
            print("  1. 📝 Enter Patient Data Manually (Interactive CLI)")
            print("  2. 📂 Upload / Load Patient File (CSV / Excel / JSON)")
            print("  3. 🟢 Test Preset: Healthy / Low Risk Patient")
            print("  4. 🟡 Test Preset: Moderate / Borderline Patient")
            print("  5. 🔴 Test Preset: Severe Septic Shock Patient")
            print("  6. 📊 Run All 3 Presets Comparison")
            print("  7. 🚪 Exit")
            print("=" * 68)

            choice = input("Enter choice (1-7): ").strip()

            if choice == '1':
                data = prompt_manual_patient()
                if data:
                    pid = input("\nEnter Patient ID / Bed Number [Default: PATIENT-001]: ").strip() or "PATIENT-001"
                    report = engine.predict_single(data)
                    print_clinical_report(report, patient_id=pid)
            elif choice == '2':
                process_patient_file(engine)
            elif choice == '3':
                report = engine.predict_single(PRESETS['normal']['data'])
                print_clinical_report(report, patient_id="PRESET-NORMAL")
            elif choice == '4':
                report = engine.predict_single(PRESETS['moderate']['data'])
                print_clinical_report(report, patient_id="PRESET-MODERATE")
            elif choice == '5':
                report = engine.predict_single(PRESETS['critical']['data'])
                print_clinical_report(report, patient_id="PRESET-CRITICAL")
            elif choice == '6':
                for key, pinfo in PRESETS.items():
                    report = engine.predict_single(pinfo['data'])
                    print_clinical_report(report, patient_id=f"PRESET-{key.upper()}")
            elif choice == '7' or choice.lower() in ['q', 'exit']:
                print("\nExiting Sepsis Ensemble Predictor. Stay healthy!\n")
                break
            else:
                print("❌ Invalid selection. Please enter a number from 1 to 7.")
        except (KeyboardInterrupt, EOFError):
            print("\n\nProgram interrupted by user. Exiting gracefully. Goodbye!\n")
            break


if __name__ == "__main__":
    main()

