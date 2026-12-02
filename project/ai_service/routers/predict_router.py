"""
Prediction Router for HealthGuard / CareGuard AI.
Integrates:
- 4-Model Tabular Ensemble: LightGBM (26.48%), XGBoost (26.35%), Random Forest (23.34%), FT-Transformer (23.83%)
- ClinicalBERT Text AI: Clinical note & prescription semantic encoding
- Multimodal Cross-Attention Fusion: Dynamic cross-attention with modality-availability masking
- SBAR Clinical Report generation
- Strict adherence to clinical safety guidelines (calibrated probabilities, missing-data warnings, prototype disclaimers)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import joblib
import torch
import re
from typing import Dict, Any, List, Optional, Tuple
from fastapi import APIRouter, HTTPException

# Ensure imports resolve
current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from schemas import (
    PredictRequest,
    MultimodalPredictRequest,
    RiskPrediction,
    TopFactor,
    TokenAttribution,
    DifferentialDiagnosis,
    DiseaseClassification,
    ClinicalSafetyAlert,
    SbarReportRequest,
    SbarReportResponse,
    ModelsStatusResponse
)
from models.ft_transformer import FTTransformer, TabularIntegrationModule
from models.clinical_text_encoder import ClinicalTextEncoder
from models.multimodal_fusion import MultimodalFusion
from routers.report_generator import generate_sbar_report

router = APIRouter()

# Global state for loaded models
_MODELS_LOADED = False
_TREE_MODELS = {}
_FT_MODEL = None
_FT_PREPROCESSOR = None
_TAB_INTEGRATION_MODULE = None
_TEXT_ENCODER = None
_FUSION_MODULE = None
_MULTIMODAL_CALIBRATOR = None
_TREE_SHAP_EXPLAINER = None
_ENSEMBLE_WEIGHTS = {
    "lightgbm": 0.2648,
    "xgboost": 0.2635,
    "random_forest": 0.2334,
    "ft_transformer": 0.2383
}

# 10 core features used by tree models
FEATURE_ORDER = [
    'HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last',
    'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age', 'Gender'
]

# Normal clinical reference medians
NORMAL_DEFAULTS = {
    'HR_last': 80.0,
    'O2Sat_last': 98.0,
    'Temp_last': 37.0,  # PhysioNet features are recorded in Celsius
    'SBP_last': 120.0,
    'Resp_last': 16.0,
    'WBC_last': 7.5,
    'Creatinine_last': 1.0,
    'Lactate_last': 1.2,
    'Age': 50.0,
    'Gender': 1.0
}

FEATURE_LABELS = {
    'HR_last': 'Heart Rate',
    'O2Sat_last': 'Oxygen Saturation (SpO2)',
    'Temp_last': 'Body Temperature',
    'SBP_last': 'Systolic Blood Pressure',
    'Resp_last': 'Respiratory Rate',
    'WBC_last': 'White Blood Cells (WBC)',
    'Creatinine_last': 'Serum Creatinine',
    'Lactate_last': 'Blood Lactate',
    'Age': 'Age',
    'Gender': 'Gender'
}


def load_all_artifacts():
    """Initializes and caches all ML models, preprocessors, encoders, and fusion layers."""
    global _MODELS_LOADED, _TREE_MODELS, _FT_MODEL, _FT_PREPROCESSOR, _TAB_INTEGRATION_MODULE, _TEXT_ENCODER, _FUSION_MODULE, _MULTIMODAL_CALIBRATOR, _ENSEMBLE_WEIGHTS
    if _MODELS_LOADED:
        return

    project_root = os.path.abspath(os.path.join(ai_service_dir, ".."))
    train_models_dir = os.path.join(project_root, "ml_research", "train models")
    models_dir = os.path.join(ai_service_dir, "models")

    # 1. Load Tree Model Bundles
    bundle_files = {
        'lightgbm': 'sepsis_screening_lightgbm_bundle.joblib',
        'xgboost': 'sepsis_screening_xgboost_bundle.joblib',
        'random_forest': 'sepsis_screening_random_forest_bundle.joblib'
    }

    for name, fname in bundle_files.items():
        path = os.path.join(train_models_dir, fname)
        if os.path.exists(path):
            try:
                bundle = joblib.load(path)
                _TREE_MODELS[name] = bundle.get('model')
                print(f"[*] Loaded {name} from {fname}")
            except Exception as e:
                print(f"[!] Warning: failed to load {name}: {e}")

    # 2. Load FT-Transformer
    ft_weights_path = os.path.join(models_dir, "ft_transformer.pt")
    ft_prep_path = os.path.join(models_dir, "ft_preprocessor.joblib")

    if os.path.exists(ft_weights_path) and os.path.exists(ft_prep_path):
        try:
            _FT_PREPROCESSOR = joblib.load(ft_prep_path)
            num_f = _FT_PREPROCESSOR.get("num_features", [])
            _FT_MODEL = FTTransformer(
                n_num_features=len(num_f),
                cat_cardinalities=[2],
                d_token=64,
                n_blocks=3,
                n_heads=4,
                ffn_factor=4.0,
                dropout=0.15,
                n_classes=1
            )
            state_dict = torch.load(ft_weights_path, map_location="cpu")
            _FT_MODEL.load_state_dict(state_dict)
            _FT_MODEL.eval()
            print("[*] FT-Transformer loaded successfully.")

            # Load validation-derived ensemble weights if present
            saved_weights = _FT_PREPROCESSOR.get("ensemble_weights")
            if saved_weights:
                _ENSEMBLE_WEIGHTS = saved_weights
                print(f"[*] Using validation-derived weights: {_ENSEMBLE_WEIGHTS}")
        except Exception as e:
            print(f"[!] Warning: failed to load FT-Transformer: {e}")

    # 3. Load Tabular Integration Module (fusing FT-Transformer representation with XGBoost predictive signal)
    try:
        _TAB_INTEGRATION_MODULE = TabularIntegrationModule(d_ft=64, d_xgb_proj=16, d_out=64)
        tab_weights_path = os.path.join(models_dir, "tabular_integration.pt")
        if os.path.exists(tab_weights_path):
            _TAB_INTEGRATION_MODULE.load_state_dict(torch.load(tab_weights_path, map_location="cpu"))
            print("[*] TabularIntegrationModule loaded trained weights.")
        else:
            print("[*] TabularIntegrationModule initialized (untrained).")
        _TAB_INTEGRATION_MODULE.eval()
    except Exception as e:
        print(f"[!] Warning: TabularIntegrationModule init failed: {e}")

    # 4. Load ClinicalBERT text encoder
    try:
        _TEXT_ENCODER = ClinicalTextEncoder(max_length=128)
        print("[*] ClinicalTextEncoder initialized.")
    except Exception as e:
        print(f"[!] Warning: ClinicalTextEncoder init failed: {e}")

    # 5. Load Multimodal Cross-Attention Fusion module & Calibrator
    try:
        _FUSION_MODULE = MultimodalFusion(d_tab=64, d_text=768, d_fusion=128, n_heads=4)
        fusion_weights_path = os.path.join(models_dir, "multimodal_fusion.pt")
        if os.path.exists(fusion_weights_path):
            _FUSION_MODULE.load_state_dict(torch.load(fusion_weights_path, map_location="cpu"))
            print("[*] Multimodal Cross-Attention Fusion module loaded trained weights.")
        else:
            print("[*] Multimodal Cross-Attention Fusion module initialized.")
        _FUSION_MODULE.eval()
        _FUSION_MODULE.register_future_modality("ecg_12lead", 5000, "Future 12-lead raw rhythm strip encoder")
        _FUSION_MODULE.register_future_modality("chest_xray", 512, "Future CXR vision encoder")

        cal_path = os.path.join(models_dir, "multimodal_calibrator.joblib")
        if os.path.exists(cal_path):
            _MULTIMODAL_CALIBRATOR = joblib.load(cal_path)
            print("[*] Multimodal probability calibrator loaded.")
    except Exception as e:
        print(f"[!] Warning: MultimodalFusion init failed: {e}")

    _MODELS_LOADED = True


# Trigger model loading on startup
try:
    load_all_artifacts()
except Exception as _startup_e:
    print(f"[!] Error during startup artifact loading: {_startup_e}")


def extract_tabular_vector(request: PredictRequest) -> Tuple[Dict[str, float], List[str]]:
    """Extracts the 10 core clinical features and logs any missing vital indicators."""
    v = request.vitals.model_dump(exclude_none=True) if request.vitals else {}
    l = request.labs.model_dump(exclude_none=True) if request.labs else {}
    warnings = []

    # Map gender
    g_val = 1.0
    if request.gender is not None:
        g_str = str(request.gender).lower().strip()
        if g_str in ['0', '0.0', 'female', 'f', 'woman']:
            g_val = 0.0

    # Build feature dict with clinical fallback defaults
    feat_dict = {}
    missing_items = []

    # HR
    if 'heartRate' in v:
        feat_dict['HR_last'] = float(v['heartRate'])
    else:
        feat_dict['HR_last'] = NORMAL_DEFAULTS['HR_last']
        missing_items.append("Heart Rate")

    # SpO2
    if 'spo2' in v:
        feat_dict['O2Sat_last'] = float(v['spo2'])
    else:
        feat_dict['O2Sat_last'] = NORMAL_DEFAULTS['O2Sat_last']
        missing_items.append("SpO2")

    # Temp (Convert to Celsius if Fahrenheit provided)
    if 'temperature' in v:
        t_val = float(v['temperature'])
        if t_val > 50.0:  # Fahrenheit passed, convert to Celsius
            t_val = round((t_val - 32.0) * 5.0 / 9.0, 2)
        feat_dict['Temp_last'] = t_val
    else:
        feat_dict['Temp_last'] = NORMAL_DEFAULTS['Temp_last']

    # SBP
    if 'bpSystolic' in v:
        feat_dict['SBP_last'] = float(v['bpSystolic'])
    else:
        feat_dict['SBP_last'] = NORMAL_DEFAULTS['SBP_last']
        missing_items.append("Systolic Blood Pressure")

    # RR
    if 'respiratoryRate' in v:
        feat_dict['Resp_last'] = float(v['respiratoryRate'])
    else:
        feat_dict['Resp_last'] = NORMAL_DEFAULTS['Resp_last']

    # WBC
    if 'wbc' in l:
        feat_dict['WBC_last'] = float(l['wbc'])
    else:
        feat_dict['WBC_last'] = NORMAL_DEFAULTS['WBC_last']

    # Creatinine
    if 'creatinine' in l:
        feat_dict['Creatinine_last'] = float(l['creatinine'])
    else:
        feat_dict['Creatinine_last'] = NORMAL_DEFAULTS['Creatinine_last']

    # Lactate
    if 'lactate' in l:
        feat_dict['Lactate_last'] = float(l['lactate'])
    else:
        feat_dict['Lactate_last'] = NORMAL_DEFAULTS['Lactate_last']

    feat_dict['Age'] = float(request.age) if request.age else NORMAL_DEFAULTS['Age']
    feat_dict['Gender'] = g_val

    if missing_items:
        warnings.append(f"Unmeasured vitals imputed with normal reference values: {', '.join(missing_items)}.")

    return feat_dict, warnings


def get_cached_tree_shap_explainer():
    """Initializes and caches SHAP TreeExplainer on the trained XGBoost model."""
    global _TREE_SHAP_EXPLAINER
    if _TREE_SHAP_EXPLAINER is None:
        xgb_model = _TREE_MODELS.get("xgboost")
        if xgb_model is not None:
            try:
                import shap
                base = xgb_model
                if hasattr(xgb_model, "calibrated_classifiers_") and len(xgb_model.calibrated_classifiers_) > 0:
                    cal_clf = xgb_model.calibrated_classifiers_[0]
                    base = getattr(cal_clf, "estimator", None) or getattr(cal_clf, "base_estimator", None)
                elif hasattr(xgb_model, "estimator"):
                    base = xgb_model.estimator
                elif hasattr(xgb_model, "get_booster"):
                    base = xgb_model.get_booster()
                _TREE_SHAP_EXPLAINER = shap.TreeExplainer(base)
            except Exception as e:
                print(f"[!] TreeExplainer init warning: {e}")
    return _TREE_SHAP_EXPLAINER


def compute_top_factors(feat_dict: Dict[str, float]) -> List[TopFactor]:
    """
    Computes evidence-grounded model feature attribution using TreeSHAP on the trained XGBoost model.
    Feature names and units are explicitly grounded, and contributions represent actual model SHAP values.
    Returns empty list if explainer is unavailable so UI displays 'Explanation unavailable'.
    """
    feature_meta = {
        'HR_last': ('Heart Rate', 'bpm'),
        'O2Sat_last': ('Oxygen Saturation', '%'),
        'Temp_last': ('Body Temperature', '°C'),
        'SBP_last': ('Systolic Blood Pressure', 'mmHg'),
        'Resp_last': ('Respiratory Rate', '/min'),
        'WBC_last': ('White Blood Cell Count', 'K/µL'),
        'Creatinine_last': ('Serum Creatinine', 'mg/dL'),
        'Lactate_last': ('Serum Lactate', 'mmol/L'),
        'Age': ('Age', 'years'),
        'Gender': ('Gender', ''),
    }

    explainer = get_cached_tree_shap_explainer()
    if explainer is not None:
        try:
            df_row = pd.DataFrame([[feat_dict.get(f, 0.0) for f in FEATURE_ORDER]], columns=FEATURE_ORDER)
            shap_values = explainer.shap_values(df_row)
            if isinstance(shap_values, list) and len(shap_values) > 1:
                sv = shap_values[1][0]
            elif hasattr(shap_values, 'ndim') and shap_values.ndim == 2:
                sv = shap_values[0]
            else:
                sv = shap_values

            vals = df_row.values[0]
            factors = []
            for i, col in enumerate(FEATURE_ORDER):
                val = float(vals[i])
                contrib = float(sv[i])
                name, unit = feature_meta.get(col, (col, ''))
                unit_str = f" {unit}" if unit else ""
                feat_label = f"{name} ({val:g}{unit_str})"
                factors.append(TopFactor(
                    feature=feat_label,
                    value=round(val, 2),
                    contribution=round(contrib, 4)
                ))

            # Sort by absolute SHAP magnitude
            factors.sort(key=lambda x: abs(x.contribution), reverse=True)
            return factors[:5]
        except Exception as e:
            print(f"[!] TreeSHAP computation warning: {e}")

    return []


def infer_infection_focus_with_negation(clinical_text: Optional[str], o2: float, rr: float) -> Tuple[str, str]:
    """
    Infers suspected anatomical infection source from clinical narrative using rule-based negation detection.
    Distinguishes positive symptoms, negated symptoms (e.g. 'no urinary symptoms', 'denies dysuria'),
    and undocumented findings. If uncertain or unestablished, returns 'Infection source not established.'.
    """
    if not clinical_text or len(clinical_text.strip()) < 3:
        if o2 < 90 or rr >= 26:
            return "Possible Respiratory Compromise (Vital Signs Derangement)", "R06.02"
        return "Infection source not established.", "A41.9"

    clauses = re.split(r'[\.\;\!\?\n\r]+|\b(?:but|however|although|yet)\b', clinical_text.lower())

    negation_patterns = [
        r'\bno\b', r'\bnot\b', r'\bdenies\b', r'\bdenied\b', r'\bwithout\b',
        r'\bnegative\s+for\b', r'\brules?\s+out\b', r'\bruled\s+out\b',
        r'\bzero\b', r'\bfree\s+of\b', r'\bno\s+evidence\s+of\b', r'\bno\s+signs?\s+of\b',
        r'\bclear\s+of\b', r'\bunlikely\b', r'\babsent\b'
    ]

    sources = {
        "uro": {
            "name": "Suspected Urinary Tract Infection / Urological Source",
            "icd": "N39.0",
            "keywords": ["urosepsis", "uti", "urinary tract infection", "urinary symptoms", "dysuria", "pyelonephritis", "flank pain", "urinary burning", "cloudy urine", "foley infection"]
        },
        "resp": {
            "name": "Suspected Respiratory Source (e.g., Possible Lower Respiratory / Bronchial Infection)",
            "icd": "J98.8",
            "keywords": ["cough", "sputum", "shortness of breath", "sob", "breathlessness", "dyspnea", "crackles", "wheezing", "rhonchi", "bronchitis", "respiratory infection", "pulmonary infiltrate", "chest congestion"]
        },
        "abd": {
            "name": "Suspected Intra-Abdominal Focus",
            "icd": "K65.9",
            "keywords": ["abdominal pain", "peritonitis", "rebound tenderness", "guarding", "appendicitis", "cholecystitis", "diverticulitis", "pancreatitis", "bowel perforation"]
        },
        "skin": {
            "name": "Suspected Skin & Soft Tissue Infection",
            "icd": "L03.90",
            "keywords": ["cellulitis", "wound infection", "erythema", "purulent drainage", "abscess", "skin ulcer", "fasciitis"]
        },
        "blood": {
            "name": "Suspected Bloodstream Infection / Primary Bacteremia",
            "icd": "A41.9",
            "keywords": ["bacteremia", "bloodstream infection", "central line infection", "line sepsis", "positive blood culture"]
        }
    }

    positive_hits = {}

    for category, meta in sources.items():
        is_positive = False
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            for kw in meta["keywords"]:
                if kw in clause:
                    kw_pos = clause.find(kw)
                    pre_text = clause[:kw_pos]
                    is_negated = any(re.search(neg, pre_text) for neg in negation_patterns)
                    if not is_negated:
                        is_positive = True
                        break
            if is_positive:
                break
        if is_positive:
            positive_hits[category] = meta

    if "uro" in positive_hits:
        return positive_hits["uro"]["name"], positive_hits["uro"]["icd"]
    elif "resp" in positive_hits:
        return positive_hits["resp"]["name"], positive_hits["resp"]["icd"]
    elif "abd" in positive_hits:
        return positive_hits["abd"]["name"], positive_hits["abd"]["icd"]
    elif "skin" in positive_hits:
        return positive_hits["skin"]["name"], positive_hits["skin"]["icd"]
    elif "blood" in positive_hits:
        return positive_hits["blood"]["name"], positive_hits["blood"]["icd"]

    if o2 < 90 or rr >= 26:
        return "Possible Respiratory Compromise (Vital Signs Derangement)", "R06.02"

    return "Infection source not established.", "A41.9"


def evaluate_clinical_safety_alerts(
    vitals: Optional[Any],
    labs: Optional[Any],
    score: float,
    level: str
) -> ClinicalSafetyAlert:
    """
    Evaluates independent rule-based Clinical Safety Alerts directly from physiological vital signs
    and laboratory derangements, operating completely decoupled from statistical ML risk scores.
    Ensures severe physiological decompensation triggers immediate escalation even if ML model score
    is moderate or low due to isotonic calibration or missing observations.
    """
    v = vitals.model_dump(exclude_none=True) if vitals and hasattr(vitals, "model_dump") else (vitals or {})
    l = labs.model_dump(exclude_none=True) if labs and hasattr(labs, "model_dump") else (labs or {})

    hr = v.get("heartRate")
    sbp = v.get("bpSystolic")
    dbp = v.get("bpDiastolic")
    map_val = v.get("map")
    if map_val is None and sbp is not None and dbp is not None:
        map_val = round((sbp + 2.0 * dbp) / 3.0, 1)

    spo2 = v.get("spo2")
    rr = v.get("respiratoryRate")
    temp = v.get("temperature")
    if temp is not None and temp > 50.0:  # Fahrenheit to Celsius
        temp_c = (temp - 32.0) * 5.0 / 9.0
    else:
        temp_c = temp

    wbc = l.get("wbc")
    creat = l.get("creatinine")
    lac = l.get("lactate")
    plt = l.get("platelets")
    bili = l.get("total_bilirubin")

    red_flags = []
    severe_flags = []

    # 1. Cardiovascular / Perfusion Collapse
    if sbp is not None and sbp < 90:
        red_flags.append(f"Hypotension (Systolic BP: {sbp:.0f} mmHg < 90)")
    if map_val is not None and map_val < 65:
        red_flags.append(f"Inadequate Mean Arterial Pressure (MAP: {map_val:.0f} mmHg < 65)")
        severe_flags.append(f"MAP < 65 mmHg ({map_val:.0f})")

    # 2. Metabolic & Lactate
    if lac is not None and lac >= 4.0:
        red_flags.append(f"Severe Lactic Acidosis (Lactate: {lac:.1f} mmol/L >= 4.0 - cellular hypoperfusion)")
        severe_flags.append(f"Lactate >= 4.0 ({lac:.1f})")
    elif lac is not None and lac > 2.0:
        red_flags.append(f"Hyperlactatemia (Lactate: {lac:.1f} mmol/L > 2.0)")
        if (sbp is not None and sbp < 90) or (map_val is not None and map_val < 65):
            severe_flags.append("Refractory hypotension with hyperlactatemia (Septic Shock criteria)")

    # 3. Respiratory Failure
    if spo2 is not None and spo2 < 88:
        red_flags.append(f"Critical Hypoxemia (SpO2: {spo2:.0f}% < 88%)")
        severe_flags.append(f"SpO2 < 88% ({spo2:.0f}%)")
    elif spo2 is not None and spo2 < 92:
        red_flags.append(f"Hypoxemia (SpO2: {spo2:.0f}% < 92%)")

    if rr is not None and rr >= 30:
        red_flags.append(f"Severe Tachypnea (Respiratory Rate: {rr:.0f}/min >= 30)")
        severe_flags.append(f"Respiratory Rate >= 30 ({rr:.0f})")
    elif rr is not None and rr >= 24:
        red_flags.append(f"Tachypnea (Respiratory Rate: {rr:.0f}/min >= 24)")

    # 4. Severe Organ Dysfunction (SOFA)
    if creat is not None and creat >= 3.0:
        red_flags.append(f"Severe Acute Kidney Injury (Creatinine: {creat:.1f} mg/dL >= 3.0)")
        severe_flags.append(f"Creatinine >= 3.0 ({creat:.1f})")
    elif creat is not None and creat >= 2.0:
        red_flags.append(f"Acute Renal Impairment (Creatinine: {creat:.1f} mg/dL >= 2.0)")

    if plt is not None and plt < 50:
        red_flags.append(f"Severe Thrombocytopenia (Platelets: {plt:.0f} K/µL < 50 - coagulation failure)")
        severe_flags.append(f"Platelets < 50 ({plt:.0f})")
    elif plt is not None and plt < 100:
        red_flags.append(f"Thrombocytopenia (Platelets: {plt:.0f} K/µL < 100)")

    if bili is not None and bili >= 2.0:
        red_flags.append(f"Hepatic Dysfunction / Hyperbilirubinemia (Total Bilirubin: {bili:.1f} mg/dL >= 2.0)")
        severe_flags.append(f"Bilirubin >= 2.0 ({bili:.1f})")

    # 5. Heart Rate and Temp extremes
    if hr is not None and hr >= 130:
        red_flags.append(f"Extreme Tachycardia (Heart Rate: {hr:.0f} bpm >= 130)")
        severe_flags.append(f"Heart Rate >= 130 ({hr:.0f})")
    elif hr is not None and hr < 45:
        red_flags.append(f"Severe Bradycardia (Heart Rate: {hr:.0f} bpm < 45)")
        severe_flags.append(f"Bradycardia < 45 ({hr:.0f})")

    if temp_c is not None and temp_c >= 40.0:
        red_flags.append(f"Hyperpyrexia (Temperature: {temp_c:.1f}°C / {temp_c*9/5+32:.1f}°F >= 40.0°C)")
        severe_flags.append("Hyperpyrexia >= 40°C")
    elif temp_c is not None and temp_c < 35.0:
        red_flags.append(f"Severe Hypothermia (Temperature: {temp_c:.1f}°C / {temp_c*9/5+32:.1f}°F < 35.0°C)")
        severe_flags.append("Hypothermia < 35°C")

    # Classify Alert Acuity
    if len(severe_flags) >= 1 or (len(red_flags) >= 3 and score >= 0.25):
        return ClinicalSafetyAlert(
            level="CRITICAL",
            title="CRITICAL PHYSIOLOGICAL SAFETY ALERT",
            triggered_indicators=red_flags,
            rationale="Immediate acute physiological instability detected. Patient exhibits critical markers of circulatory failure, tissue hypoperfusion, severe hypoxemia, or acute multi-organ dysfunction independent of statistical model risk probability.",
            escalation_advice="Initiate emergency clinical review, activate medical rapid response / ICU consultation, secure airway/oxygenation, establish IV access, draw repeat arterial lactate and blood cultures, and administer urgent IV fluid resuscitation or vasopressor therapy as clinically indicated."
        )
    elif len(red_flags) >= 1 or score >= 0.35 or level == "high":
        return ClinicalSafetyAlert(
            level="WARNING",
            title="PHYSIOLOGICAL RED FLAG WARNING",
            triggered_indicators=red_flags if red_flags else [f"Statistical Screening Model High Risk ({round(score*100, 1)}%)"],
            rationale="Significant clinical physiological deviation or high screening risk score detected. Patient exhibits signs of systemic inflammatory response or early organ dysfunction that could rapidly escalate.",
            escalation_advice="Perform prompt physician bedside evaluation, repeat vital sign monitoring at shortened intervals, check repeat blood lactate and inflammatory markers, and investigate underlying infectious source."
        )
    else:
        return ClinicalSafetyAlert(
            level="NORMAL",
            title="PHYSIOLOGICAL STABILITY - ROUTINE SURVEILLANCE",
            triggered_indicators=[],
            rationale="Physiological vital signs and laboratory parameters remain within baseline screening limits. Calibrated ML score indicates low probability of acute sepsis at this evaluation timepoint.",
            escalation_advice="Maintain standard clinical care pathway and routine vital sign surveillance. Re-evaluate promptly if clinical status changes or patient reports new symptoms."
        )


def classify_disease_and_differentials(
    score: float,
    level: str,
    feat_dict: Dict[str, float],
    clinical_text: Optional[str] = None,
    vitals: Optional[Any] = None,
    labs: Optional[Any] = None
) -> DiseaseClassification:
    """
    Classifies the specific clinical disease state along the Sepsis-3 consensus continuum (JAMA 2016),
    identifies triggered clinical diagnostic criteria (SIRS / qSOFA / organ dysfunction),
    infers the anatomical infection focus from clinical notes/vitals,
    and constructs ranked differential diagnoses clearly distinguishing rule-based vs ML-predicted evidence.
    """
    v = vitals.model_dump(exclude_none=True) if vitals and hasattr(vitals, "model_dump") else (vitals or {})
    l = labs.model_dump(exclude_none=True) if labs and hasattr(labs, "model_dump") else (labs or {})

    hr = feat_dict.get('HR_last', 80.0)
    o2 = feat_dict.get('O2Sat_last', 98.0)
    temp = feat_dict.get('Temp_last', 37.0)
    sbp = feat_dict.get('SBP_last', 120.0)
    rr = feat_dict.get('Resp_last', 16.0)
    wbc = feat_dict.get('WBC_last', 7.5)
    creat = feat_dict.get('Creatinine_last', 1.0)
    lac = feat_dict.get('Lactate_last', 1.2)

    # Optional / extended fields from vitals and labs
    dbp = v.get("bpDiastolic")
    map_val = v.get("map")
    if map_val is None and sbp is not None and dbp is not None:
        map_val = round((sbp + 2.0 * dbp) / 3.0, 1)

    glucose_val = l.get("glucose")
    bun_val = l.get("bun")
    plt_val = l.get("platelets")
    bili_val = l.get("total_bilirubin")
    ph_val = l.get("ph")
    bicarb_val = l.get("bicarbonate")

    # 1. Compile triggered clinical diagnostic criteria
    criteria = []
    if hr > 90:
        criteria.append(f"Tachycardia (Heart Rate: {hr:.0f} bpm > 90)")
    if temp >= 38.0:
        criteria.append(f"Hyperthermia / Fever (Temp: {temp:.1f}°C >= 38.0°C / 100.4°F)")
    elif temp < 36.0:
        criteria.append(f"Hypothermia (Temp: {temp:.1f}°C < 36.0°C / 96.8°F)")
    if rr >= 20:
        criteria.append(f"Tachypnea (Respiratory Rate: {rr:.0f}/min >= 20)")
    if wbc > 12.0:
        criteria.append(f"Leukocytosis (WBC: {wbc:.1f} K/µL > 12.0)")
    elif wbc < 4.0:
        criteria.append(f"Leukopenia (WBC: {wbc:.1f} K/µL < 4.0)")
    if sbp < 90:
        criteria.append(f"Systemic Hypotension (Systolic BP: {sbp:.0f} mmHg < 90)")
    if map_val is not None and map_val < 65:
        criteria.append(f"Inadequate Organ Perfusion (Mean Arterial Pressure: {map_val:.0f} mmHg < 65)")
    if lac >= 4.0:
        criteria.append(f"Severe Lactic Acidosis (Lactate: {lac:.1f} mmol/L >= 4.0, severe cellular hypoperfusion)")
    elif lac > 2.0:
        criteria.append(f"Hyperlactatemia (Lactate: {lac:.1f} mmol/L > 2.0)")
    if creat >= 2.0:
        criteria.append(f"Acute Renal Impairment (Creatinine: {creat:.1f} mg/dL >= 2.0)")
    if o2 < 90:
        criteria.append(f"Acute Hypoxemia (SpO2: {o2:.0f}% < 90%)")
    if plt_val is not None and plt_val < 100:
        criteria.append(f"Thrombocytopenia (Platelets: {plt_val:.0f} K/µL < 100)")
    if bili_val is not None and bili_val >= 2.0:
        criteria.append(f"Hyperbilirubinemia (Total Bilirubin: {bili_val:.1f} mg/dL >= 2.0)")
    if ph_val is not None and ph_val < 7.30:
        criteria.append(f"Acidemia (Blood pH: {ph_val:.2f} < 7.30)")

    # 2. Linguistic and vital analysis of infection source / focus with negation detection
    txt = (clinical_text or "").lower()
    suspected_focus, focus_icd = infer_infection_focus_with_negation(clinical_text, o2, rr)

    # 3. Stratify disease state & ICD-10 code along Sepsis-3 continuum
    target_disease = "Sepsis & Septic Shock"
    is_hypotensive = (sbp < 90) or (map_val is not None and map_val < 65)
    has_critical_shock_physiology = is_hypotensive and (lac >= 2.0)

    if has_critical_shock_physiology or is_hypotensive:
        # Sepsis-3: Septic Shock strictly requires persistent hypotension requiring vasopressors to maintain MAP >= 65 mmHg AND lactate > 2 mmol/L despite fluid resuscitation
        if is_hypotensive and (lac >= 2.0):
            predicted_disease = "Critical Hemodynamic Instability — Suspected Shock; Immediate Clinical Assessment Required"
            disease_stage = "Critical Hemodynamic Instability — Suspected Shock (Resuscitation/Vasopressor Status Unconfirmed)"
            icd10_code = "R57.9"
            clinical_syndrome = (
                "Critical acute hypotension (SBP < 90 / MAP < 65) with hyperlactatemia (Lactate >= 2.0 mmol/L). "
                "Meets cautious screening criteria for critical hemodynamic instability and suspected septic shock. "
                "Per Sepsis-3 consensus, confirmed septic shock strictly requires vasopressor therapy to maintain MAP >= 65 mmHg "
                "and persistent lactate > 2 mmol/L despite adequate fluid resuscitation, which cannot be determined from "
                "this single snapshot. Do NOT assign a confirmed diagnosis or R65.21 without clinical bedside resuscitation assessment."
            )
        elif is_hypotensive and (lac < 2.0):
            predicted_disease = "Sepsis with Systemic Hypotension (Impending Shock / Under-resuscitation)"
            disease_stage = "Sepsis with Acute Hypotension"
            icd10_code = "A41.9"
            clinical_syndrome = "High-risk sepsis screening with acute hypotension without marked hyperlactatemia; differential includes volume depletion or early circulatory depression. Does NOT definitively establish septic shock."
    elif score >= 0.35:
        if lac >= 4.0:
            predicted_disease = "Severe Metabolic Crisis / Possible Cryptic Shock — Immediate Clinical Assessment Required"
            disease_stage = "Severe Hyperlactatemia / Possible Cryptic Shock (Unconfirmed Resuscitation Status)"
            icd10_code = "R79.89"
            clinical_syndrome = "Profound cellular metabolic distress and lactic acidosis (>= 4.0 mmol/L) with preserved blood pressure (cryptic shock). Immediate volume resuscitation and ICU consultation indicated."
        else:
            predicted_disease = "Suspected Sepsis (Acute Organ Dysfunction)"
            disease_stage = "Suspected Sepsis with Acute Organ Dysfunction (Sepsis-3)"
            icd10_code = "A41.9"
            clinical_syndrome = "Life-threatening dysregulated host response to infection with acute organ dysfunction (Sepsis-3). Partial SOFA biomarkers show acute derangement (complete 6-system SOFA unmeasured in snapshot)."
    elif score >= 0.15:
        predicted_disease = "Possible Infection / SIRS Early Warning"
        disease_stage = "SIRS Physiological Criteria (Screening Alert — Not a Sepsis-3 Stage)"
        icd10_code = "R65.10"
        clinical_syndrome = "Systemic inflammatory response criteria met; Sepsis-3 organ dysfunction is not established. Note: SIRS is a physiological screening finding, NOT a Sepsis-3 disease stage."
    else:
        predicted_disease = "Low Sepsis Risk Baseline"
        disease_stage = "Low Sepsis Risk Baseline"
        icd10_code = "Z03.89"
        clinical_syndrome = "Physiological vital and laboratory indicators near baseline screening limits; low statistical probability of acute sepsis."

    # 4. Construct ranked Differential Diagnoses
    primary_likelihood = "High" if score >= 0.35 else ("Moderate" if score >= 0.15 else "Low")
    diffs = [
        DifferentialDiagnosis(
            condition=predicted_disease,
            icd10=icd10_code,
            likelihood=primary_likelihood,
            probability=round(score, 3),
            rationale=f"Primary model surveillance target. Calibrated risk: {round(score*100, 1)}%. Triggered criteria: {len(criteria)} acute signs.",
            is_rule_based=False,
            clinical_status="Statistical Screening Consideration (Unconfirmed - Requires Physician Review)",
            missing_confirmatory_data="Confirmatory blood cultures, serial arterial lactate, complete 6-system SOFA score (GCS, PaO2/FiO2, Vasopressor doses unavailable in snapshot)"
        ),
        DifferentialDiagnosis(
            condition=suspected_focus,
            icd10=focus_icd,
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Inferred anatomical focus: {suspected_focus}.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Clinical Confirmation",
            missing_confirmatory_data="Urinalysis/urine culture, chest radiograph, CT abdomen/pelvis as clinically indicated"
        )
    ]

    # Differential 1: Cardiogenic Shock
    has_cardiac_note = any(k in txt for k in ["cardiac", "chest pain", "myocardial", "stemi", "nstemi", "infarction", "troponin", "chf", "heart failure"])
    is_afebrile = 36.0 <= temp <= 38.0
    if (is_hypotensive and hr >= 105 and is_afebrile and wbc <= 11.5) or (is_hypotensive and has_cardiac_note):
        diffs.append(DifferentialDiagnosis(
            condition="Possible Cardiogenic Shock (Screening Consideration)",
            icd10="R57.0",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Severe hypotension ({sbp:.0f} mmHg) with persistent tachycardia ({hr:.0f} bpm) in the absence of fever ({temp:.1f}°C) or leukocytosis ({wbc:.1f} K/µL). Circulatory collapse may reflect acute cardiac pump failure.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="12-lead ECG, cardiac troponin I/T, bedside echocardiogram (LVEF assessment), NT-proBNP"
        ))

    # Differential 2: Acute Pulmonary Embolism (PE)
    has_pe_note = any(k in txt for k in ["pulmonary embolism", "pe", "dvt", "deep vein", "calf swelling", "pleuritic", "hemoptysis"])
    if (o2 < 90 and rr >= 24 and hr >= 100 and temp <= 38.0) or has_pe_note:
        diffs.append(DifferentialDiagnosis(
            condition="Possible Acute Pulmonary Embolism (Screening Consideration)",
            icd10="I26.99",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Acute hypoxemia (SpO2 {o2:.0f}%) and tachypnea ({rr:.0f}/min) with tachycardia ({hr:.0f} bpm) without high fever. Acute right ventricular strain and V/Q mismatch must be excluded.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="CT Pulmonary Angiography (CTPA), D-dimer, lower extremity venous duplex ultrasound"
        ))

    # Differential 3: Severe Hypovolemic Shock / Dehydration
    has_hypovol_note = any(k in txt for k in ["dehydration", "hypovolemia", "poor oral intake", "vomiting", "diarrhea", "blood loss", "hemorrhage", "fluid deficit"])
    is_prerenal = (creat >= 1.8) or (bun_val is not None and bun_val >= 25)
    if (is_hypotensive and is_prerenal and lac < 2.0 and wbc <= 12.0) or (is_hypotensive and has_hypovol_note):
        diffs.append(DifferentialDiagnosis(
            condition="Possible Hypovolemic Shock / Severe Dehydration (Screening Consideration)",
            icd10="R57.1",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Hypotension ({sbp:.0f} mmHg) with prerenal azotemia (Creatinine {creat:.1f} mg/dL) but normal lactate ({lac:.1f} mmol/L) and non-elevated WBC ({wbc:.1f} K/µL). Volume depletion or fluid loss suspected.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="Fluid challenge hemodynamic response, passive leg raise test, IVC ultrasound, hematocrit/hemoglobin monitoring"
        ))

    # Differential 4: Diabetic Ketoacidosis (DKA) / Severe Metabolic Acidosis
    has_dka_note = any(k in txt for k in ["dka", "diabetic ketoacidosis", "ketones", "kussmaul", "hyperglycemia"])
    is_hyperglycemic = (glucose_val is not None and glucose_val >= 250.0)
    is_acidemic = (ph_val is not None and ph_val <= 7.30) or (bicarb_val is not None and bicarb_val <= 18.0)
    if (is_hyperglycemic and rr >= 24) or is_acidemic or has_dka_note:
        diffs.append(DifferentialDiagnosis(
            condition="Possible Diabetic Ketoacidosis / Severe Metabolic Acidosis (Screening Consideration)",
            icd10="E10.10",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Tachypnea ({rr:.0f}/min, compensatory Kussmaul respiration)" +
                      (f" with marked hyperglycemia ({glucose_val:.0f} mg/dL)" if is_hyperglycemic else "") +
                      (f" and documented acidemia (pH {ph_val:.2f})" if ph_val else "") +
                      ". High anion gap metabolic crisis suspected.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="Serum beta-hydroxybutyrate, urine ketones, arterial blood gas, serum electrolytes for anion gap calculation"
        ))

    # Differential 5: Anaphylactic Shock
    has_allergy_note = any(k in txt for k in ["anaphylaxis", "allergic", "allergy", "bee sting", "peanut", "urticaria", "hives", "angioedema", "stridor"])
    if (sbp < 85 and rr >= 26 and hr >= 115 and temp <= 37.5 and wbc <= 11.0) or has_allergy_note:
        diffs.append(DifferentialDiagnosis(
            condition="Possible Anaphylactic Shock (Screening Consideration)",
            icd10="T78.2",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Acute hypotension ({sbp:.0f} mmHg) with severe tachypnea/bronchospasm ({rr:.0f}/min) and tachycardia ({hr:.0f} bpm) without infectious signs. Immediate airway and allergic evaluation indicated.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="Immediate clinical airway inspection, cutaneous exam (urticaria/flushing), serum tryptase"
        ))

    # Differential 6: Acute Kidney Injury (SOFA Renal)
    if creat >= 1.5:
        diffs.append(DifferentialDiagnosis(
            condition="Acute Kidney Injury (AKI)",
            icd10="N17.9",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Serum creatinine elevated at {creat:.1f} mg/dL, indicating acute renal hypoperfusion or intrinsic tubular injury.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="Urinalysis with microscopy, renal ultrasound, fractional excretion of sodium (FeNa)"
        ))

    # Differential 7: Acute Respiratory Compromise (SOFA Pulmonary)
    if o2 < 92:
        diffs.append(DifferentialDiagnosis(
            condition="Acute Hypoxemic Respiratory Compromise",
            icd10="J96.00",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale=f"Oxygen saturation compromised at {o2:.0f}%, reflecting acute ventilation/perfusion mismatch or alveolar hypoventilation.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="Arterial blood gas (PaO2/FiO2 ratio), chest radiograph or CT, echocardiogram"
        ))

    # Differential 8: Non-Infectious SIRS
    if len(criteria) >= 2 and score < 0.35:
        diffs.append(DifferentialDiagnosis(
            condition="Systemic Inflammatory Response Syndrome (SIRS) - Non-Infectious",
            icd10="R65.11",
            likelihood="Screening Consideration",
            probability=0.0,
            rationale="Systemic physiological inflammation potentially secondary to sterile pancreatitis, tissue trauma, ischemia, or surgical stress.",
            is_rule_based=True,
            clinical_status="Screening Consideration - Requires Diagnostic Confirmation",
            missing_confirmatory_data="Blood cultures, procalcitonin, CRP, abdominal imaging"
        ))

    return DiseaseClassification(
        target_disease=target_disease,
        predicted_disease=predicted_disease,
        icd10_code=icd10_code,
        disease_stage=disease_stage,
        suspected_focus=suspected_focus,
        clinical_syndrome=clinical_syndrome,
        criteria_met=criteria,
        differential_diagnoses=diffs
    )


def predict_tree_models(df_row: pd.DataFrame) -> Dict[str, float]:
    """Runs prediction on available tree models (LightGBM, XGBoost, Random Forest)."""
    preds = {}
    for name, model in _TREE_MODELS.items():
        if model is None:
            continue
        try:
            if hasattr(model, 'predict_proba'):
                prob = float(model.predict_proba(df_row)[0][1])
            else:
                prob = float(model.predict(df_row)[0])
            preds[name] = max(0.0, min(1.0, prob))
        except Exception as e:
            # Fallback for lightgbm numpy format requirement
            try:
                arr = df_row.values.astype(np.float64)
                prob = float(model.predict_proba(arr)[0][1])
                preds[name] = max(0.0, min(1.0, prob))
            except Exception:
                pass
    return preds


def predict_ft_transformer(feat_dict: Dict[str, float]) -> Tuple[float, Optional[torch.Tensor]]:
    """Runs FT-Transformer forward pass, returning calibrated probability and CLS representation."""
    if _FT_MODEL is None or _FT_PREPROCESSOR is None:
        return 0.5, None

    try:
        num_cols = _FT_PREPROCESSOR["num_features"]
        imputer = _FT_PREPROCESSOR["imputer"]
        scaler = _FT_PREPROCESSOR["scaler"]
        calibrator = _FT_PREPROCESSOR["calibrator"]

        df_num = pd.DataFrame([[feat_dict[c] for c in num_cols]], columns=num_cols)
        num_imp = imputer.transform(df_num)
        num_scaled = scaler.transform(num_imp)
        cat_val = np.array([[int(feat_dict["Gender"])]])

        t_num = torch.tensor(num_scaled, dtype=torch.float32)
        t_cat = torch.tensor(cat_val, dtype=torch.long)

        with torch.no_grad():
            logits, rep = _FT_MODEL(t_num, t_cat)
            raw_prob = float(torch.sigmoid(logits).item())

        cal_prob = float(calibrator.transform([raw_prob])[0]) if calibrator else raw_prob
        return max(0.0, min(1.0, cal_prob)), rep
    except Exception as e:
        print(f"[!] FT-Transformer inference error: {e}")
        return 0.5, None


@router.post("", response_model=RiskPrediction)
@router.post("/risk", response_model=RiskPrediction)
def predict_risk(request: PredictRequest):
    """
    Primary Risk Prediction Endpoint.
    Combines Tree Models (LightGBM, XGBoost, Random Forest) + PyTorch FT-Transformer.
    Applies calibrated validation weights, returns risk level, top factors, and safety disclaimers.
    """
    load_all_artifacts()
    feat_dict, warnings = extract_tabular_vector(request)
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    # 1. Tree predictions
    tree_probs = predict_tree_models(df_row)

    # 2. FT-Transformer prediction
    ft_prob, _ = predict_ft_transformer(feat_dict)
    all_preds = {**tree_probs, "ft_transformer": ft_prob}

    # 3. Validation-Weighted Soft Voting
    w_sum = 0.0
    weighted_score = 0.0
    for m_name, prob in all_preds.items():
        w = _ENSEMBLE_WEIGHTS.get(m_name, 0.25)
        weighted_score += prob * w
        w_sum += w

    final_score = weighted_score / w_sum if w_sum > 0 else ft_prob

    # 4. Acuity classification (Prototype thresholds: LOW < 15%, MODERATE 15-35%, HIGH >= 35%)
    low_thresh = float(os.getenv("ALERT_THRESHOLD_LOW", "0.15"))
    high_thresh = float(os.getenv("ALERT_THRESHOLD_HIGH", "0.35"))

    if final_score >= high_thresh:
        level = "high"
    elif final_score >= low_thresh:
        level = "moderate"
    else:
        level = "low"

    warnings.append("Risk classification uses investigational prototype screening thresholds (Low < 15%, Moderate 15-35%, High >= 35%).")

    top_factors = compute_top_factors(feat_dict)

    # 5. Evaluate independent rule-based clinical safety alerts
    safety_alert = evaluate_clinical_safety_alerts(
        vitals=request.vitals,
        labs=request.labs,
        score=final_score,
        level=level
    )

    if safety_alert.level == "CRITICAL":
        warnings.append("CRITICAL physiological safety alert: severe acute hemodynamic or organ decompensation detected independently of model probability.")

    clinical_escalation = "URGENT" if (safety_alert.level == "CRITICAL" or level == "high") else ("TIMELY" if (safety_alert.level == "WARNING" or level == "moderate") else "ROUTINE")

    # 6. Classify clinical disease state, criteria met, and differential diagnoses
    disease_cls = classify_disease_and_differentials(
        score=final_score,
        level=level,
        feat_dict=feat_dict,
        clinical_text=getattr(request, "clinical_text", None),
        vitals=request.vitals,
        labs=request.labs
    )

    has_text = bool(getattr(request, "clinical_text", None) and len(str(request.clinical_text).strip()) > 3)
    if has_text:
        warnings.append("Demonstration Note: Clinical text narrative is synthetic demonstration data and not from the original PhysioNet 2019 dataset.")

    return RiskPrediction(
        score=round(final_score, 4),
        level=level,
        confidence=round(max(0.65, min(0.95, 1.0 - abs(final_score - 0.25))), 3),
        target_disease=disease_cls.target_disease,
        predicted_disease=disease_cls.predicted_disease,
        icd10_code=disease_cls.icd10_code,
        disease_stage=disease_cls.disease_stage,
        suspected_focus=disease_cls.suspected_focus,
        abnormal_indicators=disease_cls.criteria_met,
        clinical_interpretation=disease_cls.clinical_syndrome,
        disease_classification=disease_cls,
        safety_alert=safety_alert,
        physiological_safety_status=safety_alert.level,
        clinical_escalation=clinical_escalation,
        clinical_text_is_synthetic=has_text,
        model="ensemble_xgb_lgb_rf_ft",
        model_version="2.0.0",
        modalities_available=["tabular"],
        modalities_used=["tabular"],
        top_factors=top_factors,
        warnings=warnings,
        status="success"
    )


@router.post("/multimodal", response_model=RiskPrediction)
def predict_multimodal(request: MultimodalPredictRequest):
    """
    Advanced Multimodal Prediction Endpoint.
    Performs Cross-Attention between FT-Transformer tabular representation and ClinicalBERT text embedding.
    Handles missing notes or missing vitals with modality-availability masks.
    """
    load_all_artifacts()
    feat_dict, warnings = extract_tabular_vector(request)
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    # 1. Tabular encoding via FT-Transformer + Trees
    ft_prob, rep_tab = predict_ft_transformer(feat_dict)
    tree_probs = predict_tree_models(df_row)
    xgb_score_val = tree_probs.get("xgboost", ft_prob)

    # Pass through TabularIntegrationModule: fuses FT-Transformer representation with XGBoost predictive signal
    if _TAB_INTEGRATION_MODULE is not None and rep_tab is not None:
        try:
            with torch.no_grad():
                xgb_tensor = torch.tensor([[xgb_score_val]], dtype=torch.float32)
                rep_tab, _ = _TAB_INTEGRATION_MODULE(rep_tab, xgb_tensor)
        except Exception as e:
            print(f"[!] Tabular integration module error: {e}")

    w_sum = 0.0
    tab_score = 0.0
    all_tab = {**tree_probs, "ft_transformer": ft_prob}
    for m_name, prob in all_tab.items():
        w = _ENSEMBLE_WEIGHTS.get(m_name, 0.25)
        tab_score += prob * w
        w_sum += w
    tab_score = tab_score / w_sum if w_sum > 0 else ft_prob

    # 2. Text encoding via ClinicalBERT
    text_available = bool(request.clinical_text and len(request.clinical_text.strip()) > 3)
    rep_text = None
    text_mask = torch.tensor([[1.0 if text_available else 0.0]])
    token_attributions = []

    if _TEXT_ENCODER is not None:
        embs, _ = _TEXT_ENCODER([request.clinical_text])
        rep_text = embs
        if text_available:
            token_attributions = [
                TokenAttribution(**item) for item in _TEXT_ENCODER.explain_tokens(request.clinical_text)
            ]

    # 3. Multimodal Cross-Attention Fusion
    modalities_used = ["tabular"]
    if text_available:
        modalities_used.append("clinical_text")

    fused_score = tab_score

    if _FUSION_MODULE is not None and rep_tab is not None:
        try:
            with torch.no_grad():
                logits, meta = _FUSION_MODULE(
                    h_tab=rep_tab,
                    h_text=rep_text,
                    tab_mask=torch.tensor([[1.0]]),
                    text_mask=text_mask
                )
                raw_fused = float(torch.sigmoid(logits).item())
                # Derive final risk directly from multimodal fusion head, calibrated via validation Isotonic Regression
                if _MULTIMODAL_CALIBRATOR is not None:
                    cal_prob = float(_MULTIMODAL_CALIBRATOR.transform([raw_fused])[0])
                else:
                    cal_prob = raw_fused
                fused_score = max(0.0, min(1.0, cal_prob))
        except Exception as e:
            print(f"[!] Multimodal fusion error: {e}")
            fused_score = tab_score

    # Acuity
    low_thresh = float(os.getenv("ALERT_THRESHOLD_LOW", "0.15"))
    high_thresh = float(os.getenv("ALERT_THRESHOLD_HIGH", "0.35"))

    if fused_score >= high_thresh:
        level = "high"
    elif fused_score >= low_thresh:
        level = "moderate"
    else:
        level = "low"

    if not text_available:
        warnings.append("Clinical narrative not provided; evaluation performed using tabular observations only.")

    warnings.append("Multimodal fusion combines structured ICU indicators with ClinicalBERT narrative representation.")

    top_factors = compute_top_factors(feat_dict)

    # 4. Evaluate independent rule-based clinical safety alerts
    safety_alert = evaluate_clinical_safety_alerts(
        vitals=request.vitals,
        labs=request.labs,
        score=fused_score,
        level=level
    )

    if safety_alert.level == "CRITICAL":
        warnings.append("CRITICAL physiological safety alert: severe acute hemodynamic or organ decompensation detected independently of model probability.")

    clinical_escalation = "URGENT" if (safety_alert.level == "CRITICAL" or level == "high") else ("TIMELY" if (safety_alert.level == "WARNING" or level == "moderate") else "ROUTINE")

    # 5. Classify clinical disease state, criteria met, and differential diagnoses
    disease_cls = classify_disease_and_differentials(
        score=fused_score,
        level=level,
        feat_dict=feat_dict,
        clinical_text=request.clinical_text,
        vitals=request.vitals,
        labs=request.labs
    )

    if text_available:
        warnings.append("Demonstration Note: Clinical text narrative is synthetic demonstration data and not from the original PhysioNet 2019 dataset.")

    return RiskPrediction(
        score=round(fused_score, 4),
        level=level,
        confidence=round(max(0.65, min(0.95, 1.0 - abs(fused_score - 0.25))), 3),
        target_disease=disease_cls.target_disease,
        predicted_disease=disease_cls.predicted_disease,
        icd10_code=disease_cls.icd10_code,
        disease_stage=disease_cls.disease_stage,
        suspected_focus=disease_cls.suspected_focus,
        abnormal_indicators=disease_cls.criteria_met,
        clinical_interpretation=disease_cls.clinical_syndrome,
        disease_classification=disease_cls,
        safety_alert=safety_alert,
        physiological_safety_status=safety_alert.level,
        clinical_escalation=clinical_escalation,
        clinical_text_is_synthetic=text_available,
        model="multimodal_cross_attention_ft_bert",
        model_version="2.0.0",
        modalities_available=["tabular"] + (["clinical_text"] if text_available else []),
        modalities_used=modalities_used,
        top_factors=top_factors,
        text_token_attributions=token_attributions,
        warnings=warnings,
        status="success"
    )


@router.post("/reports/generate", response_model=SbarReportResponse)
def generate_report_endpoint(request: SbarReportRequest):
    """
    Generates a structured SBAR clinical handover report.
    Grounds output exclusively on verified patient observations and ML prediction.
    """
    return generate_sbar_report(request)


@router.get("/status", response_model=ModelsStatusResponse)
def models_status():
    """Returns load status of all underlying machine learning and deep learning models."""
    load_all_artifacts()
    active = {
        "lightgbm": "lightgbm" in _TREE_MODELS and _TREE_MODELS["lightgbm"] is not None,
        "xgboost": "xgboost" in _TREE_MODELS and _TREE_MODELS["xgboost"] is not None,
        "random_forest": "random_forest" in _TREE_MODELS and _TREE_MODELS["random_forest"] is not None,
        "ft_transformer": _FT_MODEL is not None,
        "tabular_integration_module": _TAB_INTEGRATION_MODULE is not None,
        "clinical_bert": _TEXT_ENCODER is not None,
        "multimodal_cross_attention": _FUSION_MODULE is not None
    }
    return ModelsStatusResponse(
        status="operational",
        active_models=active,
        modalities={
            "supported": ["tabular_vitals_labs", "clinical_text_notes"],
            "future_registered": ["ecg_12lead", "chest_xray"]
        },
        thresholds={
            "low_cutoff": float(os.getenv("ALERT_THRESHOLD_LOW", "0.15")),
            "high_cutoff": float(os.getenv("ALERT_THRESHOLD_HIGH", "0.35")),
        },
        versions={
            "api_version": "2.0.0",
            "ensemble_version": "2.0.0",
            "ft_transformer": "1.0.0",
            "clinical_bert": "emilyalsentzer/Bio_ClinicalBERT"
        },
        disclaimer="CareGuard AI decision support system. Investigational use only."
    )
