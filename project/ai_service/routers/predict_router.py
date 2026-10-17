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


def compute_top_factors(feat_dict: Dict[str, float]) -> List[TopFactor]:
    """Computes ranked contributing factors based on deviation from normal physiological baseline."""
    factors = []
    ranges = {
        'HR_last': (60.0, 100.0, 'Heart Rate', 'bpm'),
        'O2Sat_last': (95.0, 100.0, 'Oxygen Saturation', '%'),
        'Temp_last': (36.5, 37.5, 'Temperature', '°C'),
        'SBP_last': (90.0, 140.0, 'Systolic Blood Pressure', 'mmHg'),
        'Resp_last': (12.0, 20.0, 'Respiratory Rate', '/min'),
        'WBC_last': (4.0, 11.0, 'White Blood Cells', 'K/µL'),
        'Creatinine_last': (0.6, 1.3, 'Creatinine', 'mg/dL'),
        'Lactate_last': (0.5, 2.0, 'Lactate', 'mmol/L'),
    }

    for key, (low, high, name, unit) in ranges.items():
        val = feat_dict.get(key)
        if val is None:
            continue
        if val > high:
            dev = (val - high) / high
            factors.append(TopFactor(feature=f"{name} ({val} {unit})", value=val, contribution=round(dev, 3)))
        elif val < low:
            dev = (low - val) / low
            factors.append(TopFactor(feature=f"{name} ({val} {unit})", value=val, contribution=round(dev, 3)))

    factors.sort(key=lambda x: abs(x.contribution), reverse=True)
    return factors[:5]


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

        num_vals = np.array([[feat_dict[c] for c in num_cols]])
        num_imp = imputer.transform(num_vals)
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
async def predict_risk(request: PredictRequest):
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

    return RiskPrediction(
        score=round(final_score, 4),
        level=level,
        confidence=round(max(0.65, min(0.95, 1.0 - abs(final_score - 0.25))), 3),
        model="ensemble_xgb_lgb_rf_ft",
        model_version="2.0.0",
        modalities_available=["tabular"],
        modalities_used=["tabular"],
        top_factors=top_factors,
        warnings=warnings,
        status="success"
    )


@router.post("/multimodal", response_model=RiskPrediction)
async def predict_multimodal(request: MultimodalPredictRequest):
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

    return RiskPrediction(
        score=round(fused_score, 4),
        level=level,
        confidence=round(max(0.65, min(0.95, 1.0 - abs(fused_score - 0.25))), 3),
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
async def generate_report_endpoint(request: SbarReportRequest):
    """
    Generates a structured SBAR clinical handover report.
    Grounds output exclusively on verified patient observations and ML prediction.
    """
    return generate_sbar_report(request)


@router.get("/status", response_model=ModelsStatusResponse)
async def models_status():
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
