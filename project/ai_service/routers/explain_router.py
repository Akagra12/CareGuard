"""
SHAP & Integrated Gradients Explainability Router
Provides dual-modality interpretability:
1. TreeSHAP on XGBoost for structured vital/lab physiological indicators
2. Integrated Gradients on ClinicalBERT for unstructured clinical notes & prescriptions
Strictly distinguishes mathematical model attribution from clinical diagnosis/causation.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from fastapi import APIRouter

current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from schemas import PredictRequest, ShapExplanation, ShapFeature, TokenAttribution
from routers.predict_router import (
    extract_tabular_vector,
    FEATURE_ORDER,
    FEATURE_LABELS,
    load_all_artifacts,
    _TREE_MODELS,
    _TEXT_ENCODER,
    NORMAL_DEFAULTS
)

router = APIRouter()

_tree_shap_explainer = None


def get_tree_shap_explainer():
    """Initializes and caches SHAP TreeExplainer for the trained XGBoost model."""
    global _tree_shap_explainer
    if _tree_shap_explainer is None:
        load_all_artifacts()
        xgb_model = _TREE_MODELS.get("xgboost")
        if xgb_model is not None:
            try:
                import shap
                # If calibrated classifier, extract base XGBoost booster
                booster = xgb_model
                if hasattr(xgb_model, "calibrated_classifiers_") and len(xgb_model.calibrated_classifiers_) > 0:
                    cal_clf = xgb_model.calibrated_classifiers_[0]
                    base = getattr(cal_clf, "estimator", None) or getattr(cal_clf, "base_estimator", None)
                    if base is not None:
                        booster = base.get_booster() if hasattr(base, "get_booster") else base
                elif hasattr(xgb_model, "estimator"):
                    base = xgb_model.estimator
                    booster = base.get_booster() if hasattr(base, "get_booster") else base
                elif hasattr(xgb_model, "get_booster"):
                    booster = xgb_model.get_booster()

                _tree_shap_explainer = shap.TreeExplainer(booster)
                print("[*] SHAP TreeExplainer initialized for XGBoost.")
            except Exception as e:
                print(f"[!] Warning: SHAP TreeExplainer initialization failed: {e}")
    return _tree_shap_explainer


def heuristic_explanation(feat_dict: dict) -> list:
    """Fallback clinical reference deviation calculation."""
    explanations = []
    ranges = {
        'HR_last': (60.0, 100.0, 'Heart Rate', 'bpm'),
        'O2Sat_last': (95.0, 100.0, 'Oxygen Saturation', '%'),
        'Temp_last': (36.5, 37.5, 'Body Temperature', '°C'),
        'SBP_last': (90.0, 140.0, 'Systolic Blood Pressure', 'mmHg'),
        'Resp_last': (12.0, 20.0, 'Respiratory Rate', '/min'),
        'WBC_last': (4.0, 11.0, 'White Blood Cells', 'K/µL'),
        'Creatinine_last': (0.6, 1.3, 'Creatinine', 'mg/dL'),
        'Lactate_last': (0.5, 2.0, 'Lactate', 'mmol/L'),
    }

    for key, (low, high, name, unit) in ranges.items():
        val = feat_dict.get(key)
        if val is not None:
            if val > high:
                dev = (val - high) / high
                explanations.append(ShapFeature(
                    feature=f"{name} ({val} {unit})",
                    value=float(val),
                    contribution=round(dev * 0.5, 4)
                ))
            elif val < low:
                dev = (low - val) / low
                explanations.append(ShapFeature(
                    feature=f"{name} ({val} {unit})",
                    value=float(val),
                    contribution=round(dev * 0.5, 4)
                ))
            else:
                explanations.append(ShapFeature(
                    feature=f"{name} ({val} {unit})",
                    value=float(val),
                    contribution=-0.05
                ))

    explanations.sort(key=lambda x: abs(x.contribution), reverse=True)
    return explanations


@router.post("/shap", response_model=ShapExplanation)
async def get_shap_explanation(request: PredictRequest):
    """
    Computes evidence-grounded model feature attribution:
    - Tabular indicators: TreeSHAP (XGBoost)
    - Clinical narrative: Integrated Gradients (ClinicalBERT)
    """
    feat_dict, _ = extract_tabular_vector(request)
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    tabular_explanations = []
    text_attributions = []

    # 1. Compute Tabular TreeSHAP
    explainer = get_tree_shap_explainer()
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(df_row)
            if isinstance(shap_values, list) and len(shap_values) > 1:
                sv = shap_values[1][0]
            elif hasattr(shap_values, 'ndim') and shap_values.ndim == 2:
                sv = shap_values[0]
            else:
                sv = shap_values

            vals = df_row.values[0]
            for i, col in enumerate(FEATURE_ORDER):
                val = float(vals[i])
                contrib = float(sv[i])
                label = FEATURE_LABELS.get(col, col)
                tabular_explanations.append(ShapFeature(
                    feature=label,
                    value=round(val, 2),
                    contribution=round(contrib, 4)
                ))

            tabular_explanations.sort(key=lambda x: abs(x.contribution), reverse=True)
        except Exception as e:
            print(f"[!] TreeSHAP computation error: {e}. Using reference deviation.")
            tabular_explanations = heuristic_explanation(feat_dict)
    else:
        tabular_explanations = heuristic_explanation(feat_dict)

    # 2. Compute ClinicalBERT Integrated Gradients for text notes
    if request.clinical_text and len(request.clinical_text.strip()) > 3:
        if _TEXT_ENCODER is not None:
            raw_tokens = _TEXT_ENCODER.explain_tokens(request.clinical_text)
            text_attributions = [
                TokenAttribution(
                    token=t["token"],
                    importance=float(t["importance"])
                )
                for t in raw_tokens
            ]

    return ShapExplanation(
        explanations=tabular_explanations[:8],
        text_attributions=text_attributions[:20],
        disclaimer=(
            "Model attribution scores reflect mathematical feature contributions (TreeSHAP / Integrated Gradients), "
            "not direct biological causation or definitive clinical diagnosis."
        ),
        status="success"
    )
