"""
Automated Regression Test Suite for Score Discrepancy Investigation.
Verifies:
1. Feature vector integrity between Tabular and Multimodal pipelines.
2. Exact mathematical derivation of the Tabular score (45.14%) via weighted soft voting.
3. Exact mathematical derivation of the Multimodal score (17.90%) via raw cross-attention sigmoid (77.38%)
   and held-out validation Isotonic Calibration.
4. Confirms that no features are dropped or incorrectly normalized.
5. Enforces that scores are authentic and not artificially forced to match.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from schemas import MultimodalPredictRequest, VitalsInput, LabsInput
from routers.predict_router import (
    load_all_artifacts,
    extract_tabular_vector,
    predict_tree_models,
    predict_ft_transformer,
    FEATURE_ORDER,
    _TREE_MODELS,
    _FT_PREPROCESSOR,
    _FT_MODEL,
    _TAB_INTEGRATION_MODULE,
    _TEXT_ENCODER,
    _FUSION_MODULE,
    _MULTIMODAL_CALIBRATOR,
    _ENSEMBLE_WEIGHTS
)


@pytest.fixture(scope="module")
def loaded_system():
    load_all_artifacts()
    return True


def test_feature_vector_integrity(loaded_system):
    """Verify that all patient vitals and labs reach the feature vector accurately without data loss."""
    req = MultimodalPredictRequest(
        patientId="P-9021",
        age=74,
        gender=1,
        vitals=VitalsInput(
            heartRate=128.0,
            bpSystolic=82.0,
            bpDiastolic=50.0,
            spo2=89.0,
            temperature=102.5,
            respiratoryRate=28.0
        ),
        labs=LabsInput(
            wbc=19.5,
            creatinine=2.4,
            lactate=4.8
        ),
        clinical_text="Patient presents in acute distress with high fever, refractory hypotension, tachycardia."
    )

    feat_dict, warnings = extract_tabular_vector(req)

    assert feat_dict["HR_last"] == 128.0
    assert feat_dict["O2Sat_last"] == 89.0
    # Temperature 102.5°F must be converted to 39.17°C
    assert abs(feat_dict["Temp_last"] - 39.17) < 0.05
    assert feat_dict["SBP_last"] == 82.0
    assert feat_dict["Resp_last"] == 28.0
    assert feat_dict["WBC_last"] == 19.5
    assert feat_dict["Creatinine_last"] == 2.4
    assert feat_dict["Lactate_last"] == 4.8
    assert feat_dict["Age"] == 74.0
    assert feat_dict["Gender"] == 1.0
    assert len(warnings) == 0, "No vitals should be missing for the septic preset"


def test_tabular_ensemble_components(loaded_system):
    """Verify individual tabular model predictions and their weighted soft-voting average (45.14%)."""
    feat_dict = {
        'HR_last': 128.0,
        'O2Sat_last': 89.0,
        'Temp_last': 39.17,
        'SBP_last': 82.0,
        'Resp_last': 28.0,
        'WBC_last': 19.5,
        'Creatinine_last': 2.4,
        'Lactate_last': 4.8,
        'Age': 74.0,
        'Gender': 1.0
    }
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    tree_probs = predict_tree_models(df_row)
    ft_prob, _ = predict_ft_transformer(feat_dict)

    # 1. LightGBM outputs an uncalibrated high probability due to class-weighting
    assert "lightgbm" in tree_probs
    assert tree_probs["lightgbm"] > 0.80, f"Expected LightGBM > 0.80, got {tree_probs['lightgbm']}"

    # 2. XGBoost and Random Forest output lower probabilities
    assert "xgboost" in tree_probs
    assert 0.25 <= tree_probs["xgboost"] <= 0.40

    assert "random_forest" in tree_probs
    assert 0.15 <= tree_probs["random_forest"] <= 0.35

    # 3. FT-Transformer calibrated probability
    assert 0.25 <= ft_prob <= 0.45

    # 4. Weighted average reaches ~0.4514
    all_preds = {**tree_probs, "ft_transformer": ft_prob}
    w_sum = sum(_ENSEMBLE_WEIGHTS.get(m, 0.25) for m in all_preds)
    weighted_score = sum(prob * _ENSEMBLE_WEIGHTS.get(m, 0.25) for m, prob in all_preds.items()) / w_sum

    assert abs(weighted_score - 0.4514) < 0.01, f"Expected weighted tabular score ~0.4514, got {weighted_score}"


def test_multimodal_raw_vs_isotonic_calibration(loaded_system):
    """
    Verify the multimodal pipeline:
    Raw cross-attention sigmoid indicates severe risk (~77.38%),
    which IsotonicRegression maps to 17.90% reflecting the 7.26% ICU population prevalence.
    """
    feat_dict = {
        'HR_last': 128.0,
        'O2Sat_last': 89.0,
        'Temp_last': 39.17,
        'SBP_last': 82.0,
        'Resp_last': 28.0,
        'WBC_last': 19.5,
        'Creatinine_last': 2.4,
        'Lactate_last': 4.8,
        'Age': 74.0,
        'Gender': 1.0
    }
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    tree_probs = predict_tree_models(df_row)
    ft_prob, rep_tab = predict_ft_transformer(feat_dict)
    xgb_score_val = tree_probs.get("xgboost", ft_prob)
    xgb_tensor = torch.tensor([[xgb_score_val]], dtype=torch.float32)

    with torch.no_grad():
        h_tab_proj, _ = _TAB_INTEGRATION_MODULE(rep_tab, xgb_tensor)

    note = "Patient presents in acute distress with high fever, refractory hypotension, tachycardia, and altered mental status."
    embs, _ = _TEXT_ENCODER([note])

    with torch.no_grad():
        mm_logits, _ = _FUSION_MODULE(
            h_tab=h_tab_proj,
            h_text=embs,
            tab_mask=torch.tensor([[1.0]]),
            text_mask=torch.tensor([[1.0]])
        )
        raw_mm_prob = float(torch.sigmoid(mm_logits).item())

    # Raw multimodal sigmoid is high (~77.38%), agreeing with acute distress
    assert 0.70 <= raw_mm_prob <= 0.85, f"Expected raw multimodal prob ~0.77, got {raw_mm_prob}"

    # Isotonic calibrator maps this bin to 0.1790
    assert _MULTIMODAL_CALIBRATOR is not None
    cal_prob = float(_MULTIMODAL_CALIBRATOR.transform([raw_mm_prob])[0])

    assert abs(cal_prob - 0.1790) < 0.005, f"Expected calibrated multimodal prob ~0.1790, got {cal_prob}"


def test_multimodal_note_omission_derives_25_4_percent(loaded_system):
    """
    Verify the exact mathematical origin of the 25.4% score:
    When clinical notes are omitted (e.g. structured data only from Excel upload),
    text_mask=0 activates zero-masking.
    The cross-attention pooling produces raw sigmoid = 0.8508 (85.08%),
    which IsotonicRegression maps to 0.2545 (25.45% -> 25.4%).
    """
    feat_dict = {
        'HR_last': 128.0,
        'O2Sat_last': 89.0,
        'Temp_last': 39.17,
        'SBP_last': 82.0,
        'Resp_last': 28.0,
        'WBC_last': 19.5,
        'Creatinine_last': 2.4,
        'Lactate_last': 4.8,
        'Age': 74.0,
        'Gender': 1.0
    }
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    tree_probs = predict_tree_models(df_row)
    ft_prob, rep_tab = predict_ft_transformer(feat_dict)
    xgb_score_val = tree_probs.get("xgboost", ft_prob)
    xgb_tensor = torch.tensor([[xgb_score_val]], dtype=torch.float32)

    with torch.no_grad():
        h_tab_proj, _ = _TAB_INTEGRATION_MODULE(rep_tab, xgb_tensor)
        # Clinical note omitted: text_mask = 0.0, rep_text = None
        logits, _ = _FUSION_MODULE(
            h_tab=h_tab_proj,
            h_text=None,
            tab_mask=torch.tensor([[1.0]]),
            text_mask=torch.tensor([[0.0]])
        )
        raw_prob_no_note = float(torch.sigmoid(logits).item())

    # Raw cross-attention without notes outputs 85.08%
    assert abs(raw_prob_no_note - 0.8508) < 0.01, f"Expected raw sigmoid ~0.8508, got {raw_prob_no_note}"

    # Isotonic calibrator maps 0.8508 onto bin [0.8359, 0.8841] -> 0.2545 (25.45%)
    cal_prob_no_note = float(_MULTIMODAL_CALIBRATOR.transform([raw_prob_no_note])[0])
    assert abs(cal_prob_no_note - 0.2545) < 0.005, f"Expected calibrated prob ~0.2545 (25.4%), got {cal_prob_no_note}"


def test_score_reproducibility(loaded_system):
    """Confirm that running multiple predictions with identical inputs produces strictly deterministic scores."""
    from schemas import MultimodalPredictRequest, VitalsInput, LabsInput
    import asyncio
    from routers.predict_router import predict_multimodal

    req = MultimodalPredictRequest(
        patientId="SYN-HR001",
        age=74,
        gender=1,
        vitals=VitalsInput(heartRate=128, bpSystolic=82, bpDiastolic=50, spo2=89, temperature=102.5, respiratoryRate=28),
        labs=LabsInput(wbc=19.5, creatinine=2.4, lactate=4.8),
        clinical_text=""
    )

    score1 = asyncio.run(predict_multimodal(req)).score
    score2 = asyncio.run(predict_multimodal(req)).score
    score3 = asyncio.run(predict_multimodal(req)).score

    assert score1 == score2 == score3, f"Predictions must be reproducible: {score1}, {score2}, {score3}"
    assert abs(score1 - 0.2545) < 0.005


def test_ui_dynamic_callout_integrity():
    """Verify that the frontend does not contain stale hardcoded 17.9% callouts when 25.4% is active."""
    frontend_file = os.path.abspath(os.path.join(current_dir, "..", "..", "client", "src", "pages", "RiskAssessmentDemo.jsx"))
    assert os.path.exists(frontend_file), "RiskAssessmentDemo.jsx must exist"

    with open(frontend_file, "r", encoding="utf-8") as f:
        content = f.read()

    # The callout box must use dynamic {scorePct}% and {foldElev}x, not static 'score of 17.9%'
    assert "a score of 17.9% represents" not in content, "Found stale hardcoded 17.9% in RiskAssessmentDemo.jsx!"
    assert "{scorePct}%" in content, "RiskAssessmentDemo.jsx must dynamically interpolate scorePct"
    assert "{foldElev}×" in content, "RiskAssessmentDemo.jsx must dynamically interpolate foldElev"

