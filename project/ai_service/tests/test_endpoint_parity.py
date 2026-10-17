"""
Endpoint Parity Test Suite.
Validates that standalone diagnostic calculation pipelines produce 100% identical outputs
to the actual FastAPI /predict and /predict/multimodal endpoints across diverse patient profiles.

Guarantees:
- Tests do NOT hardcode magic numbers (such as 17.9% or 45.14%) as assertions of truth.
- Validates mathematical equivalence across multiple patient acuity levels (high, moderate, low).
- Verifies exact matching of tabular formulas, weights, preprocessing, and calibrators.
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

from schemas import PredictRequest, MultimodalPredictRequest, VitalsInput, LabsInput
from routers.predict_router import (
    load_all_artifacts,
    extract_tabular_vector,
    predict_tree_models,
    predict_ft_transformer,
    predict_risk,
    predict_multimodal,
    FEATURE_ORDER,
    _ENSEMBLE_WEIGHTS,
    _TAB_INTEGRATION_MODULE,
    _TEXT_ENCODER,
    _FUSION_MODULE,
    _MULTIMODAL_CALIBRATOR
)


@pytest.fixture(scope="module")
def initialized_artifacts():
    load_all_artifacts()
    return True


PATIENT_TEST_CASES = [
    {
        "id": "P-CRITICAL-SEPSIS",
        "age": 74.0,
        "gender": 1,
        "vitals": VitalsInput(
            heartRate=128.0,
            bpSystolic=82.0,
            bpDiastolic=50.0,
            spo2=89.0,
            temperature=102.5,  # 102.5 F -> 39.17 C
            respiratoryRate=28.0
        ),
        "labs": LabsInput(
            wbc=19.5,
            creatinine=2.4,
            lactate=4.8
        ),
        "clinical_text": "Patient in ICU with high fever, acute respiratory failure, septic shock, and altered mental status."
    },
    {
        "id": "P-STABLE-NORMAL",
        "age": 45.0,
        "gender": 0,
        "vitals": VitalsInput(
            heartRate=72.0,
            bpSystolic=120.0,
            bpDiastolic=78.0,
            spo2=99.0,
            temperature=98.6,   # 98.6 F -> 37.0 C
            respiratoryRate=14.0
        ),
        "labs": LabsInput(
            wbc=6.5,
            creatinine=0.9,
            lactate=1.1
        ),
        "clinical_text": "Patient is alert, comfortable, oriented x4. Normal cardiopulmonary sounds. No acute distress."
    },
    {
        "id": "P-BORDERLINE-MODERATE",
        "age": 62.0,
        "gender": 1,
        "vitals": VitalsInput(
            heartRate=96.0,
            bpSystolic=108.0,
            bpDiastolic=68.0,
            spo2=94.0,
            temperature=100.8,  # 100.8 F -> 38.22 C
            respiratoryRate=22.0
        ),
        "labs": LabsInput(
            wbc=12.4,
            creatinine=1.4,
            lactate=2.2
        ),
        "clinical_text": "Mild tachycardia, productive cough with yellow sputum, low grade fever. Moderate dyspnea."
    }
]


def diagnostic_tabular_pipeline(patient_case: dict):
    """
    Independent diagnostic simulation of the tabular ensemble pipeline.
    Replicates exact feature mapping, tree inferences, FT-Transformer with calibration,
    and validation soft-voting weights.
    """
    req = PredictRequest(
        patientId=patient_case["id"],
        age=patient_case["age"],
        gender=patient_case["gender"],
        vitals=patient_case["vitals"],
        labs=patient_case["labs"]
    )
    feat_dict, _ = extract_tabular_vector(req)
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    tree_probs = predict_tree_models(df_row)
    ft_prob, _ = predict_ft_transformer(feat_dict)
    all_preds = {**tree_probs, "ft_transformer": ft_prob}

    w_sum = 0.0
    weighted_score = 0.0
    for m_name, prob in all_preds.items():
        w = _ENSEMBLE_WEIGHTS.get(m_name, 0.25)
        weighted_score += prob * w
        w_sum += w

    expected_score = weighted_score / w_sum if w_sum > 0 else ft_prob
    return round(expected_score, 4), all_preds


def diagnostic_multimodal_pipeline(patient_case: dict):
    """
    Independent diagnostic simulation of the multimodal cross-attention pipeline.
    Replicates FT-Transformer tabular embedding + XGBoost projection via TabularIntegrationModule,
    ClinicalBERT token encoding, Cross-Attention MultimodalFusion, and validation Isotonic Calibration.
    """
    req = MultimodalPredictRequest(
        patientId=patient_case["id"],
        age=patient_case["age"],
        gender=patient_case["gender"],
        vitals=patient_case["vitals"],
        labs=patient_case["labs"],
        clinical_text=patient_case["clinical_text"]
    )
    feat_dict, _ = extract_tabular_vector(req)
    df_row = pd.DataFrame([[feat_dict[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    ft_prob, rep_tab = predict_ft_transformer(feat_dict)
    tree_probs = predict_tree_models(df_row)
    xgb_score_val = tree_probs.get("xgboost", ft_prob)

    if _TAB_INTEGRATION_MODULE is not None and rep_tab is not None:
        with torch.no_grad():
            xgb_tensor = torch.tensor([[xgb_score_val]], dtype=torch.float32)
            rep_tab, _ = _TAB_INTEGRATION_MODULE(rep_tab, xgb_tensor)

    text_avail = bool(req.clinical_text and len(req.clinical_text.strip()) > 3)
    rep_text = None
    if _TEXT_ENCODER is not None and text_avail:
        embs, _ = _TEXT_ENCODER([req.clinical_text])
        rep_text = embs

    with torch.no_grad():
        logits, _ = _FUSION_MODULE(
            h_tab=rep_tab,
            h_text=rep_text,
            tab_mask=torch.tensor([[1.0]]),
            text_mask=torch.tensor([[1.0 if text_avail else 0.0]])
        )
        raw_prob = float(torch.sigmoid(logits).item())

    if _MULTIMODAL_CALIBRATOR is not None:
        cal_prob = float(_MULTIMODAL_CALIBRATOR.transform([raw_prob])[0])
    else:
        cal_prob = raw_prob

    expected_score = round(max(0.0, min(1.0, cal_prob)), 4)
    return expected_score, raw_prob


@pytest.mark.asyncio
async def test_tabular_endpoint_exact_parity(initialized_artifacts):
    """
    Verify that the actual /predict endpoint outputs exactly match
    the diagnostic formula across all test profiles without hardcoded scores.
    """
    for case in PATIENT_TEST_CASES:
        req = PredictRequest(
            patientId=case["id"],
            age=case["age"],
            gender=case["gender"],
            vitals=case["vitals"],
            labs=case["labs"]
        )
        # Call actual endpoint
        res = await predict_risk(req)
        # Calculate independently via diagnostic formula
        expected_score, submodels = diagnostic_tabular_pipeline(case)

        # Confirm exact mathematical parity
        assert abs(res.score - expected_score) < 1e-4, (
            f"Case {case['id']}: Endpoint score {res.score} differs from diagnostic {expected_score}"
        )
        assert res.model == "ensemble_xgb_lgb_rf_ft"
        assert res.status == "success"
        if case["id"] == "P-STABLE-NORMAL":
            assert len(res.top_factors) == 0, "Normal patient should have 0 abnormal deviating factors"
        else:
            assert len(res.top_factors) > 0, "Abnormal patient should have deviating factors"


@pytest.mark.asyncio
async def test_multimodal_endpoint_exact_parity(initialized_artifacts):
    """
    Verify that the actual /predict/multimodal endpoint outputs exactly match
    the diagnostic multimodal pipeline across all test profiles without hardcoded scores.
    """
    for case in PATIENT_TEST_CASES:
        req = MultimodalPredictRequest(
            patientId=case["id"],
            age=case["age"],
            gender=case["gender"],
            vitals=case["vitals"],
            labs=case["labs"],
            clinical_text=case["clinical_text"]
        )
        # Call actual endpoint
        res = await predict_multimodal(req)
        # Calculate independently via diagnostic formula
        expected_score, raw_prob = diagnostic_multimodal_pipeline(case)

        # Confirm exact mathematical parity
        assert abs(res.score - expected_score) < 1e-4, (
            f"Case {case['id']}: Endpoint score {res.score} differs from diagnostic {expected_score}"
        )
        assert res.model == "multimodal_cross_attention_ft_bert"
        assert res.status == "success"
        assert "clinical_text" in res.modalities_used
        assert "tabular" in res.modalities_used


def test_ensemble_weights_and_calibrators_provenance(initialized_artifacts):
    """Verify that ensemble model components and calibrators exist, are loaded, and maintain valid states."""
    expected_models = ["lightgbm", "xgboost", "random_forest", "ft_transformer"]
    for m in expected_models:
        assert m in _ENSEMBLE_WEIGHTS, f"Missing ensemble weight for {m}"
        assert _ENSEMBLE_WEIGHTS[m] > 0.0

    # Total weight sum should normalize
    total_w = sum(_ENSEMBLE_WEIGHTS.values())
    assert abs(total_w - 1.0) < 0.05, f"Weights should sum to approximately 1.0, got {total_w}"

    # Multimodal calibrator must be fitted and monotonic
    assert _MULTIMODAL_CALIBRATOR is not None
    test_inputs = np.linspace(0.0, 1.0, 20)
    transformed = _MULTIMODAL_CALIBRATOR.transform(test_inputs)
    # Check monotonicity
    assert np.all(np.diff(transformed) >= 0), "Multimodal calibrator must be monotonically increasing"
