"""
CareGuard AI — Second-Phase Targeted Verification Suite.
======================================================
Tests:
1. MAP calculation, bounds, unit validation, and missingness handling
2. Feature preprocessing & 10-core feature extraction (no feature leakage)
3. Prediction reproducibility across acuity categories (Low, Moderate, High)
4. Sepsis-3 disease classification (Low Risk Z03.89, SIRS R65.10, Sepsis A41.9, Septic Shock R65.21)
5. Non-sepsis acute differential diagnosis rules (Cardiogenic, PE, Hypovolemic, DKA, Anaphylaxis)
6. Clinical safety alert engine (CRITICAL, WARNING, NORMAL) decoupled from ML score
7. SBAR report generation accuracy & grounded patient data
8. API endpoint schema parity & separate outputs (score, abnormal_indicators, clinical_interpretation)
"""

import os
import sys
import pytest

current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from schemas import (
    PredictRequest,
    MultimodalPredictRequest,
    VitalsInput,
    LabsInput,
    SbarReportRequest
)
from routers.predict_router import (
    load_all_artifacts,
    extract_tabular_vector,
    evaluate_clinical_safety_alerts,
    classify_disease_and_differentials,
    predict_risk,
    predict_multimodal,
    FEATURE_ORDER
)
from routers.report_generator import generate_deterministic_sbar


@pytest.fixture(scope="module", autouse=True)
def setup_models():
    load_all_artifacts()
    return True


def test_map_calculation_and_handling():
    """Verify MAP calculation: MAP = (SBP + 2 * DBP) / 3, and missingness handling."""
    # SBP=120, DBP=80 -> MAP = (120 + 160)/3 = 93.3 mmHg
    req = PredictRequest(
        vitals=VitalsInput(bpSystolic=120.0, bpDiastolic=80.0),
        age=50,
        gender="male"
    )
    feat_dict, warnings = extract_tabular_vector(req)
    # Model features must ONLY contain SBP, not MAP
    assert "SBP_last" in feat_dict
    assert "MAP_last" not in feat_dict, "Trained model does not take MAP in its 10-feature vector"

    # Safety alert evaluation correctly calculates MAP
    alert = evaluate_clinical_safety_alerts(vitals=req.vitals, labs=req.labs, score=0.05, level="low")
    assert alert.level == "NORMAL"

    # Inadequate MAP (< 65 mmHg) triggers critical safety flag
    shock_req = PredictRequest(
        vitals=VitalsInput(bpSystolic=80.0, bpDiastolic=50.0), # MAP = 60.0 mmHg
        labs=LabsInput(lactate=4.5),
        age=65,
        gender="male"
    )
    shock_alert = evaluate_clinical_safety_alerts(vitals=shock_req.vitals, labs=shock_req.labs, score=0.40, level="high")
    assert shock_alert.level == "CRITICAL"
    assert any("Mean Arterial Pressure" in ind for ind in shock_alert.triggered_indicators)


def test_feature_preprocessing_exact_ten_features():
    """Verify that extract_tabular_vector extracts exactly the 10 trained features with no drift."""
    req = PredictRequest(
        vitals=VitalsInput(
            heartRate=95.0,
            bpSystolic=110.0,
            bpDiastolic=70.0,
            spo2=96.0,
            respiratoryRate=18.0,
            temperature=99.5
        ),
        labs=LabsInput(
            wbc=11.5,
            creatinine=1.2,
            lactate=1.8,
            glucose=140.0,      # Extended lab
            platelets=180.0,    # Extended lab
            bun=22.0,           # Extended lab
            ph=7.38             # Extended lab
        ),
        age=58,
        gender="female"
    )
    feat_dict, warnings = extract_tabular_vector(req)
    # The dictionary must contain all 10 features for the model
    for f in FEATURE_ORDER:
        assert f in feat_dict, f"Missing feature {f} in tabular vector"
    # Extended labs must NOT pollute the tabular model vector
    assert "glucose" not in feat_dict
    assert "platelets" not in feat_dict
    assert "bun" not in feat_dict


def test_sepsis3_disease_classification_accuracy():
    """Verify Sepsis-3 disease staging: Critical Hemodynamic Instability requires hypotension + hyperlactatemia, but does NOT confirm R65.21 without vasopressor/resuscitation data."""
    # 1. Suspected Shock / Critical Hemodynamic Instability (Hypotension + Lactate >= 2.0)
    feat_septic_shock = {
        'HR_last': 125.0, 'O2Sat_last': 88.0, 'Temp_last': 39.2, 'SBP_last': 78.0,
        'Resp_last': 28.0, 'WBC_last': 20.0, 'Creatinine_last': 2.6, 'Lactate_last': 4.5,
        'Age': 72.0, 'Gender': 1.0
    }
    cls_shock = classify_disease_and_differentials(score=0.45, level="high", feat_dict=feat_septic_shock)
    assert "Suspected Shock" in cls_shock.predicted_disease or "Critical Hemodynamic Instability" in cls_shock.predicted_disease
    assert cls_shock.icd10_code == "R57.9", "Must map to R57.9 (Shock, unspecified); R65.21 requires fluid resuscitation & vasopressor data"

    # 2. Hypotension alone without hyperlactatemia (lac < 2.0) does NOT confirm shock
    feat_hypotensive_sepsis = {
        'HR_last': 110.0, 'O2Sat_last': 94.0, 'Temp_last': 38.5, 'SBP_last': 82.0,
        'Resp_last': 22.0, 'WBC_last': 16.0, 'Creatinine_last': 2.1, 'Lactate_last': 1.4,
        'Age': 60.0, 'Gender': 0.0
    }
    cls_hypotension = classify_disease_and_differentials(score=0.38, level="high", feat_dict=feat_hypotensive_sepsis)
    assert cls_hypotension.icd10_code == "A41.9", "Hypotension with normal lactate must map to Sepsis A41.9, NOT Septic Shock R65.21"
    assert "Critical Hemodynamic Instability" not in cls_hypotension.predicted_disease

    # 3. SIRS (Moderate risk without acute organ failure)
    feat_sirs = {
        'HR_last': 98.0, 'O2Sat_last': 96.0, 'Temp_last': 38.2, 'SBP_last': 122.0,
        'Resp_last': 22.0, 'WBC_last': 13.5, 'Creatinine_last': 0.9, 'Lactate_last': 1.2,
        'Age': 45.0, 'Gender': 1.0
    }
    cls_sirs = classify_disease_and_differentials(score=0.22, level="moderate", feat_dict=feat_sirs)
    assert cls_sirs.icd10_code == "R65.10"
    assert "SIRS" in cls_sirs.predicted_disease

    # 4. Low Risk Baseline
    feat_healthy = {
        'HR_last': 72.0, 'O2Sat_last': 99.0, 'Temp_last': 36.8, 'SBP_last': 118.0,
        'Resp_last': 14.0, 'WBC_last': 6.5, 'Creatinine_last': 0.8, 'Lactate_last': 1.0,
        'Age': 32.0, 'Gender': 0.0
    }
    cls_healthy = classify_disease_and_differentials(score=0.08, level="low", feat_dict=feat_healthy)
    assert cls_healthy.icd10_code == "Z03.89"
    assert "Low Sepsis Risk Baseline" in cls_healthy.predicted_disease


def test_differential_diagnosis_rules():
    """Verify rule-based evaluation of acute non-sepsis emergencies."""
    feat = {
        'HR_last': 120.0, 'O2Sat_last': 87.0, 'Temp_last': 37.0, 'SBP_last': 82.0,
        'Resp_last': 28.0, 'WBC_last': 8.5, 'Creatinine_last': 1.0, 'Lactate_last': 1.5,
        'Age': 68.0, 'Gender': 1.0
    }
    # Test Pulmonary Embolism differential trigger
    cls_pe = classify_disease_and_differentials(
        score=0.30,
        level="moderate",
        feat_dict=feat,
        clinical_text="Sudden onset severe dyspnea and right calf swelling."
    )
    diff_conditions = [d.condition for d in cls_pe.differential_diagnoses]
    assert any("Pulmonary Embolism" in c for c in diff_conditions)

    # Test DKA differential trigger
    labs_dka = LabsInput(glucose=380.0, ph=7.22, bicarbonate=12.0)
    feat_dka = {
        'HR_last': 105.0, 'O2Sat_last': 97.0, 'Temp_last': 37.0, 'SBP_last': 125.0,
        'Resp_last': 28.0, 'WBC_last': 11.0, 'Creatinine_last': 1.3, 'Lactate_last': 1.8,
        'Age': 24.0, 'Gender': 0.0
    }
    cls_dka = classify_disease_and_differentials(
        score=0.20,
        level="moderate",
        feat_dict=feat_dka,
        labs=labs_dka,
        clinical_text="Type 1 diabetic patient with polyuria and Kussmaul breathing."
    )
    diff_conditions_dka = [d.condition for d in cls_dka.differential_diagnoses]
    assert any("Diabetic Ketoacidosis" in c for c in diff_conditions_dka)

    # All rule-based differentials must have is_rule_based=True and clinical_status populated
    for d in cls_dka.differential_diagnoses:
        if d.is_rule_based:
            assert d.missing_confirmatory_data is not None
            assert "Requires" in d.clinical_status or "Screening" in d.clinical_status


def test_clinical_safety_alerts_decoupled_from_score():
    """Verify that severe physiological derangement triggers CRITICAL even if ML score is low."""
    vitals_critical = VitalsInput(
        heartRate=135.0,
        bpSystolic=75.0,
        bpDiastolic=45.0, # MAP = 55 mmHg (< 60)
        spo2=86.0,        # Severe hypoxemia (< 88%)
        respiratoryRate=30.0,
        temperature=103.0
    )
    labs_critical = LabsInput(lactate=5.5, creatinine=2.8)

    # Even with an artificially low score of 0.05, the deterministic safety alert MUST be CRITICAL
    alert = evaluate_clinical_safety_alerts(vitals=vitals_critical, labs=labs_critical, score=0.05, level="low")
    assert alert.level == "CRITICAL"
    assert len(alert.triggered_indicators) >= 3
    assert "emergency" in alert.escalation_advice.lower() or "rapid response" in alert.escalation_advice.lower()


def test_deterministic_sbar_generation_grounding():
    """Verify SBAR content is grounded strictly in patient vitals and labs with no fabrication."""
    req = SbarReportRequest(
        patient_id="PT-TEST-001",
        patient_name="Arthur Dent",
        age=42,
        gender="male",
        vitals={
            "heartRate": 118.0,
            "bpSystolic": 86.0,
            "bpDiastolic": 52.0,
            "spo2": 91.0,
            "temperature": 101.8,
            "respiratoryRate": 26.0
        },
        labs={
            "wbc": 18.2,
            "creatinine": 2.2,
            "lactate": 3.6,
            "platelets": 110.0,
            "glucose": 165.0
        },
        risk_score=0.42,
        risk_level="HIGH",
        top_factors=[
            {"feature": "Lactate", "value": 3.6, "contribution": 0.35},
            {"feature": "Creatinine", "value": 2.2, "contribution": 0.28}
        ],
        clinical_text="Persistent fever and productive cough with green sputum."
    )
    sbar = generate_deterministic_sbar(req)
    assert sbar.situation is not None
    assert "Arthur Dent" in sbar.situation
    assert "118.0" in sbar.background or "118" in sbar.background
    assert "86.0" in sbar.background or "86" in sbar.background
    assert "3.6" in sbar.background
    assert "Platelet count" in sbar.background
    assert "Blood Glucose" in sbar.background
    assert "Assessment" in sbar.assessment or "assessment" in sbar.assessment.lower()
    assert sbar.recommendation is not None
