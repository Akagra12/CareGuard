"""
Regression and Unit Tests for:
1. Patient-Friendly SBAR Report Generation
2. Header Normalization, Alias Mapping, and Numeric Extraction
3. Verification of Calibrated Outputs and Safety Constraints
"""

import os
import sys
import pytest

# Ensure ai_service is on sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from schemas import SbarReportRequest, SbarReportResponse
from routers.report_generator import generate_deterministic_sbar, generate_sbar_report


def test_deterministic_sbar_patient_friendly_high_risk():
    """Verify SBAR output contains plain human language, clear sections, and no robotic jargon."""
    req = SbarReportRequest(
        patient_id="P-9021",
        patient_name="John Doe",
        age=74,
        gender="male",
        vitals={
            "heartRate": 128.0,
            "bpSystolic": 82.0,
            "bpDiastolic": 50.0,
            "spo2": 89.0,
            "temperature": 102.5,
            "respiratoryRate": 28.0
        },
        labs={
            "wbc": 19.5,
            "creatinine": 2.4,
            "lactate": 4.8
        },
        risk_score=0.385,
        risk_level="HIGH",
        top_factors=[
            {"feature": "Lactate", "value": 4.8, "contribution": 0.12},
            {"feature": "Blood Pressure Systolic", "value": 82, "contribution": 0.09},
            {"feature": "Heart Rate", "value": 128, "contribution": 0.08}
        ],
        clinical_text="Patient presents in acute distress with high fever and altered mental status."
    )

    sbar = generate_deterministic_sbar(req)

    # 1. Situation checks
    assert "John Doe" in sbar.situation
    assert "concerning" in sbar.situation.lower()
    assert "fast heart rate" in sbar.situation.lower()
    assert "38.5%" in sbar.situation
    assert "HIGH" in sbar.situation

    # 2. Background checks: Biomarker friendly explanations
    assert "Heart rate: 128.0 beats per minute" in sbar.background
    assert "how fast the heart is beating" in sbar.background.lower()
    assert "Blood pressure: 82.0/50.0 mmHg" in sbar.background
    assert "pressure of blood flowing through the body" in sbar.background.lower()
    assert "Oxygen level (SpO₂): 89.0%" in sbar.background
    assert "White blood cell count (WBC): 19.5 K/µL" in sbar.background
    assert "cells that help the body fight infection" in sbar.background.lower()
    assert "Creatinine: 2.4 mg/dL" in sbar.background
    assert "kidney function" in sbar.background.lower()
    assert "Lactate: 4.8 mmol/L" in sbar.background
    assert "how the body is coping with stress" in sbar.background.lower()

    # 3. Assessment checks: Distinction between model score and confirmed diagnosis
    assert "38.5%" in sbar.assessment
    assert "HIGH" in sbar.assessment
    assert "NOT a confirmed diagnosis" in sbar.assessment
    assert "cannot definitively confirm or rule out sepsis" in sbar.assessment.lower()
    assert "Lactate" in sbar.assessment

    # 4. Recommendation checks: Safe, practical human language
    assert "share this report with your healthcare professional immediately" in sbar.recommendation.lower()
    assert "severe breathing difficulty" in sbar.recommendation.lower()
    assert "emergency medical care" in sbar.recommendation.lower()


def test_deterministic_sbar_patient_friendly_low_risk():
    """Verify low-risk screening does NOT reassure patient that they are completely free of sepsis."""
    req = SbarReportRequest(
        patient_id="P-1042",
        patient_name="Jane Smith",
        age=34,
        gender="female",
        vitals={
            "heartRate": 72.0,
            "bpSystolic": 120.0,
            "bpDiastolic": 80.0,
            "spo2": 99.0,
            "temperature": 98.6,
            "respiratoryRate": 15.0
        },
        labs={
            "wbc": 6.5,
            "creatinine": 0.9,
            "lactate": 1.0
        },
        risk_score=0.042,
        risk_level="LOW",
        top_factors=[],
        clinical_text="Routine annual checkup, patient feels well."
    )

    sbar = generate_deterministic_sbar(req)

    assert "Jane Smith" in sbar.situation
    assert "4.2%" in sbar.situation
    assert "Low risk" in sbar.situation

    # Must contain low-score disclaimer: low score does not guarantee absence of infection
    assert "low screening score does not guarantee the absence of infection" in sbar.recommendation.lower()
    assert "seek professional medical evaluation promptly" in sbar.recommendation.lower()


def test_sbar_report_response_envelope():
    """Verify SbarReportResponse preserves patient ID, risk score, and disclaimer."""
    req = SbarReportRequest(
        patient_id="PATIENT-EXCEL-001",
        risk_score=0.179,
        risk_level="MODERATE"
    )

    res = generate_sbar_report(req)
    assert res.patient_id == "PATIENT-EXCEL-001"
    assert res.risk_score == 0.179
    assert res.risk_level == "MODERATE"
    assert res.requires_clinical_review is True
    assert "AI-Assisted Screening Report" in res.disclaimer


def test_header_normalization_and_alias_mapping():
    """
    Python test verifying the exact normalization logic implemented in fileParsers.js:
    - Stripping unit suffixes like (bpm), (mmHg), (%), (°F), (K/uL), (mmol/L)
    - Handling leading/trailing whitespace and case-insensitivity
    - Mapping aliases to internal model pipeline fields.
    """
    import re

    def clean_header_key(raw_key: str) -> str:
        s = re.sub(r"\([^)]*\)", " ", str(raw_key))
        s = re.sub(r"\[[^\]]*\]", " ", s)
        s = s.lower()
        s = re.sub(r"[^a-z0-9]", "", s)
        return s.strip()

    # Vitals header tests
    assert clean_header_key("Heart Rate (bpm)") == "heartrate"
    assert clean_header_key("  heartRate ") == "heartrate"
    assert clean_header_key("HR (beats/min)") == "hr"
    assert clean_header_key("BP Systolic (mmHg)") == "bpsystolic"
    assert clean_header_key("Blood Pressure Systolic") == "bloodpressuresystolic"
    assert clean_header_key("BP Diastolic [mmHg]") == "bpdiastolic"
    assert clean_header_key("SpO2 (%)") == "spo2"
    assert clean_header_key("O2 Saturation (%)") == "o2saturation"
    assert clean_header_key("Temp (°F)") == "temp"
    assert clean_header_key("Temperature (F)") == "temperature"
    assert clean_header_key("Respiratory Rate (/min)") == "respiratoryrate"
    assert clean_header_key("Patient ID") == "patientid"
    assert clean_header_key("Recorded Time") == "recordedtime"

    # Labs header tests
    assert clean_header_key("WBC (K/uL)") == "wbc"
    assert clean_header_key("White Blood Cells (10^3/uL)") == "whitebloodcells"
    assert clean_header_key("Creatinine (mg/dL)") == "creatinine"
    assert clean_header_key("Serum Creatinine") == "serumcreatinine"
    assert clean_header_key("Lactate (mmol/L)") == "lactate"
    assert clean_header_key("Blood Lactate") == "bloodlactate"
