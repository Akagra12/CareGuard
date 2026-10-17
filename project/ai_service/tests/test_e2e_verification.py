"""
Comprehensive Deep Verification Script for CareGuard AI Microservice.
Tests end-to-end:
1. GET /health
2. GET /models/status
3. POST /predict (4-model tabular ensemble)
4. POST /predict/multimodal (FT-Transformer + ClinicalBERT + Cross-Attention)
5. POST /explain/shap (TreeSHAP + Integrated Gradients token attribution)
6. POST /reports/generate (Grounded SBAR clinical handover generation)
"""

import os
import sys
import time
from fastapi.testclient import TestClient

# Ensure ai_service is on sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from app import app

client = TestClient(app)


def run_deep_verification():
    print("=" * 70)
    print("[*] CAREGUARD AI - FINAL DEEP VERIFICATION SUITE")
    print("=" * 70)

    # 1. Health check
    t0 = time.time()
    res_health = client.get("/health")
    latency_health = (time.time() - t0) * 1000
    assert res_health.status_code == 200, f"Health check failed: {res_health.text}"
    print(f"[OK] GET /health: 200 OK ({latency_health:.1f}ms) -> {res_health.json()}")

    # 2. Models Status
    t0 = time.time()
    res_status = client.get("/models/status")
    latency_status = (time.time() - t0) * 1000
    assert res_status.status_code == 200, f"Status failed: {res_status.text}"
    status_data = res_status.json()
    print(f"[OK] GET /models/status: 200 OK ({latency_status:.1f}ms)")
    print(f"    Active Models: {status_data['active_models']}")
    print(f"    Modalities: {status_data['modalities']}")
    print(f"    Thresholds: {status_data['thresholds']}")

    # 3. Tabular Prediction: Septic Preset
    septic_payload = {
        "vitals": {
            "heartRate": 132.0,
            "bpSystolic": 78.0,
            "bpDiastolic": 48.0,
            "spo2": 87.0,
            "respiratoryRate": 29.0,
            "temperature": 103.5
        },
        "labs": {
            "wbc": 22.0,
            "creatinine": 2.8,
            "lactate": 5.2
        },
        "age": 74,
        "gender": "male"
    }
    t0 = time.time()
    res_pred_septic = client.post("/predict", json=septic_payload)
    latency_pred_septic = (time.time() - t0) * 1000
    assert res_pred_septic.status_code == 200
    septic_pred = res_pred_septic.json()
    print(f"\n[OK] POST /predict (Septic Patient Preset): 200 OK ({latency_pred_septic:.1f}ms)")
    print(f"    Risk Score: {septic_pred['score']} | Level: {septic_pred['level'].upper()} | Confidence: {septic_pred['confidence']}")
    print(f"    Top Contributing Physiological Factors:")
    for f in septic_pred['top_factors'][:3]:
        print(f"      - {f['feature']} (contrib: {f['contribution']})")
    assert septic_pred['level'] == "high", f"Expected 'high', got {septic_pred['level']}"
    assert septic_pred['score'] >= 0.35

    # 4. Tabular Prediction: Healthy Preset
    healthy_payload = {
        "vitals": {
            "heartRate": 68.0,
            "bpSystolic": 118.0,
            "bpDiastolic": 76.0,
            "spo2": 99.0,
            "respiratoryRate": 14.0,
            "temperature": 98.4
        },
        "labs": {
            "wbc": 6.2,
            "creatinine": 0.85,
            "lactate": 1.1
        },
        "age": 28,
        "gender": "female"
    }
    t0 = time.time()
    res_pred_healthy = client.post("/predict", json=healthy_payload)
    latency_pred_healthy = (time.time() - t0) * 1000
    assert res_pred_healthy.status_code == 200
    healthy_pred = res_pred_healthy.json()
    print(f"\n[OK] POST /predict (Healthy Patient Preset): 200 OK ({latency_pred_healthy:.1f}ms)")
    print(f"    Risk Score: {healthy_pred['score']} | Level: {healthy_pred['level'].upper()}")
    assert healthy_pred['level'] == "low", f"Expected 'low', got {healthy_pred['level']}"
    assert healthy_pred['score'] < 0.15

    # 5. Multimodal Prediction: Tabular + Clinical Narrative
    multimodal_payload = {
        **septic_payload,
        "clinical_text": "Patient admitted with fever, tachycardia, altered mental status. High lactate refractory to initial fluid bolus. Suspected severe sepsis."
    }
    t0 = time.time()
    res_multimodal = client.post("/predict/multimodal", json=multimodal_payload)
    latency_multimodal = (time.time() - t0) * 1000
    assert res_multimodal.status_code == 200
    mm_pred = res_multimodal.json()
    print(f"\n[OK] POST /predict/multimodal (Vitals + Doctor Notes): 200 OK ({latency_multimodal:.1f}ms)")
    print(f"    Model Architecture: {mm_pred['model']} (v{mm_pred['model_version']})")
    print(f"    Modalities Active: {mm_pred['modalities_used']}")
    print(f"    Calibrated Multimodal Risk Score: {mm_pred['score']} | Level: {mm_pred['level'].upper()}")
    print(f"    Clinical Text Token Attributions (Integrated Gradients top 5):")
    for t in mm_pred.get('text_token_attributions', [])[:5]:
        print(f"      - '{t['token']}': {t['importance']}")
    assert mm_pred['score'] >= 0.15, f"Expected risk >= 0.15, got {mm_pred['score']}"
    assert mm_pred['level'] in ["moderate", "high"], f"Expected moderate or high, got {mm_pred['level']}"
    assert "clinical_text" in mm_pred['modalities_used']
    assert "tabular" in mm_pred['modalities_used']

    # 6. Multimodal Prediction without Notes (Missing Modality Handling)
    multimodal_no_notes = {
        **healthy_payload,
        "clinical_text": ""
    }
    t0 = time.time()
    res_mm_no_notes = client.post("/predict/multimodal", json=multimodal_no_notes)
    latency_no_notes = (time.time() - t0) * 1000
    assert res_mm_no_notes.status_code == 200
    mm_no_notes = res_mm_no_notes.json()
    print(f"\n[OK] POST /predict/multimodal (Missing Clinical Notes Handling): 200 OK ({latency_no_notes:.1f}ms)")
    print(f"    Modalities Active: {mm_no_notes['modalities_used']}")
    print(f"    Risk Score: {mm_no_notes['score']} | Level: {mm_no_notes['level'].upper()}")
    assert "clinical_text" not in mm_no_notes['modalities_used']
    assert any("narrative not provided" in w.lower() for w in mm_no_notes['warnings'])

    # 7. Explainability: TreeSHAP on Tabular + Integrated Gradients on Notes
    explain_payload = {
        **septic_payload,
        "clinical_text": "Hypotension and metabolic acidosis present. Broad-spectrum antibiotics initiated."
    }
    t0 = time.time()
    res_explain = client.post("/explain/shap", json=explain_payload)
    latency_explain = (time.time() - t0) * 1000
    assert res_explain.status_code == 200
    explain_data = res_explain.json()
    print(f"\n[OK] POST /explain/shap (Dual-Modality Explainability): 200 OK ({latency_explain:.1f}ms)")
    print(f"    TreeSHAP Physiological Features (Top 3):")
    for e in explain_data['explanations'][:3]:
        print(f"      - {e['feature']}: value={e['value']}, contribution={e['contribution']:+.4f}")
    print(f"    ClinicalBERT Token Attributions (Top 3):")
    for t in explain_data['text_attributions'][:3]:
        print(f"      - '{t['token']}': {t['importance']}")
    print(f"    Mandatory Disclaimer: \"{explain_data['disclaimer']}\"")
    assert len(explain_data['explanations']) > 0
    assert len(explain_data['text_attributions']) > 0

    # 8. SBAR Report Generation (Grounded Clinical Handover)
    sbar_payload = {
        "patient_id": "PT-VERIFY-101",
        "patient_name": "Eleanor Vance",
        "age": 74,
        "gender": "female",
        "vitals": septic_payload["vitals"],
        "labs": septic_payload["labs"],
        "risk_score": mm_pred["score"],
        "risk_level": mm_pred["level"],
        "top_factors": mm_pred["top_factors"],
        "clinical_text": "Lactate 5.2 mmol/L, persistent hypotension after crystalloid infusion."
    }
    t0 = time.time()
    res_sbar = client.post("/reports/generate", json=sbar_payload)
    latency_sbar = (time.time() - t0) * 1000
    assert res_sbar.status_code == 200
    sbar_data = res_sbar.json()
    print(f"\n[OK] POST /reports/generate (Evidence-Grounded SBAR Report): 200 OK ({latency_sbar:.1f}ms)")
    print(f"    Report ID: {sbar_data['report_id']} | Model Used: {sbar_data['model_used']}")
    print(f"    Requires Clinical Review: {sbar_data['requires_clinical_review']}")
    print(f"    [S] SITUATION:      {sbar_data['sbar']['situation']}")
    print(f"    [B] BACKGROUND:     {sbar_data['sbar']['background']}")
    print(f"    [A] ASSESSMENT:     {sbar_data['sbar']['assessment']}")
    print(f"    [R] RECOMMENDATION: {sbar_data['sbar']['recommendation']}")
    print(f"    Mandatory Disclaimer: \"{sbar_data['disclaimer']}\"")
    assert sbar_data['risk_score'] == mm_pred['score']
    assert sbar_data['risk_level'] == mm_pred['level']
    assert sbar_data['requires_clinical_review'] is True

    print("\n" + "=" * 70)
    print("[*] ALL END-TO-END DEEP VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


def test_deep_verification():
    run_deep_verification()


if __name__ == "__main__":
    run_deep_verification()
