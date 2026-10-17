"""
End-to-End Automated Test Suite for CareGuard AI Microservice.
Verifies:
1. FT-Transformer forward pass, shapes, and representation extraction
2. ClinicalBERT text encoder, text normalization, and safe handling of empty notes
3. Multimodal Cross-Attention fusion with modality-availability masks
4. 4-Model Ensemble soft-voting risk inference (Septic vs Normal presets)
5. Structured SBAR report generation with safety constraints
6. Models diagnostic status endpoint
"""

import os
import sys
import pytest
import torch

# Ensure ai_service root is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_root = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_root not in sys.path:
    sys.path.insert(0, ai_service_root)

from models.ft_transformer import FTTransformer, TabularIntegrationModule
from models.clinical_text_encoder import ClinicalTextEncoder
from models.multimodal_fusion import MultimodalFusion
from schemas import (
    PredictRequest,
    MultimodalPredictRequest,
    VitalsInput,
    LabsInput,
    SbarReportRequest
)
import routers.predict_router as pr
from routers.report_generator import generate_sbar_report
from routers.explain_router import get_shap_explanation


def test_ft_transformer_architecture():
    """Verify FT-Transformer forward pass and representation dimensions."""
    model = FTTransformer(
        n_num_features=9,
        cat_cardinalities=[2],
        d_token=64,
        n_blocks=2,
        n_heads=4,
        ffn_factor=4.0,
        dropout=0.1,
        n_classes=1
    )
    model.eval()

    x_num = torch.randn(2, 9)
    x_cat = torch.tensor([[0], [1]], dtype=torch.long)

    logits, rep = model(x_num, x_cat)

    assert logits.shape == (2, 1), f"Unexpected logits shape: {logits.shape}"
    assert rep.shape == (2, 64), f"Unexpected representation shape: {rep.shape}"
    assert not torch.isnan(logits).any(), "Logits contain NaNs"


def test_clinical_text_encoder():
    """Verify ClinicalBERT text cleaning, missing note handling, and token attribution."""
    encoder = ClinicalTextEncoder(max_length=64)

    # 1. Normal note
    note = "Patient febrile, tachycardic with elevated lactate. Suspected sepsis."
    embs, mask = encoder([note])
    assert embs.shape[0] == 1
    assert embs.shape[1] == 768
    assert mask[0].item() == 1.0

    # 2. Empty / whitespace note
    empty_embs, empty_mask = encoder(["   ", None])
    assert empty_mask[0].item() == 0.0
    assert empty_mask[1].item() == 0.0
    assert torch.equal(empty_embs[0], torch.zeros_like(empty_embs[0]))

    # 3. Token attribution
    tokens = encoder.explain_tokens(note)
    assert len(tokens) > 0
    assert "token" in tokens[0] and "importance" in tokens[0]


def test_multimodal_cross_attention_fusion():
    """Verify Multimodal Cross-Attention fusion with modality masks."""
    fusion = MultimodalFusion(d_tab=64, d_text=768, d_fusion=128, n_heads=4)
    fusion.eval()

    h_tab = torch.randn(2, 64)
    h_text = torch.randn(2, 768)

    # Both modalities present
    logits_both, meta_both = fusion(h_tab, h_text, tab_mask=torch.ones(2, 1), text_mask=torch.ones(2, 1))
    assert logits_both.shape == (2, 1)
    assert meta_both["text_active"] is True

    # Missing text modality (mask = 0)
    logits_no_text, meta_no_text = fusion(h_tab, None, tab_mask=torch.ones(2, 1), text_mask=torch.zeros(2, 1))
    assert logits_no_text.shape == (2, 1)
    assert meta_no_text["text_active"] is False


@pytest.mark.asyncio
async def test_predict_risk_ensemble_septic_preset():
    """Verify 4-model ensemble identifies septic patient as HIGH risk."""
    req = PredictRequest(
        vitals=VitalsInput(
            heartRate=130.0,
            bpSystolic=80.0,
            bpDiastolic=50.0,
            spo2=88.0,
            respiratoryRate=28.0,
            temperature=103.0
        ),
        labs=LabsInput(
            wbc=21.0,
            creatinine=2.6,
            lactate=5.0
        ),
        age=72,
        gender="male"
    )

    pred = await pr.predict_risk(req)

    assert pred.status == "success"
    assert pred.level == "high", f"Expected 'high', got: {pred.level}"
    assert pred.score >= 0.35, f"Expected risk >= 0.35, got: {pred.score}"
    assert len(pred.top_factors) > 0, "Top contributing factors should be populated"
    assert any("Lactate" in f.feature for f in pred.top_factors)
    assert "CareGuard AI is an investigational" in pred.disclaimer


@pytest.mark.asyncio
async def test_predict_risk_ensemble_healthy_preset():
    """Verify 4-model ensemble identifies healthy patient as LOW risk."""
    req = PredictRequest(
        vitals=VitalsInput(
            heartRate=70.0,
            bpSystolic=120.0,
            bpDiastolic=80.0,
            spo2=99.0,
            respiratoryRate=14.0,
            temperature=98.6
        ),
        labs=LabsInput(
            wbc=6.0,
            creatinine=0.9,
            lactate=1.0
        ),
        age=30,
        gender="female"
    )

    pred = await pr.predict_risk(req)

    assert pred.status == "success"
    assert pred.level == "low", f"Expected 'low', got: {pred.level}"
    assert pred.score < 0.15, f"Expected risk < 0.15, got: {pred.score}"


@pytest.mark.asyncio
async def test_predict_multimodal():
    """Verify multimodal prediction endpoint fuses notes and vitals."""
    req = MultimodalPredictRequest(
        vitals=VitalsInput(heartRate=115.0, bpSystolic=92.0, spo2=91.0, respiratoryRate=24.0, temperature=101.5),
        labs=LabsInput(wbc=16.0, lactate=3.2),
        age=65,
        gender="male",
        clinical_text="Elderly patient presenting with acute dyspnea and productive cough. Lung crackles noted."
    )

    pred = await pr.predict_multimodal(req)

    assert pred.status == "success"
    assert "tabular" in pred.modalities_used
    assert "clinical_text" in pred.modalities_used
    assert len(pred.text_token_attributions) > 0


def test_sbar_report_generation():
    """Verify SBAR clinical report generates Situation, Background, Assessment, Recommendation."""
    req = SbarReportRequest(
        patient_id="PT-9012",
        patient_name="Harold Finch",
        age=68,
        gender="male",
        vitals={"heartRate": 122, "bpSystolic": 86, "spo2": 90},
        labs={"wbc": 18.2, "lactate": 4.1},
        risk_score=0.48,
        risk_level="HIGH",
        top_factors=[{"feature": "Lactate", "value": 4.1, "contribution": 1.1}],
        clinical_text="Hypotension refractory to fluid bolus."
    )

    report = generate_sbar_report(req)

    assert report.status == "success"
    assert report.ai_generated is True
    assert report.requires_clinical_review is True
    assert len(report.sbar.situation) > 10
    assert len(report.sbar.background) > 10
    assert len(report.sbar.assessment) > 10
    assert len(report.sbar.recommendation) > 10


@pytest.mark.asyncio
async def test_models_status():
    """Verify models status endpoint returns accurate diagnostics."""
    status = await pr.models_status()

    assert status.status == "operational"
    assert status.active_models["lightgbm"] is True
    assert status.active_models["xgboost"] is True
    assert status.active_models["random_forest"] is True
    assert status.active_models["ft_transformer"] is True
    assert status.active_models["tabular_integration_module"] is True
    assert status.active_models["clinical_bert"] is True
    assert status.active_models["multimodal_cross_attention"] is True
    assert "ecg_12lead" in status.modalities["future_registered"]


def test_tabular_integration_module():
    """Verify TabularIntegrationModule fuses FT-Transformer representation and XGBoost score."""
    mod = TabularIntegrationModule(d_ft=64, d_xgb_proj=16, d_out=64)
    mod.eval()

    h_ft = torch.randn(4, 64)
    xgb_score = torch.tensor([[0.12], [0.85], [0.45], [0.03]], dtype=torch.float32)

    h_tab, logits = mod(h_ft, xgb_score)

    assert h_tab.shape == (4, 64), f"Expected (4, 64), got {h_tab.shape}"
    assert logits.shape == (4, 1), f"Expected (4, 1), got {logits.shape}"
    assert not torch.isnan(h_tab).any(), "NaNs detected in tabular representation"


@pytest.mark.asyncio
async def test_explain_shap_and_integrated_gradients():
    """Verify SHAP TreeExplainer and ClinicalBERT Integrated Gradients token attribution."""
    req = PredictRequest(
        vitals=VitalsInput(heartRate=125.0, bpSystolic=85.0, spo2=89.0, respiratoryRate=26.0, temperature=102.2),
        labs=LabsInput(wbc=19.5, creatinine=2.1, lactate=4.5),
        age=70,
        gender="male",
        clinical_text="Patient admitted in septic shock. Lactate refractory to fluid resuscitation."
    )

    explanation = await get_shap_explanation(req)

    assert explanation.status == "success"
    assert len(explanation.explanations) > 0, "Tabular SHAP explanations should not be empty"
    assert len(explanation.text_attributions) > 0, "Clinical text attributions should not be empty"
    # Check that highest attribution features are captured
    features = [e.feature for e in explanation.explanations]
    assert any("Lactate" in f or "Blood Lactate" in f for f in features)
    assert any(t.token for t in explanation.text_attributions)
    assert "TreeSHAP" in explanation.disclaimer

