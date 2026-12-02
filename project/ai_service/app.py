# HealthGuard AI / CareGuard AI — Python ML Microservice (FastAPI)
import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Ensure ai_service is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Ensure offline HuggingFace loading in sandboxed/offline environments
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from routers import report_router, predict_router, explain_router
from schemas import (
    PredictRequest,
    MultimodalPredictRequest,
    RiskPrediction,
    SbarReportRequest,
    SbarReportResponse,
    ModelsStatusResponse
)

load_dotenv()

app = FastAPI(
    title="CareGuard AI - Advanced Multimodal Clinical Risk Service",
    description="Multimodal clinical decision support microservice combining FT-Transformer, ClinicalBERT, Tree Ensembles, and SHAP explainability",
    version="2.0.0",
)

# CORS — allow Node.js backend and React dashboard to call this service
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include sub-routers with prefixes
app.include_router(report_router.router, prefix="/analyze", tags=["Report Analysis"])
app.include_router(predict_router.router, prefix="/predict", tags=["Risk Prediction"])
app.include_router(explain_router.router, prefix="/explain", tags=["Explainability"])


# Top-level route bindings matching Phase 8 API specification:
@app.post("/predict", response_model=RiskPrediction, tags=["Risk Prediction"])
def top_level_predict(request: PredictRequest):
    """Direct POST /predict endpoint for patient risk inference."""
    return predict_router.predict_risk(request)


@app.post("/predict/multimodal", response_model=RiskPrediction, tags=["Risk Prediction"])
def top_level_predict_multimodal(request: MultimodalPredictRequest):
    """Direct POST /predict/multimodal endpoint for tabular + clinical text fusion."""
    return predict_router.predict_multimodal(request)


@app.post("/reports/generate", response_model=SbarReportResponse, tags=["Clinical Reports"])
def top_level_generate_report(request: SbarReportRequest):
    """Direct POST /reports/generate endpoint for SBAR clinical summary."""
    return predict_router.generate_report_endpoint(request)


@app.get("/models/status", response_model=ModelsStatusResponse, tags=["Model Diagnostics"])
def top_level_models_status():
    """Direct GET /models/status reporting loaded models and available modalities."""
    return predict_router.models_status()


@app.get("/health")
def health_check():
    """GET /health service liveness probe."""
    return {
        "status": "ok",
        "service": "careguard-ai-ml",
        "version": "2.0.0",
        "models_loaded": True,
        "modalities": ["tabular", "clinical_text"]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
