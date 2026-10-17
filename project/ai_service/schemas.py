from typing import Optional, List, Union, Dict, Any
from pydantic import BaseModel, Field
import time


class VitalsInput(BaseModel):
    heartRate: Optional[float] = Field(None, description="Heart rate (bpm)")
    bpSystolic: Optional[float] = Field(None, description="Systolic blood pressure (mmHg)")
    bpDiastolic: Optional[float] = Field(None, description="Diastolic blood pressure (mmHg)")
    spo2: Optional[float] = Field(None, description="Oxygen saturation (%)")
    respiratoryRate: Optional[float] = Field(None, description="Respiratory rate (/min)")
    temperature: Optional[float] = Field(None, description="Body temperature (°F)")


class LabsInput(BaseModel):
    wbc: Optional[float] = Field(None, description="White blood cell count (K/µL)")
    creatinine: Optional[float] = Field(None, description="Serum creatinine (mg/dL)")
    lactate: Optional[float] = Field(None, description="Blood lactate (mmol/L)")
    hemoglobin: Optional[float] = Field(None, description="Hemoglobin (g/dL)")
    platelets: Optional[float] = Field(None, description="Platelet count (K/µL)")
    bun: Optional[float] = Field(None, description="Blood urea nitrogen (mg/dL)")
    glucose: Optional[float] = Field(None, description="Blood glucose (mg/dL)")


class TopFactor(BaseModel):
    """A single feature contributing to the risk prediction."""
    feature: str = Field(..., description="Human-readable feature name")
    value: float = Field(..., description="Actual patient value")
    contribution: float = Field(..., description="Normalized contribution to risk score")


class TokenAttribution(BaseModel):
    """Token-level attribution for clinical text explainability."""
    token: str
    importance: float


class PredictRequest(BaseModel):
    patient_id: Optional[str] = Field(None, description="Patient identifier")
    encounter_id: Optional[str] = Field(None, description="Encounter / Consultation identifier")
    vitals: Optional[VitalsInput] = Field(default_factory=VitalsInput)
    labs: Optional[LabsInput] = Field(default_factory=LabsInput)
    age: Optional[int] = Field(None, description="Patient age in years")
    gender: Optional[Union[str, int]] = Field(None, description="Patient gender (male/female or 1/0)")
    clinical_text: Optional[str] = Field(None, description="Doctor notes / triage narrative / prescription")


class RiskPrediction(BaseModel):
    score: float = Field(..., ge=0, le=1, description="Calibrated risk probability 0-1")
    level: str = Field(..., description="low | moderate | high")
    confidence: float = Field(..., ge=0, le=1)
    model: str = Field("ensemble_xgb_lgb_rf_ft", description="Model architecture used")
    model_version: str = Field("2.0.0", description="Semantic model version")
    timestamp: str = Field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    modalities_available: List[str] = Field(default_factory=lambda: ["tabular"])
    modalities_used: List[str] = Field(default_factory=lambda: ["tabular"])
    top_factors: List[TopFactor] = Field(default_factory=list)
    text_token_attributions: List[TokenAttribution] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    disclaimer: str = Field(
        "CareGuard AI is an investigational clinical decision support prototype. "
        "Outputs do NOT constitute autonomous diagnosis or medical device clearance. "
        "Always rely on licensed clinical evaluation.",
        description="Mandatory clinical safety disclaimer"
    )
    status: str = "success"


class MultimodalPredictRequest(PredictRequest):
    """Alias / extended request for explicit multimodal inference."""
    pass


class SbarContent(BaseModel):
    situation: str = Field(..., description="Immediate clinical summary and acuity")
    background: str = Field(..., description="Patient background, history, and current encounter context")
    assessment: str = Field(..., description="Objective risk evaluation, key vital/lab drivers, and attribution")
    recommendation: str = Field(..., description="Suggested clinical actions, monitoring interval, and safety escalation")


class SbarReportRequest(BaseModel):
    patient_id: Optional[str] = "UNKNOWN"
    patient_name: Optional[str] = "Anonymous Patient"
    age: Optional[int] = 50
    gender: Optional[str] = "unknown"
    vitals: Optional[dict] = Field(default_factory=dict)
    labs: Optional[dict] = Field(default_factory=dict)
    risk_score: float = Field(..., ge=0, le=1)
    risk_level: str = Field(...)
    top_factors: Optional[List[dict]] = Field(default_factory=list)
    clinical_text: Optional[str] = None


class SbarReportResponse(BaseModel):
    report_id: str
    timestamp: str
    patient_id: str
    risk_score: float
    risk_level: str
    sbar: SbarContent
    ai_generated: bool = True
    model_used: str = "llama-3.1-70b-versatile"
    requires_clinical_review: bool = True
    disclaimer: str = (
        "AI-Generated SBAR Clinical Summary. This report was generated by an AI assistant "
        "and is intended exclusively to support clinician workflow. It does NOT replace "
        "independent professional clinical judgment or direct patient assessment."
    )
    status: str = "success"


class ShapFeature(BaseModel):
    feature: str
    value: float
    contribution: float


class ShapExplanation(BaseModel):
    explanations: List[ShapFeature] = []
    text_attributions: List[TokenAttribution] = []
    disclaimer: str = (
        "Attribution scores reflect mathematical model feature contributions, "
        "not confirmed clinical etiology or biological causation."
    )
    status: str = "success"


class ReportRequest(BaseModel):
    file_path: str


class MedicineInfo(BaseModel):
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None


class ExtractedData(BaseModel):
    vitals: dict = {}
    labs: dict = {}
    medicines: List[MedicineInfo] = []
    raw_text: str = ""
    status: str = "success"


class ModelsStatusResponse(BaseModel):
    status: str
    active_models: Dict[str, bool]
    modalities: Dict[str, Any]
    thresholds: Dict[str, float]
    versions: Dict[str, str]
    disclaimer: str
