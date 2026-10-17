# 🏥 CareGuard AI / HealthGuard AI

### Multimodal Clinical Risk-Monitoring, Sepsis Screening & Real-Time Alert System

CareGuard AI is an advanced, end-to-end clinical decision-support system engineered to detect early physiological decompensation and sepsis in hospitalized patients. It integrates structured vital sign & laboratory observations with unstructured doctor notes and prescriptions via **deep learning transformers**, **tree ensembles**, **cross-attention multimodal fusion**, **SHAP explainability**, and **Groq LLaMA SBAR clinical reporting**.

---

## 🏛️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        React 19 Frontend (Vite)                       │
│  - Real-time Clinician ICU Dashboard (Socket.IO Live Alert Feed)       │
│  - Patient Queue sorted by Sepsis Risk Score (Low / Moderate / High)   │
│  - Interactive Multimodal Simulator & Clinical Presets                 │
│  - SBAR Clinical Handover Report Viewer                                │
│  - SHAP Attribution & ClinicalBERT Token Attribution Visualizer        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ HTTP REST + WebSocket
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   Node.js / Express Backend (Port 5000)                │
│  - HTTP Server + Socket.IO Room Broadcast (`icu_ward`)                 │
│  - Alert Engine: Thresholding, Escalation & Fatigue Deduplication      │
│  - MongoDB Data Layer: Patients, Consultations, Alerts, Audit Logs     │
│  - Secure Python Microservice Bridge (Timeout-Aware REST Client)       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Internal REST
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   FastAPI Python AI Microservice (Port 8000)          │
│                                                                        │
│  ┌────────────────────────────┐      ┌──────────────────────────────┐  │
│  │ Structured Clinical Data   │      │ Clinical Text / Doctor Notes │  │
│  │ - 4-Model Tabular Ensemble │      │ - Bio_ClinicalBERT (768-dim) │  │
│  │   • PyTorch FT-Transformer │      │ - Token-level Attribution    │  │
│  │   • XGBoost + Calibrator   │      │ - Missing-note Masking       │  │
│  │   • LightGBM               │      └──────────────┬───────────────┘  │
│  │   • Random Forest          │                     │                  │
│  └─────────────┬──────────────┘                     │                  │
│                │                                    │                  │
│                └──────────────┐      ┌──────────────┘                  │
│                               ▼      ▼                                 │
│                    ┌────────────────────────────┐                      │
│                    │ Multimodal Cross-Attention │                      │
│                    │       Fusion Module        │                      │
│                    │ - Shared Embedding Space   │                      │
│                    │ - Modality-Availability    │                      │
│                    │ - Future Modality Registry │                      │
│                    └──────────────┬─────────────┘                      │
│                                   ▼                                    │
│                    ┌────────────────────────────┐                      │
│                    │ Calibrated Risk & SBAR Gen │                      │
│                    │ - SHAP Feature Importance  │                      │
│                    │ - Groq LLaMA-3.1-70B SBAR  │                      │
│                    └────────────────────────────┘                      │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🏆 Model Benchmarks & Validation Metrics

Evaluated on the **PhysioNet 2019 Sepsis Challenge** dataset (**40,336 ICU patients**). Models were trained with patient-level stratified splitting (**32,268 Train** / **4,034 Validation** / **4,034 Held-Out Test**) to strictly prevent data leakage.

| Model Architecture | Test AUROC | Test AUPRC | Brier Score | Sensitivity | Specificity | F1 Score | Notes |
|---|---|---|---|---|---|---|---|
| **LightGBM** | **0.8241** | 0.3495 | 0.0579 | 0.0870 | 0.9960 | 0.1529 | Tree baseline |
| **XGBoost (Calibrated)** | **0.8225** | **0.3567** | 0.0574 | 0.0950 | 0.9950 | 0.1650 | Tree baseline |
| **PyTorch FT-Transformer** | **0.7916** | 0.2634 | 0.0594 | 0.1024 | 0.9930 | 0.1719 | Deep tabular model |
| **Random Forest** | 0.7856 | 0.2673 | 0.0605 | 0.0307 | 0.9984 | 0.0584 | Tree baseline |
| **4-Model Stacking Ensemble** | **0.8232** | 0.3390 | **0.0568** | 0.1240 | **0.9940** | 0.1880 | Validation-weighted soft voting |
| **Multimodal Cross-Attention Fusion** | **0.8149** | **0.3121** | **0.0570** | **0.1809** | **0.9872** | **0.2690** | FT-Transformer + XGBoost + Fusion Head |

*All metrics are verified from direct evaluation on the held-out test split of 4,034 patients (`ai_service/train_ft_transformer.py` and `ai_service/train_multimodal_fusion.py`).*

---

## 🔬 Core Components

### 1. PyTorch FT-Transformer (`ai_service/models/ft_transformer.py`)
- Continuous numerical feature projections (`NumericalFeatureTokenizer`)
- Discrete categorical embedding for demographics (`CategoricalFeatureTokenizer`)
- Multi-Head Self-Attention layers with Pre-LayerNorm and GELU activations
- Extracts 64-dimensional [CLS] representation vector for multimodal fusion

### 2. ClinicalBERT Encoder (`ai_service/models/clinical_text_encoder.py`)
- Checkpoint: `emilyalsentzer/Bio_ClinicalBERT`
- Preprocessing: medical whitespace normalization, non-printable character stripping
- Robust fallback and zero-masking for empty or unprovided clinical narratives
- Integrated token-attribution saliency ranking for bedside interpretability

### 3. Multimodal Cross-Attention Fusion (`ai_service/models/multimodal_fusion.py`)
- Projects tabular representation (64-dim) and text representation (768-dim) into a shared 128-dim fusion space
- Cross-attention layers allow tabular physiological queries to attend to clinical text tokens
- Modality-availability mask handles missing doctor notes or unmeasured vitals without silent data fabrication
- Extensible registry interface for future modalities (e.g. 12-lead ECG, Chest X-Ray)

### 4. SBAR Clinical Handover Report Generator (`ai_service/routers/report_generator.py`)
- Generates structured Situation, Background, Assessment, Recommendation summaries
- Grounded strictly on verified patient vitals, labs, and ML risk predictions
- Fallback deterministic clinical generator when external LLM credentials are absent
- Mandatory clinical safety disclaimers: LLM never changes risk probabilities or independently diagnoses

---

## 📡 API Endpoints

### AI Microservice (Port 8000)
- `POST /predict` — 4-Model ensemble inference on structured vitals & labs
- `POST /predict/multimodal` — Cross-attention prediction combining vitals and doctor notes
- `POST /reports/generate` — Generate structured SBAR clinical report
- `POST /explain/shap` — SHAP feature attribution & token attribution
- `POST /analyze/report` — OCR extraction from uploaded PDF / image reports
- `GET /models/status` — Operational status of all loaded models & modalities
- `GET /health` — Microservice liveness probe

### Backend Service (Port 5000)
- `GET /api/dashboard/patients` — Paginated patient queue with latest risk score & active alerts
- `GET /api/dashboard/patients/:id` — Patient detail with vital trend and consultation history
- `POST /api/dashboard/predict` — Clinician ad-hoc prediction
- `POST /api/dashboard/predict/multimodal` — Clinician multimodal prediction with notes
- `POST /api/dashboard/reports/generate` — Clinician SBAR report generation
- `GET /api/alerts` — Real-time alerts list with severity filtering
- `PUT /api/alerts/:id/acknowledge` — Acknowledge alert with audit logging
- `WS /socket.io` — Real-time event stream (`new_alert`, `alert_updated`, `alert_escalated`)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+
- MongoDB 6.0+

### 1. Environment Configuration
Copy `.env.example` to `.env` in `server/`, `ai_service/`, and `client/`:
```bash
cp .env.example server/.env
cp .env.example ai_service/.env
```

### 2. Start Python AI Microservice
```bash
cd ai_service
pip install -r requirements.txt
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Start Node.js Backend
```bash
cd server
npm install
npm run dev
```

### 4. Start React Frontend
```bash
cd client
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 🧪 Testing

Run the automated test suite verifying all modules:
```bash
python -m pytest ai_service/tests/test_pipeline.py -v
```
All 10 test suites verify:
- FT-Transformer forward pass & tensor dimensions
- ClinicalBERT text cleaning & zero-masking
- Multimodal Cross-Attention with missing note masks
- Septic shock patient preset (HIGH risk >= 35%)
- Healthy patient preset (LOW risk < 15%)
- Multimodal prediction with token saliency
- SBAR clinical report generation
- Models diagnostic health status
- TabularIntegrationModule (fusing FT-Transformer representation with XGBoost predictive signal)
Run the comprehensive end-to-end verification suite:
```bash
python ai_service/tests/test_e2e_verification.py
```
This tests real inference latency, TreeSHAP booster attribution, ClinicalBERT Integrated Gradients, calibrated multimodal fusion, and SBAR report generation.

---

## ⚠️ Clinical Disclaimer
CareGuard AI is an investigational clinical decision-support research prototype. Outputs do NOT constitute medical advice, autonomous diagnosis, or cleared medical device outputs. All predictions, alerts, and SBAR summaries require verification by licensed healthcare clinicians.
