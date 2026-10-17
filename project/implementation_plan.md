# HealthGuard AI — Final Implementation Plan (Updated)

> **Last Updated:** 2026-09-07  
> **Status:** Ready to Build

---

## 🎯 Project Summary

**HealthGuard AI** is an end-to-end AI healthcare system with two modes:

1. **Patient Chat Portal** — Patients upload medical reports + medicines, describe symptoms → AI gives risk assessment, precautions, recovery timeline, or "go to doctor" advice. Handles follow-up consultations (treatment cycle complete? need final checkup?).

2. **Clinician ICU Dashboard** — Real-time patient deterioration monitoring, SHAP explainability, uncertainty scores, automated alert escalation.

---

## 🛠️ Tech Stack (Finalized)

| Layer | Technology | Reason |
|---|---|---|
| **Frontend** | React 18 + Vite + Custom CSS (Glassmorphism Dark) | Modern, fast, premium UI |
| **Main Backend** | Node.js + Express.js | You know MEAN stack flow |
| **Database** | MongoDB + Mongoose | Flexible schema for clinical data |
| **AI/ML Microservice** | Python + FastAPI | XGBoost, BiLSTM, SHAP, OCR |
| **LLM (Primary)** | Groq API (Llama 3.3 70B) | Ultra-fast chat responses (<200ms) |
| **LLM (Fallback/Deep)** | Google Gemini Pro API | Multi-modal, large context for PDFs |
| **OCR / PDF** | PyMuPDF + Pytesseract | Extract text from scanned reports |
| **ML Models** | XGBoost + PyTorch BiLSTM | Tabular + Temporal prediction |
| **XAI** | SHAP (TreeExplainer + DeepExplainer) | Feature attribution |
| **Calibration** | scikit-learn (Isotonic + Platt) | Trustworthy probabilities |
| **Dataset** | PhysioNet Sepsis 2019 (free, open) | 40,000+ ICU patient records |
| **Deployment** | Docker + Render.com | Free hosting with live URL |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRONTEND (React + Vite)                       │
│                                                                  │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │   Landing Page    │  │  Patient Chat    │  │  Clinician   │  │
│  │                   │  │  Portal          │  │  Dashboard   │  │
│  │  • Hero + Features│  │  • Upload Report │  │  • Patient   │  │
│  │  • Login/Register │  │  • Chat with AI  │  │    Triage    │  │
│  │                   │  │  • Risk Meter    │  │  • Vitals    │  │
│  │                   │  │  • Follow-ups    │  │  • SHAP      │  │
│  │                   │  │                  │  │  • Alerts    │  │
│  └──────────────────┘  └──────────────────┘  └──────────────┘  │
└───────────────────────────────┬──────────────────────────────────┘
                                │ HTTP / REST
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│              MAIN BACKEND (Node.js + Express)                    │
│                                                                  │
│  Routes:                     Services:                           │
│  • POST /api/auth/register   • authService     (JWT + bcrypt)   │
│  • POST /api/auth/login      • uploadService   (Multer)         │
│  • POST /api/chat/message    • groqService     (Groq API)       │
│  • POST /api/chat/upload     • geminiService   (Gemini API)     │
│  • GET  /api/patients        • pythonBridge    (Axios → FastAPI) │
│  • GET  /api/alerts          • alertService    (Escalation)     │
│  • GET  /api/dashboard/stats                                     │
│                                                                  │
│  Database: MongoDB + Mongoose                                    │
│  • Patient, Consultation, Alert, AuditLog schemas                │
└───────────────────────────────┬──────────────────────────────────┘
                                │ HTTP (internal)
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│            AI/ML MICROSERVICE (Python + FastAPI)                  │
│                                                                  │
│  Endpoints:                                                      │
│  • POST /analyze/report    → OCR + extract vitals from PDF      │
│  • POST /predict/risk      → XGBoost + BiLSTM → risk score      │
│  • POST /explain/shap      → SHAP waterfall values               │
│  • POST /predict/batch     → ICU dashboard bulk prediction       │
│                                                                  │
│  Saved Models:                                                   │
│  • xgboost_risk.pkl                                              │
│  • bilstm_temporal.pt                                            │
│  • calibrator.pkl                                                │
│  • shap_explainer.pkl                                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📦 Folder Structure

```
healthguard-ai/
│
├── client/                          # REACT FRONTEND
│   ├── public/
│   ├── src/
│   │   ├── assets/                  # Images, icons, logos
│   │   ├── components/              # Reusable UI components
│   │   │   ├── ChatWindow.jsx       # Patient chat messages
│   │   │   ├── RiskGauge.jsx        # Animated risk meter
│   │   │   ├── UploadZone.jsx       # Drag-drop file upload
│   │   │   ├── ShapWaterfall.jsx    # SHAP explanation chart
│   │   │   ├── VitalChart.jsx       # Real-time vital trends
│   │   │   ├── AlertCard.jsx        # Alert notification card
│   │   │   ├── Navbar.jsx
│   │   │   └── Sidebar.jsx
│   │   ├── pages/
│   │   │   ├── Landing.jsx          # Hero landing page
│   │   │   ├── Login.jsx
│   │   │   ├── Register.jsx
│   │   │   ├── PatientChat.jsx      # Patient chat portal
│   │   │   └── Dashboard.jsx        # Clinician ICU dashboard
│   │   ├── context/
│   │   │   └── AuthContext.jsx      # JWT auth state
│   │   ├── api/
│   │   │   └── axiosClient.js       # Axios instance
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css                # Global styles + glassmorphism
│   ├── package.json
│   └── vite.config.js
│
├── server/                          # NODE.JS BACKEND
│   ├── config/
│   │   └── db.js                    # MongoDB connection
│   ├── models/
│   │   ├── Patient.js               # Patient schema
│   │   ├── Consultation.js          # Chat + prediction history
│   │   ├── Alert.js                 # Alert records
│   │   └── AuditLog.js             # Immutable event log
│   ├── routes/
│   │   ├── authRoutes.js            # Register / Login
│   │   ├── chatRoutes.js            # Patient chat endpoints
│   │   ├── dashboardRoutes.js       # Clinician dashboard data
│   │   └── alertRoutes.js           # Alert management
│   ├── controllers/
│   │   ├── authController.js
│   │   ├── chatController.js
│   │   ├── dashboardController.js
│   │   └── alertController.js
│   ├── services/
│   │   ├── groqService.js           # Groq Llama 3.3 API
│   │   ├── geminiService.js         # Google Gemini Pro API
│   │   ├── pythonBridge.js          # Axios calls to FastAPI
│   │   └── alertEngine.js           # Threshold + escalation logic
│   ├── middleware/
│   │   └── auth.js                  # JWT verification
│   ├── .env                         # API keys (gitignored)
│   ├── server.js                    # Express entry point
│   └── package.json
│
├── ai_service/                      # PYTHON ML MICROSERVICE
│   ├── app.py                       # FastAPI main app
│   ├── routers/
│   │   ├── report_router.py         # /analyze/report
│   │   ├── predict_router.py        # /predict/risk
│   │   └── explain_router.py        # /explain/shap
│   ├── services/
│   │   ├── ocr_extractor.py         # PyMuPDF + Tesseract
│   │   ├── risk_predictor.py        # Load models + inference
│   │   ├── shap_explainer.py        # SHAP computation
│   │   └── calibrator.py            # Probability calibration
│   ├── models/                      # Saved model weights
│   │   ├── xgboost_risk.pkl
│   │   ├── bilstm_temporal.pt
│   │   └── calibrator.pkl
│   ├── schemas.py                   # Pydantic request/response
│   └── requirements.txt
│
├── ml_research/                     # COLLEGE + PAPER WORK
│   ├── notebooks/
│   │   ├── 01_eda_data_profiling.ipynb
│   │   ├── 02_feature_engineering.ipynb
│   │   ├── 03_xgboost_baseline.ipynb
│   │   ├── 04_bilstm_temporal.ipynb
│   │   ├── 05_shap_explainability.ipynb
│   │   ├── 06_calibration_uncertainty.ipynb
│   │   └── 07_fairness_bias_audit.ipynb
│   ├── data/
│   │   ├── raw/                     # PhysioNet download
│   │   └── processed/               # Cleaned arrays
│   ├── train_models.py              # Full training script
│   └── requirements.txt
│
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## 🗄️ MongoDB Schemas

### Patient
```javascript
{
  name: String,
  email: String (unique),
  password: String (hashed),
  role: "patient" | "doctor",
  age: Number,
  gender: String,
  medicalHistory: [String],
  createdAt: Date
}
```

### Consultation
```javascript
{
  patientId: ObjectId → Patient,
  messages: [{
    role: "user" | "ai",
    content: String,
    timestamp: Date
  }],
  uploadedFiles: [{
    filename: String,
    filePath: String,
    fileType: "report" | "prescription" | "image"
  }],
  extractedData: {
    vitals: { hr, bp_sys, bp_dia, spo2, rr, temp },
    labs: { wbc, creatinine, lactate },
    medicines: [{ name, dosage, frequency }]
  },
  riskPrediction: {
    score: Number,          // 0.0 to 1.0
    level: "low" | "medium" | "high" | "critical",
    confidence: Number,     // calibrated confidence
    model: String           // which model produced this
  },
  shapExplanation: [{
    feature: String,
    value: Number,
    contribution: Number    // + or - SHAP value
  }],
  llmResponse: String,      // final AI advice to patient
  llmProvider: "groq" | "gemini",
  status: "active" | "resolved" | "escalated",
  createdAt: Date
}
```

### Alert
```javascript
{
  patientId: ObjectId → Patient,
  consultationId: ObjectId → Consultation,
  severity: "yellow" | "red" | "critical",
  message: String,
  acknowledged: Boolean,
  acknowledgedBy: ObjectId → Patient (doctor),
  escalated: Boolean,
  createdAt: Date,
  acknowledgedAt: Date
}
```

### AuditLog
```javascript
{
  event: String,            // "prediction_made", "alert_created", "escalated"
  patientId: ObjectId,
  consultationId: ObjectId,
  details: Object,          // full snapshot
  createdAt: Date
}
```

---

## 📡 API Endpoints

### Node.js Express (Main Backend — port 5000)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/register` | Register patient/doctor |
| POST | `/api/auth/login` | Login → JWT token |
| POST | `/api/chat/upload` | Upload report PDF/image |
| POST | `/api/chat/message` | Send message → get AI response |
| GET | `/api/chat/history/:patientId` | Get consultation history |
| GET | `/api/dashboard/patients` | All patients with risk scores |
| GET | `/api/dashboard/alerts` | Active alerts for clinician |
| PUT | `/api/alerts/:id/acknowledge` | Doctor acknowledges alert |
| GET | `/api/audit/logs` | Audit trail |

### Python FastAPI (ML Microservice — port 8000)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze/report` | OCR + extract vitals from PDF |
| POST | `/predict/risk` | Run XGBoost + BiLSTM → risk score |
| POST | `/explain/shap` | Compute SHAP values |
| GET | `/health` | Health check |

---

## 🔄 Patient Chat Flow (Detailed)

```
User sends: "I feel tired, slight headache since morning"
+ Uploads: blood_report.pdf, medicine_photo.jpg
                    │
                    ▼
    Node.js receives → saves files in MongoDB (GridFS or disk)
                    │
                    ▼
    Node.js calls Python: POST /analyze/report
         → OCR extracts: { hr: 88, bp: "130/85", spo2: 96, wbc: 11.2 }
         → Medicine parsed: [{ name: "Amoxicillin", dosage: "500mg", freq: "3x/day" }]
                    │
                    ▼
    Node.js calls Python: POST /predict/risk
         → Returns: { risk_score: 0.34, level: "low", confidence: 0.82 }
                    │
                    ▼
    Node.js calls Groq/Gemini LLM with combined prompt:
         "Patient symptoms: tired, headache.
          Vitals: HR 88, BP 130/85, SpO2 96%.
          Labs: WBC 11.2 (slightly elevated).
          Current medicines: Amoxicillin 500mg 3x/day.
          ML Risk Score: 0.34 (LOW).
          Top risk factors: WBC slightly elevated, BP borderline.

          Give: precautions, expected recovery time, whether doctor visit needed.
          If treatment cycle complete, advise on follow-up."
                    │
                    ▼
    LLM Response:
         "Based on your report and current symptoms:
          ✅ Your vitals are mostly normal. BP is slightly elevated
             but not dangerous.
          💊 Continue Amoxicillin as prescribed. Don't skip doses.
          ⏱️ Headache + tiredness can be medication side effects.
             Should improve in 4-6 hours with rest and hydration.
          🩺 No urgent doctor visit needed right now.
          📅 Schedule routine follow-up in 3 days if symptoms persist."
                    │
                    ▼
    Save to MongoDB → Return to React frontend → Display in chat UI
```

### Follow-up Consultation Flow:
```
User: "My antibiotic course is done. Doctor said come for final check.
       Do I need to go?"
+ Uploads: latest_report.pdf
                    │
                    ▼
    AI compares: Previous consultation data + New report values
                    │
                    ▼
    "Your WBC has normalized to 7.8 (was 11.2).
     Treatment cycle: COMPLETE ✅
     All indicators within normal range.
     ✅ No urgent visit required.
     📅 Recommend routine checkup in 2 weeks.
     ⚠️ Return immediately if: fever >101°F, symptoms recur."
```

---

## 📅 Build Phases (Day-by-Day)

### Phase 1: Project Setup & ML Pipeline (Days 1–5)
- [x] Create folder structure + install all dependencies ← TODAY
- [ ] Download PhysioNet 2019 Sepsis dataset
- [ ] EDA notebook (01_eda)
- [ ] Feature engineering (Shock Index, qSOFA, Delta vitals)
- [ ] Train XGBoost + BiLSTM
- [ ] Save models (.pkl + .pt)
- [ ] SHAP + Calibration

### Phase 2: Python AI Microservice (Days 6–8)
- [ ] FastAPI app with /analyze, /predict, /explain endpoints
- [ ] OCR extractor (PyMuPDF + Tesseract)
- [ ] Risk predictor (load saved models)
- [ ] SHAP explainer service

### Phase 3: Node.js Backend (Days 9–12)
- [ ] Express app + MongoDB connection
- [ ] Mongoose schemas (Patient, Consultation, Alert, AuditLog)
- [ ] Auth routes (register/login with JWT)
- [ ] Chat routes (upload + message)
- [ ] Groq + Gemini service integration
- [ ] Python bridge (Axios → FastAPI)
- [ ] Alert engine (threshold + escalation)

### Phase 4: React Frontend (Days 13–18)
- [ ] Vite + React setup with dark glassmorphism theme
- [ ] Landing page (hero + features + CTA)
- [ ] Auth pages (login/register)
- [ ] Patient Chat Portal (upload + chat + risk gauge)
- [ ] Clinician Dashboard (patient list + vitals + SHAP + alerts)

### Phase 5: Deploy & Polish (Days 19–21)
- [ ] Docker compose (3 containers: client, server, ai_service)
- [ ] Deploy on Render
- [ ] README with architecture diagrams
- [ ] Record demo video
- [ ] Get live URL for resume

---

## ✅ Verification Plan

### Automated
- Python: pytest for ML inference + SHAP + OCR
- Node.js: Jest/Supertest for API endpoints
- End-to-end: Upload a real PDF → verify chat response

### Manual
- Upload 3 different medical reports (normal, borderline, critical)
- Verify risk scores make clinical sense
- Verify LLM responses are appropriate and safe
- Test follow-up consultation flow
- Check clinician dashboard shows correct alerts
- Test on mobile viewport (responsive)
