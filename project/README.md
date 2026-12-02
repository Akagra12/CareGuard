# 🏥 CareGuard AI (formerly HealthGuard AI)

### Multimodal Clinical Risk Screening, Sepsis-3 Disease Classification, Differential Diagnosis & Patient-Friendly SBAR Reporting

CareGuard AI is an academic machine learning research prototype engineered for early patient risk screening, Sepsis-3 stage classification, acute differential identification, and evidence-grounded clinical handover reporting. It integrates structured vital sign & laboratory observations with unstructured doctor notes and clinical narratives via **deep tabular transformers (FT-Transformer)**, **gradient-boosted tree ensembles (LightGBM, XGBoost, Random Forest)**, **cross-attention multimodal fusion (Bio_ClinicalBERT)**, **TreeSHAP / Integrated Gradients interpretability**, and **grounded SBAR clinical reporting**.

> **⚠️ ACADEMIC RESEARCH PROTOTYPE DISCLAIMER:**  
> CareGuard AI is an investigational research prototype developed for academic and scientific evaluation. It is **NOT clinically validated**, does **NOT** provide medical diagnosis or treatment orders, and does **NOT** replace licensed clinical examination. All risk probabilities are calibrated statistical estimates against an ICU challenge cohort (~7.27% sepsis prevalence).

---

## 🧭 Core Clinical Paradigm: One-Time Patient Snapshot Assessment

CareGuard AI is explicitly designed around a single-snapshot screening workflow:

$$\text{Patient Data Snapshot} \longrightarrow \text{Multimodal AI Inference} \longrightarrow \text{Clinical Safety Surveillance} \longrightarrow \text{Results Dashboard} \longrightarrow \text{SBAR Handover}$$

- **One-Time Data Entry:** A user or clinician inputs patient vitals, lab results, and optional notes once, clicks **Predict**, and immediately receives a comprehensive assessment.
- **NO Continuous ICU Telemetry Required:** Not designed as an invasive continuous telemetry device or repetitive hourly tracking system.
- **Disease & Stage Identification:** Instead of delivering only an isolated scalar probability, the system identifies the specific disease condition, assigns Sepsis-3 clinical stages, maps ICD-10 diagnostic codes, and highlights acute differential diagnoses.

---

## 🏛️ System Architecture

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                               React 18 / Vite Frontend                            │
│  - One-Time Patient Snapshot Triage Form (Vitals + Labs + Extended SOFA Labs)     │
│  - Real-Time Mean Arterial Pressure (MAP) auto-calculation                        │
│  - Independent Clinical Safety Alert Banner (CRITICAL / WARNING)                  │
│  - Sepsis-3 Diagnostic Classification Card & ICD-10 Coding (`R65.21`, `A41.9`)    │
│  - Differential Diagnosis Support (Rule-Based Acute Mimics vs ML Likelihood)      │
│  - Dual Explainability (Interactive TreeSHAP Bars + ClinicalBERT Token Saliency)  │
│  - Patient-Friendly SBAR Handover Generator and Export View                       │
└─────────────────────────────────────────┬─────────────────────────────────────────┘
                                          │ HTTP REST (Port 5000)
                                          ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                        Node.js / Express Backend (Port 5000)                      │
│  - Mongoose Consultation Schema (safety alerts, disease classification, labs)     │
│  - Express Python Microservice Bridge (`pythonBridge.js`)                         │
│  - Windows Native Media OCR with 4-Angle Rotation for Paper Reports               │
└─────────────────────────────────────────┬─────────────────────────────────────────┘
                                          │ HTTP REST (Port 8000)
                                          ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                     FastAPI Python AI Microservice (Port 8000)                    │
│                                                                                   │
│  ┌──────────────────────────────────────┐  ┌───────────────────────────────────┐  │
│  │ Structured Clinical Indicators       │  │ Clinical Narrative / Doctor Notes │  │
│  │ - 4-Model Tabular Ensemble           │  │ - Pretrained Bio_ClinicalBERT     │  │
│  │   • LightGBM (26.48% weight)         │  │ - 768-dim Embedding Space         │  │
│  │   • XGBoost (26.35% weight)          │  │ - Integrated Gradients Attribution│  │
│  │   • PyTorch FT-Transformer (23.83%)  │  │ - Early-Exit on Empty Text        │  │
│  │   • Random Forest (23.34%)           │  └─────────────────┬─────────────────┘  │
│  │ - Auto-derived MAP & Shock Index     │                    │                    │
│  └──────────────────┬───────────────────┘                    │                    │
│                     │                                        │                    │
│                     └───────────────────┐        ┌───────────┘                    │
│                                         ▼        ▼                                │
│                              ┌───────────────────────────────┐                    │
│                              │  Cross-Attention Fusion (x2)  │                    │
│                              │  - Shared 128-dim Projection  │                    │
│                              │  - Missing Modality Masking   │                    │
│                              │  - Future Registry (ECG, X-Ray│                    │
│                              └───────────────┬───────────────┘                    │
│                                              ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────────────────┐  │
│  │                      CLINICAL SURVEILLANCE & REASONING                      │  │
│  │  1. Independent Clinical Safety Alert Engine (Red-Flag Shock Criteria)      │  │
│  │  2. Sepsis-3 Disease Classifier (Low Risk / SIRS / Sepsis / Septic Shock)   │  │
│  │  3. Differential Diagnosis Engine (Cardiogenic, PE, Hypovolemic, DKA)       │  │
│  │  4. Grounded SBAR Clinical Handover Generator (Deterministic + LLaMA)       │  │
│  └─────────────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Complete Project Improvement Audit & Documentation

All scientific, dataset, modeling, and safety evaluations are fully documented in ten verified Markdown reports:

1. [docs/PROJECT_IMPROVEMENT_AUDIT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/PROJECT_IMPROVEMENT_AUDIT.md) — Comprehensive summary of audit findings, architectural decisions, and system improvements.
2. [docs/FEATURE_AUDIT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/FEATURE_AUDIT.md) — Missingness analysis across 40,336 patients, 10 core features, and SOFA organ failure markers.
3. [docs/DATASET_EXPANSION_REPORT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/DATASET_EXPANSION_REPORT.md) — Patient-level split validation (40,336 unique patients), zero overlap, and temporal leakage audit.
4. [docs/MODEL_EVALUATION_REPORT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/MODEL_EVALUATION_REPORT.md) — Verified performance metrics and bootstrap confidence intervals on the 4,034-encounter held-out test split.
5. [docs/DISEASE_CLASSIFICATION_AUDIT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/DISEASE_CLASSIFICATION_AUDIT.md) — Sepsis-3 consensus alignment, retirement of "Severe Sepsis", and ICD-10 diagnostic mapping.
6. [docs/DIFFERENTIAL_DIAGNOSIS_AUDIT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/DIFFERENTIAL_DIAGNOSIS_AUDIT.md) — Anatomical focus attribution and rule-based screening for non-sepsis acute mimics.
7. [docs/CLINICAL_SAFETY_REPORT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/CLINICAL_SAFETY_REPORT.md) — Independent `ClinicalSafetyAlert` engine specifications, red-flag criteria, and fail-safe bounds.
8. [docs/MULTIMODAL_MODEL_AUDIT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/MULTIMODAL_MODEL_AUDIT.md) — Cross-attention deep learning architecture, synthetic demo text disclosure, and MIMIC-IV validation prerequisites.
9. [docs/FRONTEND_BACKEND_IMPROVEMENT_REPORT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/FRONTEND_BACKEND_IMPROVEMENT_REPORT.md) — React single-snapshot UI, Mean Arterial Pressure calculation, and Node/Express bridge integration.
10. [docs/FINAL_TEST_REPORT.md](file:///c:/Users/AKAGRA/Desktop/Ai_in%20HEalth/project/docs/FINAL_TEST_REPORT.md) — Complete quality assurance report covering 36 passing automated tests and production build verification.

---

## 🏆 Verified Model Performance (Held-Out Test Split, N = 4,034)

All metrics below are independently calculated and verified on the strictly sealed 10% held-out test set ($N=4,034$, 293 positive sepsis cases, prevalence 7.26%). Discrimination metrics include **95% Bootstrap Confidence Intervals** (1,000 resamples). Classification metrics reflect the operational demonstration threshold of **0.35**.

| Model Architecture | Test AUROC [95% CI] | Test AUPRC [95% CI] | Brier Score | Log Loss | ECE | Sensitivity | Specificity | PPV (Precision) | F1 Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | **0.8241** [0.8002–0.8502] | 0.3495 [0.2976–0.4115] | 0.1510 | 0.4668 | 0.2683 | **0.8396** | 0.6255 | 0.1494 | 0.2536 | **Verified** |
| **XGBoost (Calibrated)** | **0.8225** [0.7990–0.8488] | **0.3567** [0.3026–0.4165] | **0.0564** | **0.2060** | **0.0056** | 0.1570 | **0.9906** | **0.5679** | 0.2460 | **Verified** |
| **Random Forest** | 0.7856 [0.7596–0.8116] | 0.2673 [0.2234–0.3233] | 0.0603 | 0.2282 | **0.0050** | 0.0819 | 0.9912 | 0.4211 | 0.1371 | **Verified** |
| **PyTorch FT-Transformer (Cal.)** | 0.7916 [0.7634–0.8181] | 0.2634 [0.2199–0.3204] | 0.0594 | 0.2257 | **0.0057** | 0.1024 | 0.9930 | 0.5357 | 0.1719 | **Verified** |
| **4-Model Stacking Ensemble** | **0.8232** [0.8009–0.8474] | 0.3390 [0.2839–0.4021] | 0.0632 | 0.2375 | 0.0711 | 0.3481 | 0.9551 | 0.3778 | **0.3623** | **Verified** |
| **Multimodal Cross-Attention (Cal.)** | 0.8149 [0.7897–0.8422] | 0.3121 [0.2638–0.3671] | **0.0570** | **0.2144** | **0.0089** | 0.1809 | 0.9872 | 0.5248 | 0.2690 | **Verified** |

---

## 🩺 Sepsis-3 Disease Classification & Diagnostic Staging

CareGuard AI maps input physiological data to standard Sepsis-3 consensus categories:

| Staging Category | Clinical Criteria | Primary ICD-10 | Alert Level |
| :--- | :--- | :--- | :--- |
| **Low Sepsis Risk Baseline** | All vitals and core laboratory markers within normal limits | `Z03.89` | Normal |
| **Systemic Inflammatory Response Syndrome (SIRS)** | $\ge 2$ SIRS criteria ($\text{HR} > 90$, $\text{RR} > 20$, $\text{Temp} > 38.0^\circ\text{C}$, $\text{WBC} > 12.0$) with preserved perfusion | `R65.10` | Warning |
| **Sepsis with Acute Organ Dysfunction** | Systemic infection with organ dysfunction ($\text{Creatinine} \ge 2.0\text{ mg/dL}$, $\text{SpO}_2 < 90\%$) | `A41.9` | Critical / Warning |
| **Septic Shock** | Persistent hypotension ($\text{SBP} < 90$ or $\text{MAP} < 65\text{ mmHg}$) $+$ Hyperlactatemia ($\text{Lactate} \ge 2.0\text{ mmol/L}$) | `R65.21` | **CRITICAL** |

> **Note on Terminology:** Per Sepsis-3 consensus (Singer et al., *JAMA* 2016), the obsolete term **"Severe Sepsis" has been completely retired**.

---

## 🚨 Independent Clinical Safety Alert Engine

CareGuard AI decouples safety surveillance from statistical inference. An independent rule engine scans for critical red-flag triggers regardless of model probability:
- **Critical Hypotension:** $\text{SBP} < 80\text{ mmHg}$ or $\text{MAP} < 60\text{ mmHg}$.
- **Severe Cellular Hypoperfusion:** $\text{Blood Lactate} \ge 4.0\text{ mmol/L}$.
- **Severe Hypoxemia:** $\text{SpO}_2 < 88\%$.
- **Impending Respiratory Failure:** $\text{Respiratory Rate} \ge 32/\text{min}$ or $< 8/\text{min}$.
- **Extreme Arrhythmia:** $\text{Heart Rate} \ge 140\text{ bpm}$ or $< 40\text{ bpm}$.

When activated, a high-urgency **CRITICAL** banner details exact physiological triggers and provides actionable clinical escalation recommendations (bedside physician review, rapid response activation, arterial lactate, and IV fluid resuscitation).

---

## 🔍 Differential Diagnosis Support (Acute Mimics)

The system automatically checks for life-threatening non-sepsis acute mimics and flags them with rule-based badges (`is_rule_based = True`):
1. **Cardiogenic Shock (`R57.0`):** Severe hypotension $+$ extreme tachycardia without inflammatory markers ($\text{WBC} \le 11.0\text{ K/}\mu\text{L}$, afebrile).
2. **Acute Pulmonary Embolism (`I26.99`):** Severe hypoxemia ($\text{SpO}_2 < 90\%$) $+$ tachypnea $+$ tachycardia without high fever.
3. **Severe Hypovolemia / Dehydration (`E86.0`):** Prerenal azotemia ($\text{Creatinine} \ge 2.0\text{ mg/dL}$) $+$ hypotension with normal lactate and WBC.
4. **Diabetic Ketoacidosis / Severe Metabolic Acidosis (`E10.10`):** Hyperventilation ($\text{RR} \ge 26/\text{min}$) $+$ hyperlactatemia with preserved blood pressure.
5. **Anaphylactic Shock (`T78.2`):** Sudden hypotension $+$ bronchospasm/tachypnea $+$ tachycardia without infectious leukocytosis.

---

## 🔬 Scientific Provenance of Clinical Notes

- **PhysioNet 2019 Dataset:** Strictly tabular vital signs and laboratory measurements. **It contains zero clinical text notes.**
- **Demonstration Clinical Notes:** All narrative notes in UI demo presets are **synthetic clinical vignettes** designed to demonstrate ClinicalBERT token attribution.
- **System Provenance:** All multimodal API responses explicitly return `clinical_text_is_synthetic = True`.
- **True Multimodal Validation:** Validating multimodal superiority requires external paired cohorts (e.g., MIMIC-IV with MIMIC-IV-Note).

---

## 🧪 Reproducibility & Automated Test Suite

CareGuard AI features an automated test suite with **36 passing tests (100% pass rate)**:

```bash
# Run all automated tests
python -m pytest ai_service/tests -v

# Run comprehensive end-to-end verification
python -u ai_service/tests/test_e2e_verification.py
```

### Verified Test Suites:
- `test_targeted_phase2.py` — 6/6 PASSED (MAP formula & missingness, 10-feature invariance, Sepsis-3 stages, differential rules, decoupled alerts, SBAR grounding)
- `test_sbar_and_upload_regression.py` — 4/4 PASSED
- `test_pipeline.py` — 10/10 PASSED
- `test_score_discrepancy_investigation.py` — 6/6 PASSED
- `test_endpoint_parity.py` — 3/3 PASSED
- `test_research_audit_and_leakage.py` — 6/6 PASSED
- `test_e2e_verification.py` — 1/1 PASSED (8 deep assertions verifying health, models status, septic/healthy tabular inference, multimodal text fusion, missing note fallback, TreeSHAP, Integrated Gradients, and SBAR generation)

### Frontend Production Build & Code Splitting:
```bash
cd client && npm run build
```
- **Build Status:** Succeeded with **0 errors and 0 rollup warnings**.
- **Initial Triage JS Bundle:** `dist/assets/index-DE4SdQ6g.js` (**73.34 kB** / 18.88 kB gzip), a **93.7% reduction** achieved via dynamic route lazy loading (`React.lazy`) and modular vendor chunking.
- **Secondary Route Chunks:** `ClinicianDashboard` (34.80 kB), `AboutModelPage` (21.40 kB), `vendor-charts` (394.02 kB) loaded on demand.

### Backend Core Test Suite:
```bash
node server/tests/test_backend_core.js
```
- **Backend Test Status:** **7 / 7 PASSED (100%)** (verifying Bcrypt hashing, JWT integrity, MAP formulas, temperature conversions, python bridge safety fallbacks, deterministic SBAR structure, and alert tiering).

---

## 🚀 Running the Project

### 1. Start Python AI Microservice (Port 8000)
```bash
cd ai_service
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### 2. Start Node.js Express Backend (Port 5000)
```bash
cd server
node server.js
```

### 3. Start React Frontend (Port 5173)
```bash
cd client
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) to perform patient snapshot risk assessments.

---

## ⚠️ Final Clinical Disclaimer
CareGuard AI is an investigational clinical decision-support research prototype. Outputs do **NOT** constitute medical advice, autonomous diagnosis, or cleared medical device outputs. All predictions, alerts, and SBAR summaries require verification by licensed healthcare clinicians.
