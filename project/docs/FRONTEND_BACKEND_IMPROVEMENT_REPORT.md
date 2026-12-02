# CareGuard AI: Frontend, Backend & API Integration Improvement Report

**Document Version:** 2.1.0  
**Auditor Role:** Senior Full-Stack Software Engineer & ML Systems Architect  
**Date:** November 2026  
**Status:** Integrated, Built, and Empirically Tested  

---

## 1. System Integration Architecture

CareGuard AI follows a robust, decoupled three-tier architecture:

```
+-----------------------------------------------------------------------------------+
|                           REACT 18 / VITE FRONTEND (PORT 5173)                    |
|  - Patient Snapshot Triage Interface (Vitals + Labs + Extended Biomarkers)        |
|  - Real-time Mean Arterial Pressure (MAP) auto-calculation                        |
|  - Independent Clinical Safety Alert Banner (CRITICAL / WARNING)                  |
|  - Sepsis-3 Diagnostic Stage & ICD-10 Code Card                                   |
|  - Dual Differentials Display (Rule-Based Acute Mimics vs ML Likelihood)          |
|  - Workup Needed / Missing Confirmatory Data callouts in differential tables      |
|  - Dual Explainability (Interactive TreeSHAP Bar Charts + BERT Token Highlights)  |
|  - Patient-Friendly SBAR Handover Generator and Export View                       |
+-----------------------------------------------------------------------------------+
                                        | (HTTP / REST API)
                                        v
+-----------------------------------------------------------------------------------+
|                        NODE.JS / EXPRESS BACKEND (PORT 5000)                      |
|  - Consultation Persistence & MongoDB Database Layer                              |
|  - Authentication & Clinical Role Authorization                                   |
|  - Express Python Bridge (`server/services/pythonBridge.js`)                      |
|  - Native Windows Media OCR & Multi-Angle Rotation Handover                       |
+-----------------------------------------------------------------------------------+
                                        | (HTTP / REST API)
                                        v
+-----------------------------------------------------------------------------------+
|                        FASTAPI PYTHON ML SERVICE (PORT 8000)                      |
|  - 4-Model Tabular Stacking Ensemble (LightGBM, XGBoost, RF, FT-Transformer)      |
|  - Bio_ClinicalBERT & Cross-Attention Multimodal Head                             |
|  - Independent Clinical Safety Alert Engine                                       |
|  - Sepsis-3 Disease Classifier & Differential Diagnosis Engine                    |
|  - TreeSHAP & Integrated Gradients Interpretability Engine                        |
+-----------------------------------------------------------------------------------+
```

---

## 2. Key Frontend Improvements (`client/`)

### 2.1 Single-Snapshot Workflow Preservation
In accordance with core requirements:
- Continuous ICU telemetry and hourly repetitive manual entry were rejected.
- A streamlined **single-snapshot entry form** allows clinicians to input patient parameters once and immediately obtain risk prediction, safety alerts, disease stage, differentials, and SBAR reports.

### 2.2 Calculated Mean Arterial Pressure (MAP)
- Added dynamic calculation of Mean Arterial Pressure directly within the React state:
  $$\text{MAP} = \text{round}\left(\frac{\text{SBP} + 2\times\text{DBP}}{3}, 1\right)$$
- Color-coded badge indicates adequacy:
  - $\text{MAP} < 65\text{ mmHg}$: Red badge (**"Inadequate Organ Perfusion"**).
  - $\text{MAP} \ge 65\text{ mmHg}$: Green badge (**"Adequate Perfusion"**).

### 2.3 Extended Laboratory Biomarkers Collapsible Drawer
- Core inputs (HR, BP, SpO2, Temp, RR, WBC, Creatinine, Lactate) remain prominent.
- Added a collapsible **"Extended Organ Function Labs (SOFA Parameters)"** drawer providing inputs for:
  - Total Bilirubin (mg/dL) — Hepatic evaluation.
  - $\text{PaO}_2$ (mmHg) & $\text{FiO}_2$ (%) — Pulmonary gas exchange.
  - Platelets, BUN, Glucose, pH, Bicarbonate, Hematocrit.

### 2.4 Independent Safety Alert Banner
- Prominently displays a high-visibility alert banner whenever `safety_alert` is returned with `CRITICAL` (red) or `WARNING` (yellow), detailing:
  - Specific physiological triggers (e.g., SBP 78 mmHg < 90, Lactate 5.2 >= 4.0).
  - Clinical escalation advice (immediate physician bedside review, rapid response activation).

### 2.5 Disease Classification & Differential Diagnosis Cards
- **Sepsis-3 Staging Card:** Displays diagnostic category (e.g., *Septic Shock*), ICD-10 code (`R65.21`), and physiological rationale.
- **Rule-Based Differentials:** Clearly demarcates acute non-sepsis emergencies (Cardiogenic Shock, PE, DKA, Anaphylaxis, Hypovolemic Shock) with `Rule-Based Alert` clinical badges (eliminating arbitrary fake percentages like 92% or 45%).
- **Confirmatory Workup Callouts:** Renders `missing_confirmatory_data` (e.g., *"Workup needed: Troponin I/T, 12-lead ECG, bedside echocardiogram"*).

### 2.6 Frontend Production Build Verification
The React Vite frontend was built using `npm run build --prefix client`:
- **Build Status:** Succeeded with **0 compilation errors**.
- **Bundle Breakdown:**
  - `dist/index.html`: 0.82 kB (gzip: 0.48 kB)
  - `dist/assets/index-DcCIKTFg.css`: 20.56 kB (gzip: 4.69 kB)
  - `dist/assets/index-C4OGa5ou.js`: 1,169.47 kB (gzip: 360.65 kB)

---

## 3. Backend & Database Improvements (`server/`)

### 3.1 MongoDB Consultation Schema (`Consultation.js`)
Updated the Mongoose model to support all new clinical and safety fields:
- `safety_alert`: Stores alert level, title, triggered indicators, rationale, and escalation advice.
- `disease_classification`: Stores target disease, predicted disease stage, ICD-10 code, and anatomical focus.
- `differential_diagnoses`: Stores rule-based and ML-based condition differentials with ICD-10 codes, `clinical_status`, and `missing_confirmatory_data`.
- `abnormal_indicators` & `clinical_interpretation`: Persists physiological breakdown and textual assessment.
- Extended labs: `total_bilirubin`, `pao2`, `fio2`, `platelets`, `bun`, `glucose`, `ph`, `bicarbonate`, `hematocrit`, `urine_output`.
- `clinical_text_is_synthetic`: Flags synthetic demonstration notes.

### 3.2 Python Bridge Synchronization (`pythonBridge.js`)
- Extended payload transformation to map camelCase JavaScript inputs (`bpSystolic`, `bpDiastolic`, `heartRate`, `spo2`, `respiratoryRate`) to snake_case Python schemas (`bp_systolic`, `bp_diastolic`, `heart_rate`, etc.).
- Preserved direct HTTP fallback to `http://localhost:8000/predict` and `http://localhost:8000/predict/multimodal`.
