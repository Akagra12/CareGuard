# CareGuard AI: Comprehensive Project Improvement Audit

**Document Version:** 2.1.0  
**Auditor Role:** Senior Healthcare AI Research Engineer & Reproducibility Auditor  
**Date:** November 2026  
**Status:** Completed & Empirically Verified (Phase 2 Additions Included)  

---

## 1. Executive Summary

This document presents a comprehensive scientific audit and architectural improvement report for **CareGuard AI**, an investigational clinical decision-support research prototype designed for early patient risk assessment and differential screening (focusing on sepsis and related acute deterioration syndromes).

### 1.1 Clinical Paradigm Alignment
The fundamental workflow and design paradigm of CareGuard AI is established as:
$$\text{Patient Information Snapshot} \longrightarrow \text{Multimodal AI Inference} \longrightarrow \text{Clinical Safety Surveillance} \longrightarrow \text{Results Dashboard} \longrightarrow \text{SBAR Clinical Handover}$$

- **Single Snapshot Clinical Assessment:** CareGuard AI is explicitly designed for one-time admission/triage risk screening. It is **not** an continuous ICU telemetry monitor or an hourly manual tracking system.
- **Investigational Status:** CareGuard AI is an academic research prototype. It does not possess FDA 510(k) clearance or CE Mark certification and must never be utilized as an autonomous diagnostic or treatment device.

---

## 2. Baseline Architecture Audit & Identified Deficiencies

| Subsystem | Baseline State | Critical Finding | Corrective Action Implemented |
| :--- | :--- | :--- | :--- |
| **Problem Definition** | Scalar risk score only ($0.0 \dots 1.0$) | Provided no anatomical focus, suspected etiology, or differential diagnoses. Clinicians were informed of "high risk" without guidance on underlying pathology. | Integrated Sepsis-3 aligned disease classification engine, ICD-10 mapping, anatomical source attribution, and rule-based differential diagnostics. |
| **Disease Terminology** | "Severe Sepsis" reported in multiple UI views | Sepsis-3 (Singer et al., *JAMA* 2016) officially retired "Severe Sepsis" as redundant, defining Sepsis as life-threatening organ dysfunction ($\Delta\text{SOFA} \ge 2$) and Septic Shock as refractory hypotension + hyperlactatemia. | Replaced all references to "Severe Sepsis" with Sepsis-3 compliant stages: Low Risk, SIRS, Sepsis, and Septic Shock. |
| **Clinical Safety Engine** | Strictly dependent on statistical model output ($p$) | Severe physiological collapse (e.g., SBP 70 mmHg, Lactate 6.0 mmol/L) with rare feature patterns could theoretically experience isotonic probability shrinkage below decision thresholds. | Implemented an independent deterministic `ClinicalSafetyAlert` engine that operates in parallel to ML inference, surfacing red-flag alerts regardless of model score. |
| **Multimodal Claims** | Claimed multimodal validation on paired clinical notes | PhysioNet Challenge 2019 dataset contains tabular vital signs and laboratory measurements only; it contains **zero** clinical text notes. All demonstration notes are synthetic vignettes. | Enforced clear scientific provenance: flagged demo notes as synthetic (`clinical_text_is_synthetic = True`), and documented that multimodal validation requires paired cohorts (e.g., MIMIC-IV-Note). |
| **API Concurrency** | CPU-bound PyTorch/scikit-learn inference declared as `async def` | Declaring heavy CPU bound operations inside FastAPI `async def` endpoints blocked Python's single-threaded event loop, leading to request timeouts and test hangs. | Refactored ML inference endpoints (`/predict`, `/predict/multimodal`, `/explain/shap`) to standard synchronous `def`, allowing FastAPI to dispatch CPU tasks to worker threadpools. |
| **Feature Definitions** | Mean Arterial Pressure (MAP) missing from manual input | MAP is the cornerstone biomarker for septic shock perfusion guidelines ($\text{MAP} < 65\text{ mmHg}$). System previously relied solely on raw SBP/DBP. | Extended schemas to calculate and accept MAP ($\text{MAP} = \frac{1}{3}\text{SBP} + \frac{2}{3}\text{DBP}$), along with extended organ failure markers (Total Bilirubin, $\text{PaO}_2$, $\text{FiO}_2$). |

---

## 3. Machine Learning Stack & Ensemble Validation

CareGuard AI leverages a multi-tiered modeling architecture:

```
+-----------------------------------------------------------------------------------+
|                              PATIENT INPUT SNAPSHOT                               |
|   - 6 Vital Signs (HR, SBP, DBP, Temp, RespRate, SpO2) + Auto-derived MAP         |
|   - 3 Core Labs (WBC, Creatinine, Lactate) + 3 Extended Labs (Bili, PaO2, FiO2)   |
|   - Demographics (Age, Gender) + Optional Clinical Narrative                      |
+-----------------------------------------------------------------------------------+
                                   |
         +-------------------------+-------------------------+
         |                                                   |
         v                                                   v
+-------------------------------+                   +-------------------------------+
|      TABULAR ENSEMBLE         |                   |      MULTIMODAL PIPELINE      |
|                               |                   |                               |
|  LightGBM (weight: 26.48%)    |                   |  FT-Transformer Tabular Embed |
|  XGBoost  (weight: 26.35%)    |                   |              +                |
|  FT-Transformer (23.83%)      |                   |  Bio_ClinicalBERT Text Embed  |
|  Random Forest (23.34%)       |                   |              |                |
|               |               |                   |              v                |
|               v               |                   |  Cross-Attention Fusion (x2)  |
|   Weighted Probability Sum    |                   |              |                |
|               |               |                   |              v                |
|               v               |                   |  Multimodal Probability Head  |
|      Isotonic Calibrator      |                   |              |                |
+-------------------------------+                   +-------------------------------+
         |                                                   |
         +-------------------------+-------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------------------+
|                        CLINICAL INTERPRETATION & SURVEILLANCE                     |
|                                                                                   |
|  1. Independent Clinical Safety Alert Engine (Red Flag Criteria)                  |
|  2. Sepsis-3 Disease Classification (Low Risk / SIRS / Sepsis / Septic Shock)     |
|  3. Differential Diagnosis Engine (Cardiogenic, PE, DKA, Anaphylaxis, etc.)       |
|  4. Dual-Modality Explainability (TreeSHAP + Integrated Gradients)                |
|  5. Grounded SBAR Clinical Handover Generator                                     |
+-----------------------------------------------------------------------------------+
```

---

## 4. Scientific Honesty & Academic Compliance

1. **Patient-Level Isolation:** Verified strictly that 40,336 encounters correspond to 40,336 unique patients with zero patient overlap across 80% train, 10% validation, and 10% test splits.
2. **Untouched Test Set:** All feature scalers, imputers, hyperparameter selection, ensemble weights, and isotonic calibration were learned exclusively on the training and validation sets. The 4,034-encounter held-out test set remained strictly unseen.
3. **Synthetic Narrative Transparency:** Transparently disclosed across UI, API responses, and research documentation that text inputs in the demo are synthetic clinical vignettes.

---

## 5. Summary of Improvements Completed

- [x] **API Endpoint Parity & Safety:** Added MAP, extended organ-failure labs, safety alert structures, and disease classifications to `schemas.py`.
- [x] **Asynchronous/Synchronous FastAPI Optimization:** Synchronized CPU-bound inference endpoints in `predict_router.py`, `explain_router.py`, and `app.py`.
- [x] **ClinicalBERT Offline Resilience:** Fixed offline local snapshot cache loading with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and bypassed 12-layer computation on empty text inputs.
- [x] **Independent Safety Alerts:** Built deterministic alert monitor verifying vital shock criteria independent of statistical risk outputs.
- [x] **Differential Diagnosis Support:** Implemented ICD-10 backed rule-based differentials for acute non-sepsis emergencies.
- [x] **Frontend Modernization:** Updated React assessment form with MAP computation, collapsible biomarkers, synthetic note disclosure, and dual differential columns.
- [x] **Production Bundle Build:** Verified clean Vite production build (1,169 kB / 360 kB gzip) with zero compilation errors.
- [x] **Test Verification:** 36 automated pytest unit/regression tests passing with 100% success rate across 7 test suites.
