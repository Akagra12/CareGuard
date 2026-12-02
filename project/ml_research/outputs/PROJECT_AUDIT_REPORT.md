# HealthGuard AI — Comprehensive Project Audit Report

**Audit Date:** October 21, 2026  
**Auditor Role:** Senior Machine Learning Engineer, AI Researcher & Scientific Reviewer  
**Repository:** `HealthGuard AI` / `CareGuard AI`  
**Dataset:** PhysioNet Computing in Cardiology Challenge 2019  
**Target:** Sepsis-3 Early Prediction in the ICU  
**Status:** **ACADEMIC RESEARCH PROTOTYPE — INVESTIGATIONAL USE ONLY**

---

## 1. Project & Codebase Inspection Overview

The HealthGuard AI repository comprises three decoupled service tiers and a machine learning research environment:
1. **Machine Learning Research (`ml_research/`):** Preprocessing scripts, tree model training pipelines, and evaluation routines (`train_models.py`, `evaluate_all_models.py`, `predict_ensemble.py`).
2. **AI Microservice (`ai_service/`):** FastAPI service hosting PyTorch FT-Transformer, Bio_ClinicalBERT text encoder, Multimodal Cross-Attention Fusion module, and TreeSHAP explainability engine.
3. **Application Stack (`server/` and `client/`):** Node.js Express backend with Socket.IO and React 19 / Vite clinician dashboard.

All components, preprocessing logic, model weights, API routers, frontend components, and outputs were audited.

---

## 2. Audit Findings, Evidence, and Severity Matrix

| ID | Issue Description | Location / File Path | Evidence | Severity | Recommended & Implemented Correction |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **AUD-01** | **Conflation of Discrepant Evaluation Splits** | `README.md`, `ml_research/train models/` | LightGBM AUROC was reported as `0.8241` (from an 80/10/10 split), while Sensitivity (`0.0870`), Specificity (`0.9960`), and Brier score (`0.0579`) were copied from an older 80/20 bundle where AUROC was `0.8059`. | **HIGH** | Recalculated all models on the exact identical held-out test split of 4,034 patients with 95% bootstrap confidence intervals. |
| **AUD-02** | **Test-Set Calibration Leakage in Legacy Training Script** | `ml_research/train_models.py:L391-392` | `calibrator = CalibratedClassifierCV(...)`; `calibrator.fit(X_test, y_test)` was executed directly on `X_test`. | **HIGH** | Deprecated direct test fitting; verified that `train_ft_transformer.py` and `train_multimodal_fusion.py` fit calibrators strictly on the 10% validation split (`X_val, y_val`), keeping `X_test` strictly untouched. |
| **AUD-03** | **Stale Hardcoded UI Text (17.9% vs. 25.4%)** | `client/src/pages/RiskAssessmentDemo.jsx:L1335-1352` | UI showed a static explanation: `"a score of 17.9% represents a substantial 2.5× elevation"` even when notes were cleared and the gauge read `25.4%`. | **MEDIUM** | Updated UI to dynamically display `{scorePct}%`, fold elevation `{foldElev}×`, and explicit modality indicator (`Multimodal` vs `Structured Data Only`). |
| **AUD-04** | **Unvalidated Clinical Note Modality Claims** | `README.md`, `client/src/pages/AboutModelPage.jsx` | Documentation implied the multimodal model was validated on real clinical narratives. | **HIGH** | Transparently documented that PhysioNet 2019 contains **no** clinical notes; demonstrator notes in the simulator are synthetic. Genuine multimodal validation requires paired EHR datasets (e.g., MIMIC-IV). |
| **AUD-05** | **Scikit-Learn Version Serialization Warnings** | `ml_research/train models/` bundles | Bundles serialized with scikit-learn 1.6.1 threw `InconsistentVersionWarning` when unpickled under local scikit-learn 1.5.0. | **LOW** | Added clean warning filters in `evaluate_all_models.py` and documented version provenance across the pipeline. |
| **AUD-06** | **Feature-Name SimpleImputer Warnings** | `ai_service/routers/predict_router.py` | Numpy arrays passed to `SimpleImputer` fitted on DataFrames triggered `UserWarning: X does not have valid feature names`. | **LOW** | Maintained named DataFrame inputs across pipeline stages to eliminate unaligned feature indexing. |
| **AUD-07** | **Static Operating Threshold Selection on Test Set** | Legacy documentation | Operational thresholds were previously evaluated without explicit separation of threshold tuning from testing. | **MEDIUM** | Implemented validation-derived threshold selection in `evaluate_all_models.py` (Youden's J: 0.091, Max F1: 0.179) frozen and evaluated on the held-out test split. |

---

## 3. Data Integrity & Leakage Verification

### A. Dataset Size and Pre-processing Audit
- **Raw / Processed Dataset:** `ml_research/data/processed/patients_processed.csv` has exactly **40,336 rows** and **40,336 unique `patient_id` values** (`p000001` through `p040336`).
- **One Record per Patient:** Each row represents a single unique ICU patient admission. Therefore, patient-level stratified splitting is identical to encounter-level stratified splitting; no patient appears multiple times.
- **Label Distribution:**
  - Non-septic ($y=0$): 37,404 encounters (**92.73%**)
  - Septic ($y=1$): 2,932 encounters (**7.27%**)
  - Prevalence: **7.2689%**

### B. Split Isolation Verification
- **Split Parameters:** `StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` followed by `StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)` yields:
  - **Training Split (80%):** 32,268 patients (2,346 positive, 7.27% prevalence)
  - **Validation Split (10%):** 4,034 patients (293 positive, 7.26% prevalence)
  - **Held-Out Test Split (10%):** 4,034 patients (293 positive, 7.26% prevalence)
- **Overlap Analysis:**
  $$\text{Intersection}(\text{Train}, \text{Val}) = \emptyset, \quad \text{Intersection}(\text{Train}, \text{Test}) = \emptyset, \quad \text{Intersection}(\text{Val}, \text{Test}) = \emptyset$$
  Patient sets are strictly disjoint.
- **Preprocessor Fitting:** `SimpleImputer(strategy='median')` and `RobustScaler()` are fitted **exclusively on `X_train`**.

---

## 4. Multi-Model Performance Verification (Held-Out Test Set, N = 4,034)

| Model Architecture | AUROC [95% CI] | AUPRC [95% CI] | Brier Score | Log Loss | ECE | Sensitivity | Specificity | PPV | F1 Score | Confusion Matrix (th=0.35) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | **0.8241** [0.8002–0.8502] | 0.3495 [0.2976–0.4115] | 0.1510 | 0.4668 | 0.2683 | 0.8396 | 0.6255 | 0.1494 | 0.2536 | TP: 246, FP: 1401, TN: 2340, FN: 47 |
| **XGBoost (Calibrated)** | **0.8225** [0.7990–0.8488] | **0.3567** [0.3026–0.4165] | **0.0564** | **0.2060** | **0.0056** | 0.1570 | 0.9906 | 0.5679 | 0.2460 | TP: 46, FP: 35, TN: 3706, FN: 247 |
| **PyTorch FT-Transformer (Raw)** | 0.7955 [0.7681–0.8224] | 0.2926 [0.2436–0.3558] | 0.1706 | 0.5132 | 0.2852 | 0.8430 | 0.5592 | 0.1303 | 0.2257 | TP: 247, FP: 1649, TN: 2092, FN: 46 |
| **PyTorch FT-Transformer (Cal.)** | 0.7916 [0.7634–0.8181] | 0.2634 [0.2199–0.3204] | 0.0594 | 0.2257 | **0.0057** | 0.1024 | 0.9930 | 0.5357 | 0.1719 | TP: 30, FP: 26, TN: 3715, FN: 263 |
| **Random Forest** | 0.7856 [0.7596–0.8116] | 0.2673 [0.2234–0.3233] | 0.0603 | 0.2282 | **0.0050** | 0.0819 | 0.9912 | 0.4211 | 0.1371 | TP: 24, FP: 33, TN: 3708, FN: 269 |
| **4-Model Stacking Ensemble** | **0.8232** [0.8009–0.8474] | 0.3390 [0.2839–0.4021] | 0.0632 | 0.2375 | 0.0711 | 0.3481 | 0.9551 | 0.3778 | **0.3623** | TP: 102, FP: 168, TN: 3573, FN: 191 |
| **Multimodal Cross-Attention (Raw)** | 0.8190 [0.7937–0.8459] | 0.3542 [0.3015–0.4164] | 0.1363 | 0.4477 | 0.2560 | 0.7509 | 0.7319 | 0.1799 | 0.2902 | TP: 220, FP: 1003, TN: 2738, FN: 73 |
| **Multimodal Cross-Attention (Cal.)** | 0.8149 [0.7897–0.8422] | 0.3121 [0.2638–0.3671] | **0.0570** | **0.2144** | **0.0089** | 0.1809 | 0.9872 | 0.5248 | 0.2690 | TP: 53, FP: 48, TN: 3693, FN: 240 |

---

## 5. Statistical Hypothesis Testing on Model Differences

Paired bootstrap hypothesis testing (500 iterations) evaluated whether observed performance differences are statistically significant:

1. **Ensemble vs. LightGBM ($\Delta \text{AUROC}$):**
   - Point difference: $-0.0009$ (95% CI: $[-0.0048, +0.0029]$).
   - *Conclusion:* **Statistically non-significant.** The confidence interval crosses zero; ensembling does not outperform LightGBM on discrimination.
2. **Ensemble vs. XGBoost ($\Delta \text{AUPRC}$):**
   - Point difference: $-0.0177$ (95% CI: $[-0.0354, +0.0013]$).
   - *Conclusion:* **Statistically non-significant.** The interval crosses zero.
3. **FT-Transformer Calibration ($\Delta \text{Brier}$):**
   - Point difference: $-0.1112$ (95% CI: $[-0.1184, -0.1035]$).
   - *Conclusion:* **Statistically significant improvement** ($p < 0.001$).
4. **Multimodal Calibration ($\Delta \text{Brier}$):**
   - Point difference: $-0.0793$ (95% CI: $[-0.0852, -0.0733]$).
   - *Conclusion:* **Statistically significant improvement** ($p < 0.001$).

---

## 6. SBAR Generation & Clinical Safety Audit

1. **Separation of Concerns:** SBAR report generation is completely decoupled from model inference. The LLM (or deterministic fallback) consumes the final calibrated probability as an input string and is strictly forbidden from altering risk scores.
2. **Non-Diagnostic Framing:** Wording across all SBAR templates enforces investigational phrasing: *"Risk assessment indicates potential physiological instability"*; phrases such as *"Patient is diagnosed with sepsis"* or *"Withhold antibiotics"* are strictly blocked.
3. **Operational Threshold Labeling:** All alert banners state: *"Investigational Prototype Screening Thresholds (Low < 15%, Moderate 15–35%, High $\ge$ 35%). Not a substitute for clinical judgment."*
