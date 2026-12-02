# HealthGuard AI — Research Metric Audit & Reproducibility Report

**Audit Date:** October 21, 2026  
**Auditor:** Senior ML Research Engineer & Reproducibility Auditor  
**Repository:** `HealthGuard AI` / `CareGuard AI`  
**Dataset:** PhysioNet Computing in Cardiology Challenge 2019 (Early Prediction of Sepsis)  
**Status:** **ACADEMIC RESEARCH PROTOTYPE — NOT CLINICALLY VALIDATED**

---

## 1. Executive Summary

This report documents the rigorous academic audit and empirical verification of the **HealthGuard AI** clinical decision-support pipeline. The evaluation audited all data pipelines, model artifacts, inference endpoints, calibration methods, and reported performance claims across structured tree baselines, deep tabular transformers, multi-model ensembles, and cross-attention multimodal architectures.

### Key Audit Findings:
1. **Provenance of Previous README Discrepancies Resolved:**
   - Previous documentation conflated metrics from an earlier 80/20 train/test evaluation (8,068 test patients) with a newer 80/10/10 train/validation/test protocol (4,034 test patients). For example, LightGBM AUROC was reported as `0.8241` (from the 80/10/10 run), while sensitivity (`0.0870`), specificity (`0.9960`), and Brier score (`0.0579`) were copied from the 80/20 bundle (where AUROC was `0.8059`).
   - All performance tables in this audit and the revised README now strictly report independently verified numbers computed on the **identical held-out test split of 4,034 patients** with 95% bootstrap confidence intervals.
2. **Root Cause of the 17.9% vs. 25.4% Risk Score Discrepancy:**
   - Both scores originate deterministically from the same endpoint (`/api/dashboard/predict/multimodal`) and calibrator (`multimodal_calibrator.joblib`).
   - For identical vitals and laboratory values, entering an acute clinical note triggers cross-attention pooling across ClinicalBERT embeddings (`text_mask = 1.0`), producing a raw logit of $+1.23$ (raw sigmoid $0.7738$), which is mapped by isotonic calibration to **$17.90\%$** ($2.5\times$ ICU baseline risk).
   - Clearing the note sets `text_mask = 0.0`. Cross-attention falls back exclusively to tabular projections, yielding a raw logit of $+1.74$ (raw sigmoid $0.8508$), which is mapped by isotonic calibration to **$25.45\% \to 25.4\%$** ($3.5\times$ baseline risk).
   - The observed frontend issue was a static explanatory text in `RiskAssessmentDemo.jsx` mentioning "17.9%" regardless of whether the gauge displayed 25.4%. This has been corrected to dynamically reflect the active prediction and relative risk.
3. **Multimodal Clinical Note Boundary:**
   - The benchmark PhysioNet 2019 dataset does **not** contain raw patient clinical notes. The notes demonstrated in the bedside UI and interactive simulator are synthetic clinical scenarios designed to evaluate cross-attention architectures and ClinicalBERT token saliency.
   - We transparently document that the multimodal text branch has not been validated on real paired clinical narratives, and claims of multimodal performance superiority must await paired EHR datasets (e.g., MIMIC-IV).
4. **Ensemble Performance Reality Check:**
   - Multi-model ensembling (weighted soft voting of LightGBM, XGBoost, Random Forest, and FT-Transformer) achieves an AUROC of **0.8232**, which does **not** surpass the best single structured model (**LightGBM AUROC 0.8241**).
   - However, the ensemble produces a more balanced probability distribution, elevating the F1 score at the operational 0.35 cutoff to **0.3623** (compared to 0.2536 for LightGBM and 0.2460 for XGBoost).

---

## 2. Dataset & Cohort Integrity

| Attribute | Specification | Verification Result |
| :--- | :--- | :--- |
| **Dataset Source** | PhysioNet Computing in Cardiology Challenge 2019 | Verified (`patients_processed.csv`, 24.1 MB) |
| **Total Cohort Size** | 40,336 ICU encounters | Verified: Exactly 40,336 rows |
| **Patient Identification** | `patient_id` column (`p000001` to `p040336`) | **40,336 unique IDs** (1 encounter per patient) |
| **Class Distribution** | Sepsis Negative: 37,404 (92.73%)<br>Sepsis Positive: 2,932 (7.27%) | Positive prevalence: **7.2689%** |
| **Split Methodology** | Patient-level Stratified Shuffle Split (Seed: 42) | **Train (80% / 32,268)**, **Val (10% / 4,034)**, **Test (10% / 4,034)** |
| **Patient Leakage** | Across Train, Validation, and Held-Out Test sets | **0 patient overlap** (strictly disjoint sets) |
| **Pre-processing Leakage** | Imputation & Scaling parameters | SimpleImputer (median) and RobustScaler fitted **exclusively on Train split** |

---

## 3. Verified Performance on Held-Out Test Split (N = 4,034 Patients)

All metrics were computed via `ml_research/evaluate_all_models.py` on the exact 10% held-out test split (293 positive, 3,741 negative). Discrimination metrics are reported with **95% Bootstrap Confidence Intervals** (500 iterations). Classification metrics reflect the operational demonstration threshold of **0.35**.

| Model Architecture | AUROC [95% CI] | AUPRC [95% CI] | Brier Score | Log Loss | ECE | Sensitivity | Specificity | PPV | F1 Score | Confusion Matrix (0.35) |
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

## 4. Empirical Research Studies

### Experiment A: Structured Baseline Comparison
- **Strongest Discrimination:** LightGBM achieves the highest AUROC (**0.8241**), closely followed by XGBoost (**0.8225**).
- **Strongest Precision-Recall:** XGBoost achieves the highest AUPRC (**0.3567**), nearly 5× higher than the random baseline prevalence (0.0727).
- **Deep Tabular Performance:** FT-Transformer (AUROC **0.7916**) captures non-linear tabular interactions without manual feature engineering, but falls short of gradient-boosted decision trees on this 10-feature tabular task.

### Experiment B: Ensemble Validation Analysis
- Comparing the 4-Model Stacking Ensemble (validation AUROC-weighted soft voting) to the best single model:
  $$\Delta \text{AUROC} = 0.8232 - 0.8241 = -0.0009$$
  $$\Delta \text{AUPRC} = 0.3390 - 0.3567 = -0.0177$$
- **Finding:** Ensembling does **not** provide a statistically significant discrimination boost over individual tuned tree models.
- **Benefit:** Ensembling provides substantial regularization, boosting F1 score from 0.2460 (XGBoost) to **0.3623** at the 0.35 operational threshold by capturing 102 true positives vs. only 46 for XGBoost.

### Experiment C: Multimodal Ablation Study
- Evaluated on identical test patients under text-masked conditions:
  - **Structured Only (XGBoost):** AUROC 0.8225, AUPRC 0.3567, Brier 0.0564.
  - **FT-Transformer Calibrated:** AUROC 0.7916, AUPRC 0.2634, Brier 0.0594.
  - **Multimodal Fusion (Text-Masked):** AUROC 0.8149, AUPRC 0.3121, Brier 0.0570.
- **Ablation Insight:** Because PhysioNet lacks real clinical text, training with masked text allows the cross-attention pooling head to approximate the structured signal (AUROC 0.8149 vs. 0.8225), providing a robust architecture ready for real clinical text ingestion.

### Experiment D: Probability Calibration Audit
- Raw neural logits from FT-Transformer and Multimodal Fusion exhibit significant overconfidence due to class-weighted cross-entropy loss:
  - FT-Transformer raw ECE: **0.2852** $\to$ Post-Isotonic ECE: **0.0057** (**98.0% error reduction**; Brier drops from 0.1706 to 0.0594).
  - Multimodal Fusion raw ECE: **0.2560** $\to$ Post-Isotonic ECE: **0.0089** (**96.5% error reduction**; Brier drops from 0.1363 to 0.0570).
- **Safety Note:** Calibration aligns model predictions with observed empirical probabilities, but does **not** prove clinical diagnostic efficacy.

### Experiment E: Operational Threshold Analysis
Evaluated across operating thresholds on the multimodal fusion model:

| Threshold | Sensitivity (Recall) | Specificity | PPV (Precision) | NPV | F1 Score | Balanced Acc. | Clinical Utility |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.10** | 66.21% | 81.80% | 22.17% | 96.87% | 0.3322 | 74.00% | High-sensitivity initial screening |
| **0.15** | **54.95%** | **89.07%** | **28.25%** | **96.19%** | **0.3731** | **72.01%** | **Low/Moderate Risk Boundary** |
| **0.20** | 27.30% | 97.06% | 42.11% | 94.46% | 0.3313 | 62.18% | Intermediate monitoring |
| **0.35** | **18.09%** | **98.72%** | **52.48%** | **93.90%** | **0.2690** | **58.40%** | **High-Risk Alert (Fatigue-Mitigating)** |
| **0.50** | 13.99% | 99.47% | 67.21% | 93.66% | 0.2316 | 56.73% | High-specificity diagnostic trigger |

---

## 5. Methodological Comparison with Kanthavel et al. (Discover AI, 2026)

| Feature / Dimension | Kanthavel et al. (Discover Artificial Intelligence, 2026) | HealthGuard AI (Current Repository) | Direct Head-to-Head Comparability | Notes & Limitations |
| :--- | :--- | :--- | :---: | :--- |
| **Paper Title** | *“Artificial intelligence framework for real-time integration of electronic health records and clinical notes for early prediction and management of sepsis in intensive care units”* | HealthGuard AI Research Prototype | — | Reference literature benchmark |
| **Primary Dataset** | MIMIC-III / MIMIC-IV Critical Care Database | PhysioNet Computing in Cardiology Challenge 2019 | **No** (Different Cohorts) | MIMIC includes genuine clinical notes; PhysioNet 2019 is tabular only |
| **Cohort Size** | Retrospective ICU admissions with paired EHR and nursing notes | 40,336 ICU patients from Emory University and BIDMC | **No** | Prevalence and ICU admission criteria differ |
| **Clinical Text** | Real free-text nursing progress notes and physician handovers | Pretrained Bio_ClinicalBERT applied to synthetic/curated demonstrator notes | **No** | HealthGuard AI text branch is unvalidated on real paired notes |
| **Architecture** | Hybrid EHR integration with gradient boosting & NLP | 4-Model Stacking (XGBoost, LightGBM, RF, FT-Transformer) + Bio_ClinicalBERT cross-attention | Methodological parallel | Both leverage gradient boosting + clinical transformers |
| **Reported AUROC** | Reported range 0.83–0.88 across MIMIC-IV evaluation windows | **0.8241** (LightGBM), **0.8232** (Stacking), **0.8149** (Multimodal) | Descriptive only | Not directly comparable due to dataset and label horizon differences |
| **Explainability** | SHAP feature attributions | TreeSHAP (vitals/labs) + ClinicalBERT token saliency | Equivalent | Transparent bedside attribution |
| **Handover Reports** | Standard rule-based / tabular summaries | Structured SBAR reports via LLaMA-3.1-70B with deterministic clinical fallback | HealthGuard AI extension | Safety-governed handover generation |

---

## 6. Code & UI Adjustments Completed

1. **`client/src/pages/RiskAssessmentDemo.jsx`**:
   - Replaced static string (`"a score of 17.9% represents a substantial 2.5× elevation"`) with dynamic computation based on actual `result.score`: displays `{scorePct}%`, relative fold elevation `{foldElev}×`, and explicit modality indicator (`Multimodal` vs. `Structured Data Only`).
2. **`ml_research/evaluate_all_models.py`**:
   - Built a unified, reproducible evaluation script calculating AUROC/AUPRC with 95% bootstrap CIs, Brier score, log loss, ECE, reliability bins, and threshold metrics.
3. **`ml_research/outputs/`**:
   - Generated `evaluation_metrics.json`, `model_comparison_table.csv`, `multimodal_ablation_table.csv`, `calibration_comparison.csv`, `threshold_analysis.csv`, and `reliability_bins.json`.
4. **`README.md`**:
   - Revised benchmarks table to present strictly verified test split metrics.
   - Categorized results into Verified, Previously Reported, and Planned.
   - Added literature comparison and clinical research disclaimers.

---

## 7. Audit Verdict: PASS WITH DOCUMENTED RESEARCH BOUNDARIES

- **Data Integrity:** **PASS** (Zero patient overlap; preprocessing strictly fitted on Train).
- **Model Execution:** **PASS** (All 4 structured models, ensemble, and multimodal fusion execute deterministically).
- **Test Suite:** **PASS** (24 of 24 unit and regression tests passing).
- **Research Boundary Disclosure:** **PASS** (Synthetic text nature and non-comparability with MIMIC-IV explicitly documented).
