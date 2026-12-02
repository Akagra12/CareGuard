# HealthGuard AI — Final Metric Audit & Discrepancy Resolution

**Audit Date:** October 21, 2026  
**Auditor:** Senior ML Research Engineer & Scientific Reviewer  
**Scope:** Reconciles all numerical discrepancies across README versions, training logs, joblib bundles, and live inference endpoints.

---

## 1. Discrepancy Reconciliation Summary

| Metric / Item | Old Documentation / Discrepant Value | Verified Ground-Truth Value | Exact Cause of Discrepancy | Correction Implemented |
| :--- | :--- | :--- | :--- | :--- |
| **LightGBM Brier Score** | `0.0579` | **`0.1510`** | `0.0579` was extracted from the legacy 80/20 train/test bundle (`sepsis_screening_lightgbm_bundle.joblib`, 8,068 test rows), whereas the 80/10/10 test split yields raw probabilities resulting in `0.1510`. | Updated all tables to report `0.1510` for raw LightGBM, noting that tree probabilities were uncalibrated. |
| **LightGBM Sensitivity & Specificity** | Sens: `0.0870`<br>Spec: `0.9960` | Sens: **`0.8396`**<br>Spec: **`0.6255`** | The legacy bundle reported metrics at an arbitrary internal cutoff (with AUROC 0.8059). Evaluating the model at the standardized operational cutoff of `0.35` yields 246 TP and 47 FN. | Standardized all classification metrics to the explicit 0.35 threshold (and validation Youden J cutoff of 0.091). |
| **XGBoost Brier Score** | `0.0574` | **`0.0564`** | `0.0574` was the test Brier score on the 8,068-row split. The held-out test split of 4,034 patients yields `0.0564`. | Updated to verified held-out test split result `0.0564`. |
| **4-Model Stacking Sensitivity** | `0.1240` | **`0.3481`** | A typo in early markdown documentation transcribed sensitivity as 0.1240; actual confusion matrix at 0.35 cutoff on held-out test set has TP = 102, FN = 191 $\to 102 / 293 = 0.3481$. | Fixed to exact verified calculation: `0.3481`. |
| **4-Model Stacking Specificity** | `0.9940` | **`0.9551`** | Older table copied specificity from an individual tree model; actual ensemble specificity on held-out test set is $3573 / 3741 = 0.9551$ (FP = 168, TN = 3573). | Fixed to exact verified calculation: `0.9551`. |
| **Multimodal Score Discrepancy (17.9% vs. 25.4%)** | Displayed gauge read `25.4%`, but text stated `"17.9% represents 2.5× baseline elevation"` | Both scores are authentic: **17.90%** with acute clinical text; **25.45%** without clinical text (`text_mask = 0`). | Frontend text in `RiskAssessmentDemo.jsx` was hardcoded to a static string. | Replaced static string with dynamic template: `{scorePct}%` with `{foldElev}×` elevation. |
| **Clinical Notes Origin** | Implied real paired clinical notes from PhysioNet 2019 | Demonstrator clinical notes are **synthetic/curated** | PhysioNet 2019 Computing in Cardiology dataset is strictly numerical (hourly vitals/labs). | Explicitly disclosed that multimodal text validation is unvalidated on real paired clinical narratives. |

---

## 2. Mathematical Denominators and Metric Integrity

Evaluated on Held-Out Test Set ($N = 4,034$):
- Ground-Truth Positives ($P = \text{TP} + \text{FN}$): **293** (7.263%)
- Ground-Truth Negatives ($N = \text{TN} + \text{FP}$): **3,741** (92.737%)
- Total Check: $293 + 3,741 = \mathbf{4,034}$. Verified strictly conserved across all confusion matrices.

### Metric Formulae Applied:
1. **Sensitivity (Recall / True Positive Rate):**
   $$\text{Sensitivity} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{\text{TP}}{293}$$
2. **Specificity (True Negative Rate):**
   $$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}} = \frac{\text{TN}}{3741}$$
3. **Precision (Positive Predictive Value, PPV):**
   $$\text{PPV} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
4. **Negative Predictive Value (NPV):**
   $$\text{NPV} = \frac{\text{TN}}{\text{TN} + \text{FN}}$$
5. **F1-Score:**
   $$\text{F1} = 2 \times \frac{\text{PPV} \times \text{Sensitivity}}{\text{PPV} + \text{Sensitivity}}$$
6. **Brier Score:**
   $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$$
7. **Expected Calibration Error (ECE, 10 Bins):**
   $$\text{ECE} = \sum_{m=1}^{10} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

---

## 3. Verified Confusion Matrices by Model at Operational Threshold 0.35

| Model | TP | FP | TN | FN | Sum | Sensitivity | Specificity | PPV | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | 246 | 1,401 | 2,340 | 47 | 4,034 | 83.96% | 62.55% | 14.94% | 0.2536 |
| **XGBoost (Calibrated)** | 46 | 35 | 3,706 | 247 | 4,034 | 15.70% | 99.06% | 56.79% | 0.2460 |
| **FT-Transformer (Calibrated)** | 30 | 26 | 3,715 | 263 | 4,034 | 10.24% | 99.30% | 53.57% | 0.1719 |
| **Random Forest** | 24 | 33 | 3,708 | 269 | 4,034 | 8.19% | 99.12% | 42.11% | 0.1371 |
| **4-Model Stacking Ensemble** | 102 | 168 | 3,573 | 191 | 4,034 | 34.81% | 95.51% | 37.78% | **0.3623** |
| **Multimodal Fusion (Calibrated)** | 53 | 48 | 3,693 | 240 | 4,034 | 18.09% | 98.72% | 52.48% | 0.2690 |

---

## 4. Operational Threshold Operating Points (Multimodal Model)

Evaluated on the Held-Out Test Set across operating thresholds:

| Operating Threshold | Sensitivity | Specificity | PPV | NPV | F1 Score | Clinical Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.091 (Val Youden J)** | 68.26% | 80.83% | 21.81% | 97.02% | 0.3306 | Optimal mathematical tradeoff between Sensitivity and Specificity |
| **0.150 (Low/Mod Cutoff)** | **54.95%** | **89.07%** | **28.25%** | **96.19%** | **0.3731** | High-sensitivity surveillance threshold with 96.2% NPV |
| **0.179 (Val Max F1)** | 54.27% | 89.23% | 28.29% | 96.14% | 0.3719 | Validation-optimized harmonic mean point |
| **0.350 (High-Risk Cutoff)** | **18.09%** | **98.72%** | **52.48%** | **93.90%** | **0.2690** | Fatigue-mitigating alert threshold (only 48 false alarms in 4,034 patients) |
| **0.500 (Standard)** | 13.99% | 99.47% | 67.21% | 93.66% | 0.2316 | Conservative diagnostic intervention |
