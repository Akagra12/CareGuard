# CareGuard AI: Comprehensive Feature Audit, Candidate Biomarker Investigation & Missingness Analysis

**Document Version:** 2.1.0 (Phase 2 Audited & Verified)  
**Auditor Role:** Senior Clinical Data Scientist & ML Systems Architect  
**Date:** November 2026  
**Dataset Reference:** PhysioNet / Computing in Cardiology Challenge 2019 ($N=40,336$ encounters)  

---

## 1. Executive Summary & Objective

In this second-phase audit, all physiological vital signs, laboratory biomarkers, and calculated clinical parameters supported across the CareGuard AI platform were evaluated. Specifically, candidate biomarkers were audited against:
1. Availability in the raw PhysioNet 2019 dataset (41 PSV columns)
2. Representation in `ml_research/data/processed/patients_processed.csv`
3. Missingness percentages and clinical unit definitions
4. Compatibility with the 10-feature vector expected by the trained ML models (LightGBM, XGBoost, Random Forest, FT-Transformer)
5. Current inference pipeline integration in FastAPI, Node.js, and React
6. Necessity of retraining vs. rule-based clinical safety integration

---

## 2. Full Candidate Biomarker Investigation Matrix

The table below documents the empirical status of every core and candidate biomarker in the project:

| Biomarker | Raw PhysioNet Col | In `patients_processed`? | Missingness in Cohort | Clinical Units | Used by Trained ML Models? | Used by Safety Alerts & Differentials? | Retraining Required for ML Vector? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Heart Rate (HR)** | `HR` | Yes (`HR_last`) | 9.9% (raw) / 5.0% | bpm | **Yes (Core 10)** | Yes (Tachycardia / Bradycardia) | No (Currently in vector) |
| **Oxygen Saturation ($\text{SpO}_2$)** | `O2Sat` | Yes (`O2Sat_last`) | 13.1% (raw) / 5.0% | % | **Yes (Core 10)** | Yes (Hypoxemia / Pulmonary PE) | No (Currently in vector) |
| **Body Temperature** | `Temp` | Yes (`Temp_last`) | 66.1% (raw) / 5.0% | °C (converted from °F) | **Yes (Core 10)** | Yes (Fever / Hypothermia) | No (Currently in vector) |
| **Systolic BP (SBP)** | `SBP` | Yes (`SBP_last`) | 14.6% (raw) / 5.0% | mmHg | **Yes (Core 10)** | Yes (Hypotension / Shock) | No (Currently in vector) |
| **Respiratory Rate (RR)** | `Resp` | Yes (`Resp_last`) | 15.4% (raw) / 5.0% | breaths/min | **Yes (Core 10)** | Yes (Tachypnea / Acidosis) | No (Currently in vector) |
| **White Blood Cells (WBC)** | `WBC` | Yes (`WBC_last`) | 86.4% (raw) / 6.5% | $10^3/\mu\text{L}$ (K/$\mu\text{L}$) | **Yes (Core 10)** | Yes (Leukocytosis / Leukopenia) | No (Currently in vector) |
| **Serum Creatinine** | `Creatinine` | Yes (`Creatinine_last`) | 88.3% (raw) / 5.1% | mg/dL | **Yes (Core 10)** | Yes (Renal Failure / AKI) | No (Currently in vector) |
| **Blood Lactate** | `Lactate` | Yes (`Lactate_last`) | 92.5% (raw) / 69.0% | mmol/L | **Yes (Core 10)** | Yes (Cellular Hypoperfusion / Shock) | No (Currently in vector) |
| **Patient Age** | `Age` | Yes (`Age`) | 0.0% | years | **Yes (Core 10)** | Yes (Baseline stratification) | No (Currently in vector) |
| **Biological Gender** | `Gender` | Yes (`Gender`) | 0.0% | Binary (0=F, 1=M) | **Yes (Core 10)** | Contextual | No (Currently in vector) |
| **Mean Arterial Pressure (MAP)** | `MAP` | Yes (`MAP_last`) | 0.3% | mmHg | **No (Kept outside)** | **Yes (Surviving Sepsis MAP < 65)** | Yes (if added to ML vector) |
| **Diastolic BP (DBP)** | `DBP` | Yes (`DBP_last`) | 18.4% | mmHg | **No** | Yes (Used to calculate MAP) | Yes (if added to ML vector) |
| **Blood Urea Nitrogen (BUN)** | `BUN` | Yes (`BUN_last`) | 5.0% | mg/dL | **No** | **Yes (Prerenal azotemia differential)** | Yes (if added to ML vector) |
| **Platelet Count** | `Platelets` | Yes (`Platelets_last`) | 6.4% | $10^3/\mu\text{L}$ (K/$\mu\text{L}$) | **No** | **Yes (Thrombocytopenia alert < 100)** | Yes (if added to ML vector) |
| **Hemoglobin (Hgb)** | `Hgb` | Yes (`Hgb_last`) | 6.1% | g/dL | **No** | Yes (Severe anemia differential < 7.0) | Yes (if added to ML vector) |
| **Blood Glucose** | `Glucose` | Yes (`Glucose_last`) | 3.9% | mg/dL | **No** | **Yes (DKA / Hyperglycemia >= 250)** | Yes (if added to ML vector) |
| **Total Bilirubin** | `Bilirubin_total`| Yes (`Bilirubin_total_last`) | 64.7% | mg/dL | **No** | **Yes (Hepatic failure alert >= 2.0)** | Yes (if added to ML vector) |
| **Blood pH** | `pH` | Yes (`pH_last`) | 53.1% | Dimensionless | **No** | **Yes (Acidemia differential <= 7.30)** | Yes (if added to ML vector) |
| **Bicarbonate ($\text{HCO}_3$)** | `HCO3` | No (in raw PSV only) | ~50% in raw | mmol/L or mEq/L | **No** | **Yes (Metabolic acidosis <= 18)** | Yes (if added to ML vector) |
| **Hematocrit (Hct)** | `Hct` | No (in raw PSV only) | ~8% in raw | % | **No** | Optional reference ($\approx 3\times\text{Hgb}$) | Yes (if added to ML vector) |
| **$\text{PaO}_2$** | Not direct | No (derived from $\text{SaO}_2$) | Not measured | mmHg | **No** | Optional SOFA pulmonary ratio | N/A |
| **$\text{FiO}_2$** | `FiO2` | No (in raw PSV only) | High sparsity | % | **No** | Optional SOFA pulmonary ratio | Yes (if added to ML vector) |
| **Urine Output** | **ABSENT** | **ABSENT** | **100% Absent** | mL/hr | **No** | Optional external clinical input | Cannot be trained from PhysioNet |

---

## 3. Methodological Rule on Input Compatibility

A foundational rule of clinical machine learning engineering governs CareGuard AI:
> **"Do not send additional features into a model that expects a different feature schema."**

### 3.1 Separation of Responsibilities
1. **The Machine Learning Vector (`FEATURE_ORDER`):**
   - The trained gradient boosting and FT-Transformer models strictly accept a 10-dimensional input vector:
     $$\mathbf{x} = [\text{HR}, \text{SpO}_2, \text{Temp}, \text{SBP}, \text{RR}, \text{WBC}, \text{Creatinine}, \text{Lactate}, \text{Age}, \text{Gender}]$$
   - Adding BUN, Glucose, Platelets, or MAP directly into this vector without retraining would corrupt input dimensions, trigger scikit-learn feature-name exceptions, and invalidate all reproduced AUROC/AUPRC benchmarks.
2. **Clinical Surveillance & Differential Reasoning Layer:**
   - Extended biomarkers (MAP, Platelets, BUN, Glucose, Bilirubin, pH, Bicarbonate) are accepted by the API schemas (`VitalsInput`, `LabsInput`) and parsed into the **Clinical Safety Alert Engine** and **Differential Diagnosis Engine**.
   - These biomarkers drive critical non-sepsis triage rules (e.g. DKA, cardiogenic shock, prerenal hypovolemia, acute thrombocytopenia) without tampering with the validated 10-feature ML model weights.

---

## 4. Calculated Mean Arterial Pressure (MAP)

- **Formula:**
  $$\text{MAP} = \text{round}\left(\frac{\text{SBP} + 2\times\text{DBP}}{3}, 1\right)$$
- **Range & Consistency Validation:**
  - $\text{SBP} \in [40, 260]\text{ mmHg}$, $\text{DBP} \in [20, 160]\text{ mmHg}$, $\text{MAP} \in [30, 200]\text{ mmHg}$.
  - If $\text{SBP} \le \text{DBP}$, a physiological inconsistency warning is logged.
  - If either SBP or DBP is missing, the system uses the directly provided `map` field if available; otherwise, MAP is marked unmeasured.
- **Model Expectation:** The trained ML models evaluate `SBP_last` and do **not** take MAP in their input matrix, preventing multicollinearity and schema breakage.
