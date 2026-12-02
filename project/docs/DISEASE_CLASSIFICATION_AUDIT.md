# CareGuard AI: Sepsis-3 Disease Classification, Diagnostic Staging & Terminology Audit

**Document Version:** 2.1.0 (Phase 2 Audited & Verified)  
**Auditor Role:** Senior Clinical AI Research Engineer & Medical Informatician  
**Date:** November 2026  
**Clinical Reference Standard:** Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3, Singer et al., *JAMA* 2016; 315(8):801–810)  

---

## 1. Executive Summary & Clinical Governance

A machine learning clinical decision-support system must never present a pure scalar statistical probability (e.g. $p = 0.38$) as a definitive medical diagnosis. In high-stakes emergency and ICU settings, the system must clearly distinguish between:
1. **Statistical Screening Risk Probability ($p \in [0.0, 1.0]$):** The model's calibrated empirical likelihood that the patient belongs to the positive ICU sepsis cohort.
2. **Operational Risk Category:** Stratified triage vigilance tiers (Low $< 0.15$, Moderate $0.15–0.35$, High $\ge 0.35$).
3. **Abnormal Physiological Indicators:** Objective clinical parameters breaching normal reference bounds.
4. **Clinical Interpretation & Diagnostic Staging:** Grounded assessment aligned with Sepsis-3 consensus definitions.
5. **Differential Diagnostic Considerations:** Potential non-sepsis acute deterioration syndromes requiring diagnostic exclusion.

---

## 2. Terminology Correction & Sepsis-3 Alignment

### 2.1 Complete Retirement of "Severe Sepsis"
Under obsolete 1991/2001 Sepsis-1 and Sepsis-2 definitions, "Severe Sepsis" was defined as sepsis complicated by acute organ dysfunction. The 2016 Sepsis-3 International Consensus officially **retired the term "Severe Sepsis" as redundant**:
> *“Sepsis is defined as life-threatening organ dysfunction caused by a dysregulated host response to infection.”*

CareGuard AI enforces this across all schemas, backend models, and UI views. The word "Severe Sepsis" has been completely eliminated from the codebase.

### 2.2 Clarification: SIRS Is NOT a Sepsis-3 Stage
SIRS (Systemic Inflammatory Response Syndrome) criteria ($\text{HR} > 90$, $\text{RR} \ge 20$, $\text{Temp} \ge 38.0^\circ\text{C}$ or $< 36.0^\circ\text{C}$, $\text{WBC} > 12.0$ or $< 4.0\times 10^3/\mu\text{L}$) were rejected by Sepsis-3 as a definition for sepsis due to poor specificity. In CareGuard AI:
- SIRS is classified as an **acute systemic inflammatory warning** (`ICD-10: R65.10` if with suspected infection; `R65.11` if non-infectious).
- SIRS is **explicitly documented as NOT being a formal Sepsis-3 stage**.

### 2.3 Clarification: Low Blood Pressure Alone Does NOT Confirm Septic Shock
Septic shock is defined by Sepsis-3 as a subset of sepsis with profound circulatory and cellular/metabolic abnormalities. Diagnostic criteria strictly require:
1. Persistent hypotension requiring vasopressors to maintain $\text{MAP} \ge 65\text{ mmHg}$
2. Serum lactate $> 2.0\text{ mmol/L}$ despite adequate volume resuscitation

**Audit Finding & Rule Correction:**
- If $\text{SBP} < 90\text{ mmHg}$ or $\text{MAP} < 65\text{ mmHg}$ occurs **with** $\text{Lactate} \ge 2.0\text{ mmol/L}$ (and especially $\ge 4.0\text{ mmol/L}$), the patient meets criteria for **Septic Shock** (`ICD-10: R65.21`).
- If $\text{SBP} < 90\text{ mmHg}$ occurs with normal lactate ($< 2.0\text{ mmol/L}$), the system classifies the condition as **"Sepsis with Systemic Hypotension (Impending Shock / Under-resuscitation)"** (`ICD-10: A41.9`), clearly warning that low blood pressure alone cannot confirm septic shock and that hypovolemia or drug-induced vasodilation must be investigated.

### 2.4 Incomplete SOFA Measurements Must NOT Be Represented as Complete SOFA
The Sequential Organ Failure Assessment (SOFA) evaluates 6 distinct organ systems (Respiration $\text{PaO}_2/\text{FiO}_2$, Coagulation Platelets, Liver Bilirubin, Cardiovascular MAP/vasopressors, CNS Glasgow Coma Scale, Renal Creatinine/Urine output). When a patient only has Creatinine or $\text{SpO}_2$ recorded:
- The system labels them as **"Partial SOFA Biomarker Screening"**.
- It does **not** claim to have computed a validated full SOFA score.

---

## 3. Standardized Diagnostic Taxonomy

```
+----------------------------------------------------------------------------------------------------+
|                                  CAREGUARD AI CLINICAL STAGING MATRIX                              |
+----------------------------------------------------------------------------------------------------+
| Stage 1: Low Sepsis Risk Baseline (ICD-10: Z03.89)                                                 |
|   - Vitals and labs within normal physiological limits                                             |
|   - Calibrated ML score < 0.15 (LOW risk category)                                                 |
|   - Clinical Action: Routine clinical surveillance; re-evaluate if symptoms change                 |
+----------------------------------------------------------------------------------------------------+
| Stage 2: Systemic Inflammatory Response Syndrome / SIRS (ICD-10: R65.10)                           |
|   - Meets >= 2 SIRS criteria without evidence of acute organ failure                               |
|   - Lactate < 2.0 mmol/L, Creatinine < 1.5 mg/dL, SpO2 >= 92%                                      |
|   - Calibrated ML score 0.15 - 0.35 (MODERATE risk category)                                       |
|   - Clinical Action: Shortened interval vital monitoring, repeat lactate, investigate source       |
+----------------------------------------------------------------------------------------------------+
| Stage 3: Sepsis with Acute Organ Dysfunction (ICD-10: A41.9)                                       |
|   - Suspected infection with evidence of acute organ dysfunction                                   |
|   - Biomarkers: Creatinine >= 2.0 mg/dL, SpO2 < 90%, Platelets < 100 K/µL, or Bilirubin >= 2.0 mg/dL |
|   - Calibrated ML score >= 0.35 (HIGH risk category)                                               |
|   - Clinical Action: Blood cultures, IV broad-spectrum antibiotics, IV crystalloid resuscitation   |
+----------------------------------------------------------------------------------------------------+
| Stage 4: Septic Shock (ICD-10: R65.21)                                                             |
|   - Sepsis complicated by profound circulatory collapse AND cellular metabolic failure            |
|   - Criteria: SBP < 90 or MAP < 65 mmHg AND Serum Lactate >= 2.0 mmol/L (>= 4.0 severe)            |
|   - Calibrated ML score >= 0.35 (HIGH risk category) + Independent CRITICAL Safety Alert           |
|   - Clinical Action: Emergency ICU consultation, immediate rapid response, vasopressor therapy     |
+----------------------------------------------------------------------------------------------------+
```

---

## 4. Separation of Responsibilities in API Payloads

To prevent clinical confusion, `RiskPrediction` explicitly returns segregated fields:
1. `score`: Calibrated mathematical probability (e.g. `0.3741`)
2. `level`: Triage category (`"high"`)
3. `abnormal_indicators`: Concrete list of breached physiological boundaries
4. `clinical_interpretation`: Descriptive syndromic characterization with explicit disclaimer
5. `differential_diagnoses`: Ranked considerations clearly labeled as rule-based or model-derived
6. `safety_alert`: Independent red-flag alert decoupled from statistical ML probability
