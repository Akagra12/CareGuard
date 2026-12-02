# CareGuard AI: Dataset Architecture, Patient Splitting, Leakage Audit & External Cohort Investigation

**Document Version:** 2.1.0 (Phase 2 Audited & Verified)  
**Auditor Role:** Senior Clinical Data Scientist & Reproducibility Auditor  
**Date:** November 2026  
**Primary Dataset Reference:** PhysioNet / Computing in Cardiology Challenge 2019 ($N=40,336$)  

---

## 1. Primary Dataset Verification (PhysioNet 2019 Sepsis Cohort)

The machine learning foundation of CareGuard AI is built upon the **PhysioNet / Computing in Cardiology Challenge 2019** dataset (`training_setA` from Emory Healthcare, `training_setB` from Beth Israel Deaconess Medical Center).

### 1.1 Empirical Dataset Profile
- **Total Records:** 40,336 patient encounters
- **Unique Patient Identifiers:** 40,336 (Verified: exactly 1 stay per unique patient ID; zero duplicate records)
- **Positive Sepsis Encounters:** 2,932 (Cohort prevalence: 7.27%)
- **Negative Encounters:** 37,404 (92.73%)
- **Hospital Distribution:**
  - System A (`training_setA`): 20,336 patients
  - System B (`training_setB`): 20,000 patients

---

## 2. Partitioning Protocol & Patient-Level Disjointness

To guarantee zero patient identity leakage and preserve scientific integrity:

$$\text{Patient-Level Stratified Shuffle Split (seed = 42)}$$

```
                                  FULL COHORT
                           N = 40,336 (2,932 Sepsis)
                                       |
          +----------------------------+----------------------------+
          |                                                         |
          v                                                         v
   DEVELOPMENT SET                                           HELD-OUT TEST SET
N = 36,302 (2,639 Sepsis)                                 N = 4,034 (293 Sepsis)
   [Stratified 90%]                                           [Stratified 10%]
          |                                                         |
    +-----+-----+                                                   |
    |           |                                                   |
    v           v                                                   v
TRAINING   VALIDATION                                        STRICTLY SEALED
 N=32,268    N=4,034                                            EVALUATION
(2,346 pos) (293 pos)                                          (Unseen Test)
  [80%]       [10%]                                                [10%]
```

### 2.1 Verification of Set Disjointness
Verified empirically via `ai_service/tests/test_research_audit_and_leakage.py`:
- $\text{Train} \cap \text{Val} = \emptyset$
- $\text{Train} \cap \text{Test} = \emptyset$
- $\text{Val} \cap \text{Test} = \emptyset$
- **Result:** **Zero patient overlap across all sets.**

### 2.2 Leakage Audit Summary
1. **Target Leakage:** None. Target outcome is binary sepsis onset labeled at $t_{\text{sepsis}}$.
2. **Prediction Horizon:** In positive patients, observations are restricted to the pre-onset window ($t_{\text{pred}} \le t_{\text{sepsis}} - 6\text{h}$), simulating clinical early warning 6 hours prior to clinical diagnosis.
3. **Imputer Isolation:** Imputers and scalers were fit **exclusively on the training partition** ($N=32,268$). Validation and test splits were transformed using frozen parameters.
4. **Calibration Isolation:** Isotonic regression calibration was fit strictly on validation predictions; test data was never used for calibration fitting or threshold selection.

---

## 3. Investigation of External Cohorts (MIMIC-IV & eICU)

As required by Phase 2 audit guidelines, the feasibility of external validation using **MIMIC-IV** (Johnson et al., PhysioNet) and **eICU Collaborative Research Database** (Pollard et al., PhysioNet) was investigated:

### 3.1 Data Access & Governance Status
- **CITI Training & DUA Requirement:** Both MIMIC-IV and eICU contain de-identified real-world clinical EHR records and clinical notes governed by PhysioNet Credentialed Data Use Agreements. They require formal human subjects research training (CITI Data or Specimens Only Research) and institutional approval.
- **Local Workspace Audit:** A comprehensive filesystem scan of the current workspace confirmed that **neither MIMIC-IV nor eICU is downloaded or stored locally**.
- **Scientific Honesty Protocol:**
  - **No external validation results are claimed on MIMIC-IV or eICU.**
  - **No synthetic data has been blended with PhysioNet to mimic external cohorts.**
  - All verified model metrics in this project reflect strictly the **PhysioNet 2019 held-out test split ($N=4,034$)**.

### 3.2 Roadmap for External Validation
To execute true external validation for academic publication:
1. Complete CITI credentialing on PhysioNet and gain access to `mimiciv` (v2.2) and `mimic-iv-note`.
2. Extract the Sepsis-3 ICU cohort according to standard Angus or Singer criteria.
3. Align the 10 core features to equivalent MIMIC `chartevents` and `labevents` item IDs.
4. Extract aligned progress notes written within the 6-hour pre-onset window.
5. Evaluate the frozen CareGuard AI models on the out-of-distribution MIMIC cohort without retraining.
