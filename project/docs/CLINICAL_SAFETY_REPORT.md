# CareGuard AI: Clinical Safety Surveillance Engine Audit & Alert Governance

**Document Version:** 2.1.0 (Phase 2 Audited & Verified)  
**Auditor Role:** Senior Clinical AI Research Engineer & Medical Safety Officer  
**Date:** November 2026  
**Clinical Standards:** Surviving Sepsis Campaign (SSC 2021) & Sepsis-3 International Consensus  

---

## 1. Safety Fail-Safe Architecture & Principle of Decoupled Surveillance

A critical vulnerability of purely statistical machine learning models in healthcare is **probability shrinkage under atypical distributions**:
- If an emergency patient presents in extreme shock (e.g. $\text{SBP} = 72\text{ mmHg}$, $\text{Lactate} = 5.8\text{ mmol/L}$, $\text{SpO}_2 = 85\%$) but has missing observations or an atypical demographic pattern, isotonic probability calibration or missing-data imputation could theoretically produce a moderate or low score (e.g. $p = 0.14$).
- If alert systems were tied solely to $p \ge 0.35$, such a patient would be dangerously downgraded to "Low Risk".

**CareGuard AI addresses this via a dual-layered, decoupled architecture:**

```
                                 PATIENT SNAPSHOT INPUT
                                            |
                  +-------------------------+-------------------------+
                  |                                                   |
                  v                                                   v
      STATISTICAL ML PIPELINE                               INDEPENDENT SAFETY ENGINE
     (4-Model Ensemble / Multimodal)                        (Deterministic Rule Layer)
                  |                                                   |
                  v                                                   v
        Calibrated Risk Score                               Clinical Safety Alert
          p in [0.00, 1.00]                               (NORMAL, WARNING, CRITICAL)
                  |                                                   |
                  +-------------------------+-------------------------+
                                            |
                                            v
                           COMPREHENSIVE CLINICAL ASSESSMENT
          - CRITICAL banner triggers immediately regardless of statistical score
          - Statistical probability informs risk category; Safety alert informs acute urgency
```

---

## 2. Empirical Audit of Trigger Thresholds

Every clinical trigger in `evaluate_clinical_safety_alerts` was verified for physiological justification, units, and missingness safety:

| Physiological Biomarker | Parameter Code | Warning Boundary | Critical Red-Flag Boundary | Clinical Units | Pathophysiological Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Systolic BP (SBP)** | `bpSystolic` | $< 90\text{ mmHg}$ | $< 80\text{ mmHg}$ | mmHg | Circulatory decompensation; failure of autonomic vasoconstriction |
| **Mean Arterial Pressure (MAP)** | `map` | $< 65\text{ mmHg}$ | $< 60\text{ mmHg}$ | mmHg | Surviving Sepsis perfusion target ($\text{MAP} \ge 65$). Loss of autoregulation below 60 |
| **Blood Lactate** | `lactate` | $\ge 2.2\text{ mmol/L}$ | $\ge 4.0\text{ mmol/L}$ | mmol/L | Anaerobic cellular metabolism; profound tissue hypoperfusion |
| **Oxygen Saturation ($\text{SpO}_2$)**| `spo2` | $< 92\%$ | $< 88\%$ | % | Critical hypoxemia; impending alveolar exhaustion (WHO/BTS guidelines) |
| **Respiratory Rate (RR)** | `respiratoryRate` | $\ge 24/\text{min}$ | $\ge 32/\text{min}$ or $< 8/\text{min}$ | breaths/min | Impending respiratory muscle fatigue or central respiratory depression |
| **Heart Rate (HR)** | `heartRate` | $\ge 120\text{ bpm}$ | $\ge 130\text{ bpm}$ or $< 45\text{ bpm}$ | bpm | Extreme tachyarrhythmia or dangerous bradycardia / conduction failure |
| **Serum Creatinine** | `creatinine` | $\ge 2.0\text{ mg/dL}$ | $\ge 3.0\text{ mg/dL}$ | mg/dL | Acute Kidney Injury (KDIGO Stage 2/3); renal hypoperfusion |
| **Platelet Count** | `platelets` | $< 100\times 10^3/\mu\text{L}$ | $< 50\times 10^3/\mu\text{L}$ | $10^3/\mu\text{L}$ | Acute consumption coagulopathy / Disseminated Intravascular Coagulation (DIC) |
| **Total Bilirubin** | `total_bilirubin` | $\ge 2.0\text{ mg/dL}$ | $\ge 3.0\text{ mg/dL}$ | mg/dL | Acute cholestatic hepatic dysfunction / SOFA liver score $+2$ |
| **Body Temperature** | `temperature` | $\ge 39.0^\circ\text{C}$ or $< 35.5^\circ\text{C}$ | $\ge 40.0^\circ\text{C}$ or $< 35.0^\circ\text{C}$ | °C | Severe hyperpyrexia or hypothermic dysregulated sepsis response |

---

## 3. Fail-Safe Verification: Score Immunity

In `ai_service/tests/test_targeted_phase2.py`:
- A test case with severe physiological derangements ($\text{SBP} = 75\text{ mmHg}$, $\text{Lactate} = 5.5\text{ mmol/L}$, $\text{SpO}_2 = 86\%$) was evaluated with an artificially forced low ML probability ($p = 0.05$).
- **Result:** The system immediately outputs `alert.level = "CRITICAL"`, proving that **a low ML probability cannot suppress an urgent physiological alert**.
- Missing fields are safely handled via `None` checks without throwing exceptions or generating false alerts.

---

## 4. Clinical Escalation Protocols

When an alert triggers, the system automatically attaches structured clinical advice:
- **`CRITICAL`:** *"Initiate emergency clinical review, activate medical rapid response / ICU consultation, secure airway/oxygenation, establish IV access, draw repeat arterial lactate and blood cultures, and administer urgent IV fluid resuscitation or vasopressor therapy as clinically indicated."*
- **`WARNING`:** *"Perform prompt physician bedside evaluation, repeat vital sign monitoring at shortened intervals, check repeat blood lactate and inflammatory markers, and investigate underlying infectious source."*
- **`NORMAL`:** *"Maintain standard clinical care pathway and routine vital sign surveillance. Re-evaluate promptly if clinical status changes or patient reports new symptoms."*
