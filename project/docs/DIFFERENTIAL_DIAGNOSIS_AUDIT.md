# CareGuard AI: Differential Diagnosis Audit, Clinical Decision Rules & Diagnostic Workup Guidelines

**Document Version:** 2.1.0 (Phase 2 Audited & Verified)  
**Auditor Role:** Senior Clinical AI Research Engineer & Medical Informatician  
**Date:** November 2026  
**Status:** Empirically Verified & Integrated into FastAPI and React Services  

---

## 1. Clinical Rationale & Scope

A fundamental risk in algorithmic acute screening is **diagnostic anchoring** — presuming that every patient with fever, tachycardia, or hypotension has sepsis, thereby overlooking critical non-sepsis acute mimics that require radically different interventions (e.g. thrombolysis for pulmonary embolism, cardiac catheterization for cardiogenic shock, insulin and fluid protocols for DKA, or epinephrine for anaphylaxis).

CareGuard AI incorporates an automated clinical differential diagnosis engine that:
1. Infers the likely anatomical focus of infection (Urinary, Pulmonary, Abdominal, Skin/Soft Tissue, CNS, Bloodstream).
2. Evaluates deterministic screening rules for **5 life-threatening acute non-sepsis deterioration syndromes**.
3. Replaces arbitrary concordance percentages with honest, qualitative screening alerts (`Screening Consideration — Requires Diagnostic Confirmation`).
4. Outlines the specific missing diagnostic workup tests required to confirm or exclude each condition.

---

## 2. Specification of the 5 Acute Non-Sepsis Differentials

### 2.1 Differential 1: Cardiogenic Shock (`ICD-10: R57.0`)
- **Clinical Rationale:** Acute circulatory collapse secondary to left ventricular myocardial dysfunction rather than vasodilation. Fluid boluses in cardiogenic shock exacerbate acute pulmonary edema.
- **Input Measurements Evaluated:**
  - Blood Pressure ($\text{SBP} < 90\text{ mmHg}$ or $\text{MAP} < 65\text{ mmHg}$)
  - Heart Rate ($\text{HR} \ge 105\text{ bpm}$)
  - Temperature ($36.0^\circ\text{C} \le \text{Temp} \le 38.0^\circ\text{C}$, afebrile)
  - White Blood Cell count ($\text{WBC} \le 11.5\times 10^3/\mu\text{L}$, non-inflammatory)
  - Clinical narrative notes (keywords: *chest pain, MI, myocardial infarction, STEMI, NSTEMI, troponin, heart failure, CHF, reduced EF*)
- **Detection Criteria:**
  $$\left[(\text{SBP} < 90 \lor \text{MAP} < 65) \land \text{HR} \ge 105 \land \text{Afebrile} \land \text{WBC} \le 11.5\right] \lor \left[(\text{SBP} < 90 \lor \text{MAP} < 65) \land \text{Cardiac Note}\right]$$
- **Rule Type:** Rule-Based (`is_rule_based = True`).
- **Clinical Status:** *Screening Consideration — Requires Diagnostic Confirmation*.
- **Missing Diagnostic Workup Tests:** 12-lead ECG, cardiac troponin I/T, bedside transthoracic echocardiogram (LVEF and wall motion assessment), NT-proBNP.
- **Limitations:** Cannot definitively rule out septic cardiomyopathy or mixed distributive/cardiogenic shock without bedside echocardiography.

---

### 2.2 Differential 2: Acute Pulmonary Embolism (PE) (`ICD-10: I26.99`)
- **Clinical Rationale:** Acute pulmonary vascular occlusion causing severe ventilation/perfusion ($V/Q$) mismatch, right ventricular strain, and obstructive shock.
- **Input Measurements Evaluated:**
  - Oxygen Saturation ($\text{SpO}_2 < 90\%$)
  - Respiratory Rate ($\text{RR} \ge 24/\text{min}$)
  - Heart Rate ($\text{HR} \ge 100\text{ bpm}$)
  - Body Temperature ($\text{Temp} \le 38.0^\circ\text{C}$)
  - Clinical narrative notes (keywords: *pulmonary embolism, PE, DVT, deep vein thrombosis, calf swelling, pleuritic, hemoptysis*)
- **Detection Criteria:**
  $$\left[\text{SpO}_2 < 90\% \land \text{RR} \ge 24 \land \text{HR} \ge 100 \land \text{Temp} \le 38.0^\circ\text{C}\right] \lor \text{PE Note Keywords}$$
- **Rule Type:** Rule-Based (`is_rule_based = True`).
- **Clinical Status:** *Screening Consideration — Requires Diagnostic Confirmation*.
- **Missing Diagnostic Workup Tests:** CT Pulmonary Angiography (CTPA), plasma D-dimer, lower extremity venous duplex ultrasound, bedside echocardiogram (McConnell's sign / RV strain).
- **Limitations:** Hypoxemia and tachypnea alone are non-specific and can overlap with pneumonia or atelectasis; definitive exclusion requires CTPA or high-probability $V/Q$ scan.

---

### 2.3 Differential 3: Severe Hypovolemic Shock / Dehydration (`ICD-10: R57.1` / `E86.0`)
- **Clinical Rationale:** Intravascular volume depletion causing prerenal hypoperfusion without severe systemic cellular metabolic failure or infectious leukocytosis.
- **Input Measurements Evaluated:**
  - Blood Pressure ($\text{SBP} < 90\text{ mmHg}$ or $\text{MAP} < 65\text{ mmHg}$)
  - Serum Creatinine ($\ge 1.8\text{ mg/dL}$)
  - Blood Urea Nitrogen ($\text{BUN} \ge 25\text{ mg/dL}$)
  - Blood Lactate ($< 2.0\text{ mmol/L}$, normal)
  - White Blood Cells ($\text{WBC} \le 12.0\times 10^3/\mu\text{L}$)
  - Clinical narrative notes (keywords: *dehydration, hypovolemia, poor oral intake, vomiting, diarrhea, blood loss, hemorrhage, fluid deficit*)
- **Detection Criteria:**
  $$\left[(\text{SBP} < 90 \lor \text{MAP} < 65) \land (\text{Creatinine} \ge 1.8 \lor \text{BUN} \ge 25) \land \text{Lactate} < 2.0 \land \text{WBC} \le 12.0\right] \lor \text{Hypovolemia Note}$$
- **Rule Type:** Rule-Based (`is_rule_based = True`).
- **Clinical Status:** *Screening Consideration — Requires Diagnostic Confirmation*.
- **Missing Diagnostic Workup Tests:** Fluid responsiveness assessment (passive leg raise / IVC ultrasound collapse $> 50\%$), urine electrolytes (FeNa $< 1\%$), hematocrit/hemoglobin trend.
- **Limitations:** Early sepsis can coexist with dehydration before significant hyperlactatemia manifests.

---

### 2.4 Differential 4: Diabetic Ketoacidosis (DKA) / Severe Metabolic Acidosis (`ICD-10: E10.10`)
- **Clinical Rationale:** Severe insulin deficiency leading to ketoacidosis and compensatory respiratory alkalosis (Kussmaul breathing) that mimics septic tachypnea and tachycardia.
- **Input Measurements Evaluated:**
  - Blood Glucose ($\ge 250\text{ mg/dL}$)
  - Respiratory Rate ($\text{RR} \ge 24/\text{min}$, compensatory hyperventilation)
  - Arterial/Venous Blood pH ($\le 7.30$)
  - Serum Bicarbonate ($\text{HCO}_3 \le 18\text{ mmol/L}$)
  - Clinical narrative notes (keywords: *DKA, diabetic ketoacidosis, ketones, kussmaul, hyperglycemia*)
- **Detection Criteria:**
  $$\left[\text{Glucose} \ge 250 \land \text{RR} \ge 24\right] \lor \left[\text{pH} \le 7.30 \lor \text{Bicarbonate} \le 18\right] \lor \text{DKA Note}$$
- **Rule Type:** Rule-Based (`is_rule_based = True`).
- **Clinical Status:** *Screening Consideration — Requires Diagnostic Confirmation*.
- **Missing Diagnostic Workup Tests:** Serum beta-hydroxybutyrate, urine dipstick for ketones, arterial blood gas (ABG), serum electrolytes to calculate serum anion gap ($[\text{Na}^+] - ([\text{Cl}^-] + [\text{HCO}_3^-])$).
- **Limitations:** Severe sepsis itself can trigger stress hyperglycemia or secondary lactic acidosis; anion gap and ketone measurement are essential to distinguish pure lactic acidosis from ketoacidosis.

---

### 2.5 Differential 5: Anaphylactic Shock (`ICD-10: T78.2`)
- **Clinical Rationale:** IgE-mediated acute systemic mast cell degranulation triggering distributive vasodilation and bronchospasm.
- **Input Measurements Evaluated:**
  - Blood Pressure ($\text{SBP} < 85\text{ mmHg}$ or $\text{MAP} < 60\text{ mmHg}$)
  - Respiratory Rate ($\text{RR} \ge 26/\text{min}$, bronchospasm / stridor)
  - Heart Rate ($\text{HR} \ge 115\text{ bpm}$)
  - Temperature ($\text{Temp} \le 37.5^\circ\text{C}$, afebrile)
  - White Blood Cells ($\text{WBC} \le 11.0\times 10^3/\mu\text{L}$)
  - Clinical narrative notes (keywords: *anaphylaxis, allergic, allergy, bee sting, peanut, urticaria, hives, angioedema, stridor*)
- **Detection Criteria:**
  $$\left[\text{SBP} < 85 \land \text{RR} \ge 26 \land \text{HR} \ge 115 \land \text{Temp} \le 37.5^\circ\text{C} \land \text{WBC} \le 11.0\right] \lor \text{Allergy Note}$$
- **Rule Type:** Rule-Based (`is_rule_based = True`).
- **Clinical Status:** *Screening Consideration — Requires Diagnostic Confirmation*.
- **Missing Diagnostic Workup Tests:** Immediate bedside airway inspection, dermatologic evaluation (urticaria/flushing/angioedema), serum tryptase drawn within 2 hours of onset.
- **Limitations:** Immediate clinical inspection is mandatory; rule-based screening flags acute risk but cannot replace visual airway assessment.

---

## 3. Elimination of Arbitrary Pseudo-Concordance Values

In previous exploratory versions, rule-based differentials generated arbitrary pseudo-probabilities (e.g. `probability = 0.92` for AKI or `0.45` for hypovolemia). This was identified as scientifically invalid, as the models were never trained or calibrated on multi-disease cohorts.

**Enforced Correction:**
- The statistical probability field (`probability`) is populated **exclusively for the primary model sepsis prediction** (reflecting calibrated isotonic risk $p \in [0.0, 1.0]$).
- All rule-based differential considerations explicitly report:
  - `is_rule_based = True`
  - `probability = 0.0`
  - `likelihood = "Screening Consideration"`
  - `clinical_status = "Screening Consideration - Requires Diagnostic Confirmation"`
  - `missing_confirmatory_data` explicitly outlining the mandatory clinical diagnostics.
- The React frontend displays **"Rule-Based Alert"** in place of misleading percentage numbers.
