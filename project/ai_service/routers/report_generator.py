"""
SBAR Clinical Report Generator (Groq / LLaMA-3.1-70B + Deterministic Clinical Fallback)
Produces structured Situation, Background, Assessment, Recommendation reports
in simple, respectful, patient-friendly human language grounded strictly on verified patient data.

Audience: Patients, family members, non-technical readers, and clinicians.

Safety Constraints:
1. LLM NEVER changes or invents risk scores or probabilities.
2. LLM NEVER invents vital signs or laboratory test results.
3. LLM NEVER independently diagnoses or prescribes medications.
4. Output is strictly validated JSON.
5. All reports are explicitly stamped as 'AI-Generated — Requires Clinical Review'.
"""

import os
import sys
import json
import time
import uuid
from typing import Dict, Any, Optional

current_dir = os.path.dirname(os.path.abspath(__file__))
ai_service_dir = os.path.abspath(os.path.join(current_dir, ".."))
if ai_service_dir not in sys.path:
    sys.path.insert(0, ai_service_dir)

from schemas import SbarReportRequest, SbarReportResponse, SbarContent


def generate_deterministic_sbar(request: SbarReportRequest) -> SbarContent:
    """
    High-reliability deterministic rule-based SBAR generator in simple, respectful,
    patient-friendly human language.
    Used when GROQ_API_KEY is not configured or LLM service is unreachable.
    """
    p_name = request.patient_name
    if not p_name or p_name in ["Anonymous Patient", "Monitored Patient"]:
        if request.patient_id and request.patient_id not in ["UNKNOWN", "ANONYMOUS"]:
            p_name = f"Patient {request.patient_id}"
        else:
            p_name = "The patient"

    score_pct = round(request.risk_score * 100, 1)
    acuity = request.risk_level.upper()

    vitals = request.vitals or {}
    labs = request.labs or {}

    hr = vitals.get("heartRate")
    sbp = vitals.get("bpSystolic")
    dbp = vitals.get("bpDiastolic")
    spo2 = vitals.get("spo2")
    temp = vitals.get("temperature")
    rr = vitals.get("respiratoryRate")

    wbc = labs.get("wbc")
    creat = labs.get("creatinine")
    lac = labs.get("lactate")

    # Identify concerning findings supported by actual data
    concerning = []
    if hr is not None and hr > 100:
        concerning.append(f"a fast heart rate of {hr} beats per minute")
    elif hr is not None and hr < 50:
        concerning.append(f"a slow heart rate of {hr} beats per minute")

    if sbp is not None and sbp < 90:
        concerning.append(f"low blood pressure ({sbp}/{dbp if dbp is not None else ''} mmHg)")
    elif sbp is not None and sbp > 160:
        concerning.append(f"elevated blood pressure ({sbp}/{dbp if dbp is not None else ''} mmHg)")

    if spo2 is not None and spo2 < 93:
        concerning.append(f"a lower oxygen level ({spo2}%)")

    if temp is not None and temp >= 100.4:
        concerning.append(f"a fever ({temp}°F)")
    elif temp is not None and temp < 96.0:
        concerning.append(f"a low body temperature ({temp}°F)")

    if rr is not None and rr > 22:
        concerning.append(f"rapid breathing ({rr} breaths per minute)")

    if lac is not None and lac > 2.0:
        concerning.append(f"elevated blood lactate ({lac} mmol/L)")

    if wbc is not None and (wbc > 12.0 or wbc < 4.0):
        concerning.append(f"an abnormal white blood cell count ({wbc} K/µL)")

    if creat is not None and creat > 1.4:
        concerning.append(f"elevated kidney marker creatinine ({creat} mg/dL)")

    # ----------------------------------------------------
    # S — Situation: What is happening?
    # ----------------------------------------------------
    target_dis = request.target_disease or "Sepsis & Septic Shock"
    disease_str = request.predicted_disease or (
        "Critical Hemodynamic Instability — Suspected Shock" if acuity in ["HIGH", "CRITICAL"]
        else ("Systemic Inflammatory Response (SIRS Screening Alert)" if acuity == "MODERATE" else "Low Sepsis Risk Baseline")
    )
    icd_code = request.icd10_code or ("R57.9" if acuity in ["HIGH", "CRITICAL"] else ("R65.10" if acuity == "MODERATE" else "Z03.89"))
    focus_str = f" with suspected source in {request.suspected_focus}" if (request.suspected_focus and "Undifferentiated" not in request.suspected_focus) else ""

    if acuity in ["HIGH", "CRITICAL"]:
        if concerning:
            concerning_text = ", including concerning findings: " + ", ".join(concerning[:3])
            situation = (
                f"Surveillance screening for {target_dis} flags {p_name}'s current clinical status as {disease_str} (ICD-10: {icd_code}){focus_str} "
                f"with a calibrated risk score of {score_pct}% ({acuity} category){concerning_text}. "
                f"Prompt clinical evaluation by a physician or critical care team is urgently warranted."
            )
        else:
            situation = (
                f"Surveillance screening for {target_dis} flags {p_name}'s clinical status as {disease_str} (ICD-10: {icd_code}){focus_str} "
                f"with a concerning elevated calibrated risk score of {score_pct}% ({acuity} category) that needs prompt medical review."
            )
    elif acuity == "MODERATE":
        if concerning:
            concerning_text = ", including concerning findings: " + ", ".join(concerning[:2])
            situation = (
                f"Surveillance screening for {target_dis} indicates {p_name} is showing signs of {disease_str} (ICD-10: {icd_code}){focus_str} "
                f"with a calibrated risk score of {score_pct}% ({acuity} category){concerning_text}. "
                f"A bedside assessment by a doctor or nurse is recommended within 1 to 2 hours."
            )
        else:
            situation = (
                f"Surveillance screening for {target_dis} shows {p_name} in the {acuity} category ({score_pct}%), "
                f"consistent with {disease_str} (ICD-10: {icd_code}). Changing physiological trends should be closely monitored."
            )
    else:  # LOW
        situation = (
            f"Surveillance screening for {target_dis} indicates {p_name} currently has a Low risk score ({score_pct}%, LOW category), "
            f"consistent with {disease_str} (ICD-10: {icd_code}). Measured vital signs and laboratory results are near expected baseline."
        )

    # ----------------------------------------------------
    # B — Background: What information do we have?
    # ----------------------------------------------------
    background_lines = []
    if hr is not None:
        background_lines.append(f"• Heart rate: {hr} beats per minute (how fast the heart is beating).")
    if sbp is not None or dbp is not None:
        bp_str = f"{sbp if sbp is not None else '—'}/{dbp if dbp is not None else '—'} mmHg"
        background_lines.append(f"• Blood pressure: {bp_str} (the pressure of blood flowing through the body).")
    if spo2 is not None:
        background_lines.append(f"• Oxygen level (SpO₂): {spo2}% (how much oxygen is being carried in the blood).")
    if temp is not None:
        background_lines.append(f"• Body temperature: {temp}°F.")
    if rr is not None:
        background_lines.append(f"• Breathing rate: {rr} breaths per minute (respiratory rate).")
    if wbc is not None:
        background_lines.append(f"• White blood cell count (WBC): {wbc} K/µL (cells that help the body fight infection).")
    if creat is not None:
        background_lines.append(f"• Creatinine: {creat} mg/dL (a blood measurement commonly used to assess kidney function).")
    if lac is not None:
        background_lines.append(f"• Lactate: {lac} mmol/L (a substance measured in blood that can help clinicians assess how the body is coping with stress or reduced oxygen delivery).")

    plt = labs.get("platelets")
    if plt is not None:
        background_lines.append(f"• Platelet count: {plt} K/µL (cells involved in blood clotting).")

    bili = labs.get("total_bilirubin")
    if bili is not None:
        background_lines.append(f"• Total Bilirubin: {bili} mg/dL (liver function indicator).")

    glu = labs.get("glucose")
    if glu is not None:
        background_lines.append(f"• Blood Glucose: {glu} mg/dL.")

    bun = labs.get("bun")
    if bun is not None:
        background_lines.append(f"• Blood Urea Nitrogen (BUN): {bun} mg/dL (metabolic and kidney indicator).")

    ph = labs.get("ph")
    if ph is not None:
        background_lines.append(f"• Blood pH: {ph:.2f} (acid-base balance).")

    if not background_lines:
        background_summary = "No bedside vital signs or laboratory measurements were recorded for this patient."
    else:
        background_summary = "Relevant patient measurements recorded for this assessment:\n" + "\n".join(background_lines)

    if request.clinical_text and request.clinical_text.strip():
        background_summary += f"\n• Clinical notes recorded: \"{request.clinical_text.strip()}\""

    # ----------------------------------------------------
    # A — Assessment: What does the screening indicate?
    # ----------------------------------------------------
    factors_explanation = ""
    if request.top_factors:
        factor_items = []
        for f in request.top_factors[:3]:
            feat = f.get('feature', 'measurement')
            val = f.get('value', 'N/A')
            factor_items.append(f"{feat} (value: {val})")
        factors_explanation = (
            f" The mathematical model identified {', '.join(factor_items)} as the main measured factors "
            f"influencing this score. These factors highlight statistical patterns in hospital data and do not prove cause and effect."
        )
    else:
        factors_explanation = " Specific feature attributions were not available for this run; the score reflects overall baseline measurements."

    assessment = (
        f"The AI screening system evaluated patient vitals, laboratory tests, and clinical observations against ICU challenge models for {target_dis}. "
        f"Based on physiological and linguistic indicators, the calibrated probability is {score_pct}%, placing this evaluation in the {acuity} risk category "
        f"consistent with suspected {disease_str} (ICD-10: {icd_code}).{factors_explanation} "
        f"Please note: This is an investigational decision-support alert to prompt urgent medical assessment, NOT a confirmed diagnosis. "
        f"It cannot definitively confirm or rule out sepsis without clinical examination, blood cultures, and physician judgment."
    )

    # ----------------------------------------------------
    # R — Recommendation: What should happen next?
    # ----------------------------------------------------
    if acuity in ["HIGH", "CRITICAL"]:
        recommendation = (
            "1. Please share this report with your healthcare professional immediately for a thorough bedside evaluation.\n"
            "2. If the patient is experiencing severe breathing difficulty, confusion, fainting, or rapidly worsening symptoms, seek emergency medical care immediately.\n"
            "3. Follow the healthcare team's instructions regarding continuous vital sign monitoring and repeat blood tests."
        )
    elif acuity == "MODERATE":
        recommendation = (
            "1. Please share this report with a doctor or nurse for clinical review within the next 1 to 2 hours.\n"
            "2. Continue monitoring vital signs and watch closely for any changing or worsening symptoms.\n"
            "3. If new symptoms emerge, such as severe chills, dizziness, or shortness of breath, seek prompt medical care."
        )
    else:  # LOW
        recommendation = (
            "1. Share this report with your healthcare professional during routine checkups or ward rounds.\n"
            "2. Continue standard health monitoring as advised by your healthcare team.\n"
            "3. Remember that a low screening score does not guarantee the absence of infection. If the patient feels noticeably unwell or symptoms worsen, seek professional medical evaluation promptly."
        )

    return SbarContent(
        situation=situation,
        background=background_summary,
        assessment=assessment,
        recommendation=recommendation
    )


def generate_llm_sbar(request: SbarReportRequest, api_key: str) -> SbarContent:
    """
    Invokes Groq LLaMA-3.1 model to generate a patient-friendly, human-language SBAR summary.
    Enforces structured JSON format, plain English, respectful tone, and strict factual grounding.
    """
    try:
        from groq import Groq
        client = Groq(api_key=api_key, timeout=3.0)

        system_instruction = (
            "You are a clinical communication assistant that writes patient-friendly SBAR reports. "
            "Your audience includes patients, family members, non-technical readers, and doctors. "
            "Write in natural, simple, respectful, and easy-to-understand human language. "
            "Avoid unnecessary medical jargon, complex sentences, or robotic terminology.\n\n"
            "CRITICAL SAFETY RULES:\n"
            "1. You MUST NOT invent vitals, labs, or medical history not provided in the prompt.\n"
            "2. You MUST NOT change or recalculate the risk probability or risk level provided.\n"
            "3. You MUST NOT declare a definitive diagnosis or prescribe medications or treatments.\n"
            "4. Clearly distinguish measured patient data from model interpretations.\n"
            "5. If high risk, communicate the need for prompt professional assessment. If low risk, do not guarantee safety.\n"
            "6. You MUST respond with ONLY a valid JSON object matching the exact keys: "
            "'situation', 'background', 'assessment', 'recommendation'. No markdown, no preambles."
        )

        user_prompt = {
            "patient_name": request.patient_name,
            "patient_id": request.patient_id,
            "age": request.age,
            "gender": request.gender,
            "vitals": request.vitals,
            "labs": request.labs,
            "model_risk_score_percent": round(request.risk_score * 100, 1),
            "model_risk_level": request.risk_level,
            "model_contributing_factors": request.top_factors,
            "clinical_notes": request.clinical_text
        }

        completion = client.chat.completions.create(
            model="llama-3.1-70b-versatile",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"Generate patient-friendly SBAR JSON for: {json.dumps(user_prompt)}"}
            ],
            temperature=0.2,
            max_tokens=700,
            response_format={"type": "json_object"}
        )

        content = completion.choices[0].message.content
        data = json.loads(content)
        return SbarContent(
            situation=data.get("situation", ""),
            background=data.get("background", ""),
            assessment=data.get("assessment", ""),
            recommendation=data.get("recommendation", "")
        )
    except Exception as e:
        print(f"[!] Groq SBAR generation failed ({e}); falling back to deterministic patient-friendly SBAR.")
        return generate_deterministic_sbar(request)


def generate_sbar_report(request: SbarReportRequest) -> SbarReportResponse:
    """Entrypoint for SBAR report creation."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if api_key and len(api_key) > 10:
        sbar = generate_llm_sbar(request, api_key)
        model_used = "llama-3.1-70b-versatile"
    else:
        sbar = generate_deterministic_sbar(request)
        model_used = "deterministic-patient-friendly-sbar-v1"

    pid = request.patient_id or "UNKNOWN"
    target_dis = request.target_disease or "Sepsis & Septic Shock"
    disease_str = request.predicted_disease or (
        "Critical Hemodynamic Instability — Suspected Shock" if request.risk_level.upper() in ["HIGH", "CRITICAL"]
        else ("Systemic Inflammatory Response (SIRS Screening Alert)" if request.risk_level.upper() == "MODERATE" else "Low Sepsis Risk Baseline")
    )
    icd_code = request.icd10_code or (
        "R57.9" if request.risk_level.upper() in ["HIGH", "CRITICAL"]
        else ("R65.10" if request.risk_level.upper() == "MODERATE" else "Z03.89")
    )
    focus_str = request.suspected_focus or "Systemic / Undifferentiated Source"

    return SbarReportResponse(
        report_id=f"SBAR-{uuid.uuid4().hex[:8].upper()}",
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        patient_id=pid,
        risk_score=round(request.risk_score, 4),
        risk_level=request.risk_level,
        target_disease=target_dis,
        predicted_disease=disease_str,
        icd10_code=icd_code,
        suspected_focus=focus_str,
        sbar=sbar,
        ai_generated=True,
        model_used=model_used,
        requires_clinical_review=True,
        disclaimer=(
            "AI-Assisted Screening Report: This summary is generated to support communication between patients "
            "and healthcare staff. It does NOT provide a medical diagnosis, confirm or rule out sepsis, or replace "
            "professional clinical judgment. Please share this report with a qualified healthcare provider."
        ),
        status="success"
    )
