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
import json
import time
import uuid
from typing import Dict, Any, Optional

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
    if acuity in ["HIGH", "CRITICAL"]:
        if concerning:
            concerning_text = ", including " + ", ".join(concerning[:3])
            situation = (
                f"Some of {p_name}'s current readings are concerning{concerning_text}. "
                f"The screening model has flagged a possible elevated risk ({score_pct}% risk score, {acuity} category) "
                f"that needs prompt attention from a doctor or healthcare professional."
            )
        else:
            situation = (
                f"The screening model has flagged a possible elevated risk ({score_pct}% risk score, {acuity} category) "
                f"for {p_name}. This indicates physiological stress that needs prompt attention from a doctor or healthcare professional."
            )
    elif acuity == "MODERATE":
        if concerning:
            concerning_text = ", including " + ", ".join(concerning[:2])
            situation = (
                f"{p_name} is showing some mild to moderate changes in current readings{concerning_text}. "
                f"The screening model has placed this assessment in the Moderate risk category ({score_pct}% risk score), "
                f"which warrants review by healthcare staff."
            )
        else:
            situation = (
                f"{p_name}'s current screening falls in the Moderate risk category ({score_pct}% risk score). "
                f"These readings should be reviewed by healthcare staff to check for changing trends."
            )
    else:  # LOW
        situation = (
            f"{p_name}'s current recorded vital signs and lab results are largely within expected ranges. "
            f"The screening model has placed this assessment in the Low risk category ({score_pct}% risk score)."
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
        f"The screening system has identified findings associated with a calibrated risk probability of {score_pct}%, "
        f"placing this evaluation in the {acuity} risk category.{factors_explanation} "
        f"Please note: This is an AI-assisted warning for further medical assessment, NOT a confirmed diagnosis. "
        f"This tool cannot definitively confirm or rule out sepsis or any other condition."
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
        client = Groq(api_key=api_key)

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

    return SbarReportResponse(
        report_id=f"SBAR-{uuid.uuid4().hex[:8].upper()}",
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        patient_id=pid,
        risk_score=round(request.risk_score, 4),
        risk_level=request.risk_level,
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
