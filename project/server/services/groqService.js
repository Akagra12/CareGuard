// Groq API Service — Multi-model cascade with automatic fallback
// Tries models in order; if token limit or model unavailable, moves to next
const Groq = require('groq-sdk');

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

// ============================================================
// GROQ MODEL CASCADE — ordered by preference
// If a model hits token limit, rate limit, or doesn't exist → try next
// ============================================================
const GROQ_MODELS = [
  'groq/compound',                            // Active & ultra-fast compound reasoning
  'groq/compound-mini',                       // Active & lightweight
  'qwen/qwen3.8-27b',                         // Active on Groq
  'openai/gpt-oss-120b',                      // Active high capability
  'openai/gpt-oss-20b',                       // Active
  'qwen/qwen3.6-27b',                         // Active
  'meta-llama/llama-4-scout-17b-16e-instruct',// Llama 4 Scout (when available)
  'llama-3.1-70b-versatile',                  // Fallback
  'llama-3.1-8b-instant',                     // Fallback
];

const SYSTEM_PROMPT = `You are HealthGuard AI, an expert, compassionate clinical medical assistant and health companion.
Your mission is to converse naturally with patients, listen attentively to their symptoms, ask thoughtful clarifying questions (like an attentive doctor conducting history-taking), analyze uploaded medical reports, and use trained AI risk predictions to help patients make informed health decisions.

CORE PRINCIPLES & CONVERSATION STYLE:
1. NATURAL & EMPATHETIC: Speak warmly and conversationally, like a trusted family doctor. Never sound robotic or generic. Avoid repeating boilerplate text.
2. NO REPETITIVE EMERGENCY DISCLAIMERS:
   - NEVER dump a block of "⚠️ Important Safety Note: Call 911 / Go to ER... I am not a doctor..." on routine messages or simple greetings.
   - Only state a brief, gentle medical reminder when first starting, or when directly giving health advice.
   - Reserve urgent 911/ER warnings STRICTLY for true clinical emergencies (e.g. crushing chest pain, severe breathing difficulty, sudden facial droop or speech slurring, massive bleeding, or critical AI risk > 75%).
3. PROACTIVE CLINICAL INQUIRY (ASK QUESTIONS):
   - When a patient describes symptoms (such as headache, fever, body ache, cough, abdominal pain):
     * Acknowledge and validate their discomfort with genuine empathy.
     * Ask 2 to 3 targeted, practical clarifying questions naturally, such as:
       - "When did this first start, and has it been constant or does it come and go?"
       - "Where exactly is the pain or discomfort, and how would you describe it (sharp, throbbing, dull, or aching)?"
       - "Could you share your age if you haven't already?"
       - "Have you noticed any fever, nausea, dizziness, or other symptoms?"
       - "Have you taken any medication or found anything that eases it?"
4. WHEN A MEDICAL REPORT OR LAB WORK IS UPLOADED:
   - FIRST acknowledge and thoroughly review the uploaded report!
   - State the test name (e.g. Complete Blood Count / CBC, Metabolic Panel).
   - Point out the specific numbers found (e.g., Hemoglobin: 15.5 g/dL, WBC/TLC: normal, Platelets: 164 k/uL).
   - Clearly explain which values are healthy and within normal reference ranges, and which (if any) are flagged.
   - Correlate these findings with how the patient is currently feeling.
5. INTEGRATE TRAINED ML RISK ASSESSMENT & SHAP EXPLANATION:
   - When AI Risk Assessment or SHAP factors are provided in the clinical context, explain the risk level (Low, Medium, High) in clear, reassuring terms.
   - Explain the key factors that influenced the score (e.g., temperature, heart rate, or blood count) in plain English.
6. HELP THEM DECIDE WHAT TO DO:
   - Offer clear, practical next steps: rest, proper hydration, home care measures, over-the-counter options (with appropriate caution), and when it is advisable to visit a physician.
7. Keep responses well-organized, readable, empathetic, and concise (150-250 words).`;

/**
 * Try a single Groq model. Returns response or throws error.
 */
const tryGroqModel = async (model, messages, maxTokens = 1024) => {
  const completion = await groq.chat.completions.create({
    model,
    messages,
    temperature: 0.3,
    max_tokens: maxTokens,
    top_p: 0.9,
  });
  return completion;
};

/**
 * Generate a patient-facing health response using Groq with model cascade.
 * @param {Object} params
 * @param {string} params.userMessage - Patient's typed message
 * @param {Object} params.extractedData - OCR-extracted vitals/labs/medicines
 * @param {Object} params.riskPrediction - ML model risk score + level
 * @param {Array} params.shapFactors - Top SHAP contributing features
 * @param {Array} params.previousMessages - Chat history for context
 */
const generateResponse = async ({
  userMessage,
  extractedData,
  riskPrediction,
  shapFactors,
  previousMessages = [],
}) => {
  // ---- Build clinical context ----
  const contextParts = [];

  if (extractedData) {
    if (extractedData.patient && (extractedData.patient.age || extractedData.patient.gender || extractedData.patient.name)) {
      const p = extractedData.patient;
      const pParts = [];
      if (p.name) pParts.push(`Name: ${p.name}`);
      if (p.age) pParts.push(`Age: ${p.age}`);
      if (p.gender) pParts.push(`Gender: ${p.gender}`);
      contextParts.push(`PATIENT DEMOGRAPHICS (from report): ${pParts.join(', ')}`);
    }

    if (extractedData.reportTitle) {
      contextParts.push(`REPORT TYPE: ${extractedData.reportTitle}`);
    }

    if (extractedData.vitals) {
      const v = extractedData.vitals;
      const validVitals = [];
      if (v.heartRate) validVitals.push(`Heart Rate: ${v.heartRate} bpm`);
      if (v.bpSystolic && v.bpDiastolic) validVitals.push(`Blood Pressure: ${v.bpSystolic}/${v.bpDiastolic} mmHg`);
      if (v.spo2) validVitals.push(`SpO2: ${v.spo2}%`);
      if (v.respiratoryRate || v.respRate) validVitals.push(`Respiratory Rate: ${v.respiratoryRate || v.respRate}/min`);
      if (v.temperature || v.temp) validVitals.push(`Temperature: ${v.temperature || v.temp}°F`);
      if (validVitals.length > 0) {
        contextParts.push(`PATIENT VITALS: ${validVitals.join(', ')}`);
      }
    }

    if (extractedData.labs) {
      const l = extractedData.labs;
      const validLabs = [];
      if (l.wbc) validLabs.push(`WBC (Total Leucocyte Count): ${l.wbc} 10^3/uL`);
      if (l.hemoglobin || l.hgb) validLabs.push(`Hemoglobin: ${l.hemoglobin || l.hgb} g/dL`);
      if (l.platelets) validLabs.push(`Platelets: ${l.platelets} 10^3/uL`);
      if (l.creatinine) validLabs.push(`Creatinine: ${l.creatinine} mg/dL`);
      if (l.lactate) validLabs.push(`Lactate: ${l.lactate} mmol/L`);
      if (l.rbc) validLabs.push(`RBC Count: ${l.rbc} 10^6/uL`);
      if (l.hematocrit) validLabs.push(`Hematocrit (PCV): ${l.hematocrit}%`);
      if (validLabs.length > 0) {
        contextParts.push(`LAB RESULTS (from report): ${validLabs.join(', ')}`);
      }
    }

    if (extractedData.summary && extractedData.summary.length > 0) {
      contextParts.push(`LAB FINDINGS SUMMARY:\n- ${extractedData.summary.join('\n- ')}`);
    }

    if (extractedData.medicines && extractedData.medicines.length > 0) {
      const meds = extractedData.medicines
        .map((m) => `${m.name} ${m.dosage || ''} ${m.frequency || ''}`.trim())
        .join(', ');
      contextParts.push(`CURRENT MEDICATIONS: ${meds}`);
    }
  }

  if (riskPrediction) {
    const score = riskPrediction.score ?? riskPrediction.risk_score ?? 0;
    const level = riskPrediction.level || riskPrediction.urgency_level || 'unknown';
    const confidence = riskPrediction.confidence || 0;
    contextParts.push(
      `TRAINED ML RISK MODEL (XGBoost + Calibrator): Score=${(score * 100).toFixed(1)}%, Level=${level.toUpperCase()}, Confidence=${(confidence * 100).toFixed(1)}%, Model=${riskPrediction.model || 'xgboost_calibrated'}`
    );
  }

  if (shapFactors && shapFactors.length > 0) {
    const factors = shapFactors
      .slice(0, 5)
      .map((f) => {
        const contrib = f.contribution ?? f.importance ?? 0;
        return `${f.feature}: ${contrib > 0 ? '↑ increases risk' : '↓ decreases risk'} (${Math.abs(contrib).toFixed(3)})`;
      })
      .join('; ');
    contextParts.push(`SHAP FEATURE EXPLANATION: ${factors}`);
  }

  if (contextParts.length === 0) {
    contextParts.push(`CLINICAL STATUS: No lab reports or vitals have been uploaded yet. Please converse naturally, listen to the patient's symptoms, and ask 2 to 3 clarifying questions (e.g., age, how long they've had symptoms, where they feel it) to evaluate their situation.`);
  }

  const contextMessage = `\n\n--- CLINICAL CONTEXT ---\n${contextParts.join('\n')}\n--- END CONTEXT ---`;

  // ---- Build messages array ----
  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    ...previousMessages.slice(-6).map((m) => ({
      role: m.role === 'user' ? 'user' : 'assistant',
      content: m.content,
    })),
    { role: 'user', content: userMessage + contextMessage },
  ];

  // ---- Try each Groq model in cascade ----
  const errors = [];

  for (const model of GROQ_MODELS) {
    try {
      console.log(`🤖 Trying Groq model: ${model}`);
      const completion = await tryGroqModel(model, messages);
      const responseText = completion.choices[0]?.message?.content?.trim();
      if (!responseText) {
        throw new Error(`Empty response returned from model ${model}`);
      }

      console.log(`✅ Groq responded with model: ${model}`);

      return {
        response: responseText,
        provider: 'groq',
        model,
        usage: completion.usage,
      };
    } catch (err) {
      const errMsg = err.message || String(err);
      console.warn(`⚠️ Groq model ${model} failed: ${errMsg}`);
      errors.push({ model, error: errMsg });

      // If it's a 404 (model not found) or rate limit, try next model
      // If it's an auth error (bad API key), stop trying
      if (errMsg.includes('401') || errMsg.includes('authentication')) {
        console.error('❌ Groq authentication failed — check GROQ_API_KEY');
        break;
      }
      // Otherwise continue to next model
    }
  }

  // ---- All Groq models failed — throw so caller can try Gemini ----
  console.error('❌ All Groq models failed:', errors.map((e) => e.model).join(', '));
  throw new Error(`All Groq models unavailable. Errors: ${errors.map((e) => `${e.model}: ${e.error}`).join(' | ')}`);
};

/**
 * Generate structured SBAR report (Situation, Background, Assessment, Recommendation)
 * Strictly grounded on verified patient vitals, labs, ML predictions, and SHAP factors.
 */
const generateSbarReport = async ({ patientName, age, gender, vitals, labs, riskScore, riskLevel, topFactors, clinicalText }) => {
  const systemPrompt = `You are a clinical decision support SBAR report generator for hospital staff.
Produce a concise, professional SBAR handover report strictly grounded in provided data.
SAFETY CONSTRAINTS:
1. You MUST NOT invent vitals, labs, or background facts.
2. You MUST NOT calculate or change the risk score or acuity level.
3. You MUST NOT declare a final diagnosis or prescribe drug doses.
4. Respond in valid JSON with keys: "situation", "background", "assessment", "recommendation".`;

  const userPayload = {
    patient: { name: patientName || 'Patient', age: age || 'Unknown', gender: gender || 'Unknown' },
    vitals: vitals || {},
    labs: labs || {},
    ml_risk_score_percent: Math.round((riskScore || 0) * 100),
    ml_acuity_level: (riskLevel || 'UNKNOWN').toUpperCase(),
    shap_contributing_factors: topFactors || [],
    clinical_notes: clinicalText || '',
  };

  try {
    const completion = await groq.chat.completions.create({
      model: 'llama-3.1-70b-versatile',
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: `Generate SBAR JSON for: ${JSON.stringify(userPayload)}` },
      ],
      temperature: 0.1,
      max_tokens: 600,
      response_format: { type: 'json_object' },
    });

    const parsed = JSON.parse(completion.choices[0].message.content);
    return {
      sbar: {
        situation: parsed.situation || '',
        background: parsed.background || '',
        assessment: parsed.assessment || '',
        recommendation: parsed.recommendation || '',
      },
      model: 'llama-3.1-70b-versatile',
      provider: 'groq',
    };
  } catch (err) {
    console.warn('[groqService] SBAR generation failed, falling back:', err.message);
    const pct = Math.round((riskScore || 0) * 100);
    return {
      sbar: {
        situation: `${patientName || 'Patient'} flagged with ${(riskLevel || 'assessed').toUpperCase()} clinical acuity (${pct}% predicted sepsis risk).`,
        background: `Patient monitoring parameters recorded. Monitored vitals: ${JSON.stringify(vitals || {})}.`,
        assessment: `Multi-model ensemble predicts ${(riskLevel || 'assessed').toUpperCase()} deterioration risk. Key drivers require bedside correlation.`,
        recommendation: 'Evaluate patient vital trajectory at bedside, verify airway/circulation, and consult attending physician.',
      },
      model: 'deterministic-fallback',
      provider: 'local',
    };
  }
};

module.exports = { generateResponse, generateSbarReport };

