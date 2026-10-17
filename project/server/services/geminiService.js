// Google Gemini API Service — Deep reasoning + multimodal (PDF analysis)
const { GoogleGenerativeAI } = require('@google/generative-ai');

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

const SYSTEM_PROMPT = `You are HealthGuard AI, a medical assistant that helps patients understand their health reports and symptoms. 

IMPORTANT RULES:
1. You are NOT a replacement for a doctor. Always make this clear.
2. For HIGH RISK situations, ALWAYS recommend seeing a doctor immediately.
3. For LOW/MEDIUM risk, provide practical precautions and expected recovery time.
4. Never diagnose. You provide health guidance based on available data.
5. Be empathetic, clear, and use simple language patients can understand.
6. If treatment cycle is complete and vitals are normal, you can advise that an in-person checkup may not be urgently needed, but recommend a routine follow-up.
7. Always mention when to seek emergency care (red flags).
8. Structure your response with clear sections using emojis for readability.`;

/**
 * Generate a patient-facing health response using Gemini Pro
 * @param {Object} params - Same interface as groqService
 */
const generateResponse = async ({ userMessage, extractedData, riskPrediction, shapFactors, previousMessages = [] }) => {
  try {
    const model = genAI.getGenerativeModel({ model: 'gemini-1.5-flash' });

    // Build context
    let contextParts = [];

    if (extractedData) {
      if (extractedData.vitals) {
        const v = extractedData.vitals;
        contextParts.push(`PATIENT VITALS: HR=${v.heartRate || 'N/A'}, BP=${v.bpSystolic || 'N/A'}/${v.bpDiastolic || 'N/A'}, SpO2=${v.spo2 || 'N/A'}%, RR=${v.respiratoryRate || 'N/A'}, Temp=${v.temperature || 'N/A'}°F`);
      }
      if (extractedData.labs) {
        const l = extractedData.labs;
        contextParts.push(`LAB RESULTS: WBC=${l.wbc || 'N/A'}, Creatinine=${l.creatinine || 'N/A'}, Lactate=${l.lactate || 'N/A'}, Hb=${l.hemoglobin || 'N/A'}, Platelets=${l.platelets || 'N/A'}`);
      }
      if (extractedData.medicines && extractedData.medicines.length > 0) {
        const meds = extractedData.medicines.map(m => `${m.name} ${m.dosage} ${m.frequency}`).join(', ');
        contextParts.push(`CURRENT MEDICATIONS: ${meds}`);
      }
    }

    if (riskPrediction) {
      contextParts.push(`AI RISK ASSESSMENT: Score=${(riskPrediction.score * 100).toFixed(1)}%, Level=${riskPrediction.level?.toUpperCase()}, Confidence=${(riskPrediction.confidence * 100).toFixed(1)}%`);
    }

    if (shapFactors && shapFactors.length > 0) {
      const factors = shapFactors.slice(0, 5).map(f => `${f.feature}: ${f.contribution > 0 ? '↑' : '↓'} (${f.contribution.toFixed(3)})`).join(', ');
      contextParts.push(`TOP RISK FACTORS: ${factors}`);
    }

    const contextMessage = contextParts.length > 0
      ? `\n\n--- CLINICAL CONTEXT ---\n${contextParts.join('\n')}\n--- END CONTEXT ---`
      : '';

    // Build chat history for Gemini
    const history = previousMessages.slice(-6).map(m => ({
      role: m.role === 'user' ? 'user' : 'model',
      parts: [{ text: m.content }],
    }));

    const chat = model.startChat({
      history: [
        { role: 'user', parts: [{ text: 'You are HealthGuard AI. Follow these rules: ' + SYSTEM_PROMPT }] },
        { role: 'model', parts: [{ text: 'Understood. I am HealthGuard AI. I will follow all the medical guidance rules strictly. How can I help?' }] },
        ...history,
      ],
    });

    const result = await chat.sendMessage(userMessage + contextMessage);
    const response = result.response.text();

    return {
      response: response || 'I could not generate a response. Please consult a healthcare professional.',
      provider: 'gemini',
      model: 'gemini-1.5-flash',
    };

  } catch (error) {
    console.error('Gemini API Error:', error.message);
    throw new Error(`Gemini API failed: ${error.message}`);
  }
};

module.exports = { generateResponse };
