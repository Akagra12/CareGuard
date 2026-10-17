// Report Parser Service — Uses Groq LLM to intelligently extract structured clinical data from OCR text
const Groq = require('groq-sdk');

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

/**
 * Parse raw OCR text into structured clinical vitals, labs, demographics, and clinical summary
 * @param {string} rawText - OCR extracted text from medical report
 * @returns {Object} Structured data with vitals, labs, patient, and summary
 */
const parseMedicalReport = async (rawText) => {
  if (!rawText || rawText.trim().length < 20) {
    return {
      patient: {},
      vitals: {},
      labs: {},
      medicines: [],
      summary: [],
    };
  }

  const prompt = `You are an expert clinical medical parser. Carefully analyze this OCR text from a patient's medical laboratory or diagnostic report.
Extract all numerical measurements, vital signs, laboratory tests, and patient details.

CRITICAL PARSING RULES:
1. "TLC" or "Total Leucocyte Count" = wbc
2. "HB" or "Haemoglobin" = hemoglobin
3. "Platelet Count" = platelets
4. "PCV" or "Hematocrit" = hematocrit
5. Extract patient age (numeric) and gender ("male" or "female") if mentioned.
6. Extract vital signs (blood pressure, heart rate, temperature, SpO2, respiratory rate) if present.
7. Under "summary", list 3 to 6 bullet points of the main findings and clearly state whether each value is Normal, High, or Low based on the standard reference intervals.

Return ONLY a valid JSON object with the following schema:
{
  "patient": {
    "name": string or null,
    "age": number or null,
    "gender": "male" | "female" | null
  },
  "vitals": {
    "heartRate": number or null,
    "bpSystolic": number or null,
    "bpDiastolic": number or null,
    "spo2": number or null,
    "respiratoryRate": number or null,
    "temperature": number or null
  },
  "labs": {
    "wbc": number or null,
    "hemoglobin": number or null,
    "platelets": number or null,
    "creatinine": number or null,
    "lactate": number or null,
    "bun": number or null,
    "glucose": number or null,
    "rbc": number or null,
    "hematocrit": number or null
  },
  "medicines": [
    { "name": string, "dosage": string, "frequency": string }
  ],
  "reportTitle": string (e.g. "Complete Blood Count (CBC)"),
  "summary": [
    string (e.g. "Hemoglobin: 15.5 g/dL (Normal: 13.0-17.0)")
  ]
}`;

  const modelsToTry = [
    'groq/compound',
    'groq/compound-mini',
    'qwen/qwen3.8-27b',
    'openai/gpt-oss-120b',
  ];

  for (const model of modelsToTry) {
    try {
      const completion = await groq.chat.completions.create({
        model,
        messages: [
          { role: 'system', content: prompt },
          { role: 'user', content: rawText }
        ],
        temperature: 0.1,
        response_format: { type: 'json_object' },
      });

      const content = completion.choices[0]?.message?.content?.trim();
      if (content) {
        const parsed = JSON.parse(content);
        return parsed;
      }
    } catch (err) {
      console.warn(`[WARN] reportParserService model ${model} failed:`, err.message);
    }
  }

  // If LLM parsing fails, return empty structure
  return {
    patient: {},
    vitals: {},
    labs: {},
    medicines: [],
    summary: [],
  };
};

module.exports = { parseMedicalReport };
