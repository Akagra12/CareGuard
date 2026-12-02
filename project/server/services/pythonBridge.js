// Python AI Microservice Bridge — Connects Node.js backend to FastAPI
const axios = require('axios');
const path = require('path');

const AI_SERVICE_URL = process.env.AI_SERVICE_URL || 'http://localhost:8000';

/**
 * Send uploaded report to Python service for OCR + data extraction
 * @param {string} filePath - Path to the uploaded file
 * @returns {Object} Extracted vitals, labs, medicines
 */
const analyzeReport = async (filePath) => {
  try {
    const absolutePath = path.resolve(filePath);
    const response = await axios.post(`${AI_SERVICE_URL}/analyze/report`, {
      file_path: absolutePath,
    }, {
      timeout: 30000, // 30s timeout for OCR
    });
    return response.data;
  } catch (error) {
    console.error('Python Bridge - analyzeReport error:', error.message);
    return {
      vitals: {},
      labs: {},
      medicines: [],
      raw_text: '',
      status: 'extraction_failed',
    };
  }
};

/**
 * Run ML risk prediction on patient structured data (4-model ensemble)
 * @param {Object} patientData - Vitals + labs + demographics
 * @returns {Object} risk_score, level, confidence, model, top_factors
 */
const predictRisk = async (patientData) => {
  try {
    // Try primary /predict endpoint, fall back to /predict/risk
    let response;
    try {
      response = await axios.post(`${AI_SERVICE_URL}/predict`, patientData, {
        timeout: 45000,
      });
    } catch (e) {
      response = await axios.post(`${AI_SERVICE_URL}/predict/risk`, patientData, {
        timeout: 45000,
      });
    }
    return response.data;
  } catch (error) {
    console.error('Python Bridge - predictRisk error:', error.message);
    return {
      score: 0.5,
      level: 'moderate',
      confidence: 0.0,
      target_disease: 'Sepsis & Septic Shock',
      predicted_disease: 'Systemic Inflammatory Response Syndrome (SIRS) / Early Suspected Infection',
      icd10_code: 'R65.10',
      disease_stage: 'Developing Sepsis / SIRS',
      suspected_focus: 'Systemic / Undifferentiated Source',
      safety_alert: {
        level: 'WARNING',
        title: 'SERVICE FALLBACK SAFETY WARNING',
        triggered_indicators: ['AI Microservice connection unavailable'],
        rationale: 'Primary model inference unreachable. Defaulting to clinical fallback safety threshold.',
        escalation_advice: 'Perform prompt clinical assessment and check server connection.',
      },
      model: 'fallback',
      top_factors: [],
      warnings: ['AI Microservice connection failed. Using fallback safety estimate.'],
      status: 'prediction_failed',
    };
  }
};

/**
 * Run Multimodal Cross-Attention Prediction (Tabular + Clinical Text)
 * @param {Object} multimodalData - Vitals + labs + demographics + clinical_text
 * @returns {Object} Multimodal risk prediction with modality masks and token attributions
 */
const predictMultimodal = async (multimodalData) => {
  try {
    const response = await axios.post(`${AI_SERVICE_URL}/predict/multimodal`, multimodalData, {
      timeout: 45000,
    });
    return response.data;
  } catch (error) {
    console.error('Python Bridge - predictMultimodal error:', error.message);
    // Graceful fallback to standard tabular predict if multimodal fails
    return await predictRisk(multimodalData);
  }
};

/**
 * Generate structured SBAR clinical report from verified patient facts and predictions
 * @param {Object} reportData - Patient vitals, labs, risk score, factors, clinical notes
 * @returns {Object} SBAR report object with Situation, Background, Assessment, Recommendation
 */
const generateSbarReport = async (reportData) => {
  try {
    const response = await axios.post(`${AI_SERVICE_URL}/reports/generate`, reportData, {
      timeout: 20000,
    });
    return response.data;
  } catch (error) {
    console.error('Python Bridge - generateSbarReport error:', error.message);
    return {
      report_id: `SBAR-ERR-${Date.now()}`,
      timestamp: new Date().toISOString(),
      patient_id: reportData.patient_id || 'UNKNOWN',
      risk_score: reportData.risk_score || 0.0,
      risk_level: reportData.risk_level || 'UNKNOWN',
      sbar: {
        situation: `Patient flagged with ${reportData.risk_level || 'assessed'} risk acuity (${Math.round((reportData.risk_score || 0) * 100)}%).`,
        background: 'Automated SBAR generation encountered network timeout. Verified bedside vitals and laboratory results require manual clinician review.',
        assessment: 'Risk score calculated from monitored physiological parameters. Exercise clinical oversight.',
        recommendation: 'Evaluate patient vital trends at bedside and consult attending physician as needed.'
      },
      ai_generated: true,
      model_used: 'fallback-emergency-sbar',
      requires_clinical_review: true,
      status: 'fallback'
    };
  }
};

/**
 * Get SHAP explanation for the prediction
 * @param {Object} patientData - Same data sent to predictRisk
 * @returns {Object} SHAP values and token attributions
 */
const getShapExplanation = async (patientData) => {
  try {
    const response = await axios.post(`${AI_SERVICE_URL}/explain/shap`, patientData, {
      timeout: 15000,
    });
    return response.data;
  } catch (error) {
    console.error('Python Bridge - getShapExplanation error:', error.message);
    return {
      explanations: [],
      status: 'explanation_failed',
    };
  }
};

/**
 * Diagnostic status of loaded models and modalities
 */
const getModelsStatus = async () => {
  try {
    const response = await axios.get(`${AI_SERVICE_URL}/models/status`, { timeout: 5000 });
    return response.data;
  } catch (error) {
    return { status: 'unavailable', error: error.message };
  }
};

/**
 * Health check for the Python service
 */
const healthCheck = async () => {
  try {
    const response = await axios.get(`${AI_SERVICE_URL}/health`, { timeout: 5000 });
    return response.data;
  } catch (error) {
    return { status: 'unavailable', error: error.message };
  }
};

module.exports = {
  analyzeReport,
  predictRisk,
  predictMultimodal,
  generateSbarReport,
  getShapExplanation,
  getModelsStatus,
  healthCheck,
};
