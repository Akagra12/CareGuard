const mongoose = require('mongoose');

const messageSchema = new mongoose.Schema({
  role: {
    type: String,
    enum: ['user', 'ai'],
    required: true,
  },
  content: {
    type: String,
    required: true,
  },
  timestamp: {
    type: Date,
    default: Date.now,
  },
});

const uploadedFileSchema = new mongoose.Schema({
  originalName: String,
  filename: String,
  filePath: String,
  fileType: {
    type: String,
    enum: ['report', 'prescription', 'image', 'other'],
    default: 'report',
  },
  uploadedAt: {
    type: Date,
    default: Date.now,
  },
});

const consultationSchema = new mongoose.Schema({
  patientId: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Patient',
    required: true,
    index: true,
  },
  customPatientId: {
    type: String,
    trim: true,
    index: true,
  },
  messages: [messageSchema],
  uploadedFiles: [uploadedFileSchema],

  // Data extracted from uploaded reports via OCR
  extractedData: {
    vitals: {
      heartRate: Number,
      bpSystolic: Number,
      bpDiastolic: Number,
      map: Number,
      spo2: Number,
      respiratoryRate: Number,
      temperature: Number,
    },
    labs: {
      wbc: Number,
      creatinine: Number,
      lactate: Number,
      hemoglobin: Number,
      platelets: Number,
      bun: Number,
      glucose: Number,
      total_bilirubin: Number,
      pao2: Number,
      fio2: Number,
      ph: Number,
      bicarbonate: Number,
      hematocrit: Number,
      urine_output: Number,
    },
    medicines: [{
      name: String,
      dosage: String,
      frequency: String,
    }],
  },

  // ML Model prediction
  riskPrediction: {
    score: {
      type: Number,
      min: 0,
      max: 1,
    },
    level: {
      type: String,
      enum: ['low', 'medium', 'moderate', 'high', 'critical'],
    },
    confidence: {
      type: Number,
      min: 0,
      max: 1,
    },
    target_disease: {
      type: String,
      default: 'Sepsis & Septic Shock',
    },
    predicted_disease: String,
    icd10_code: String,
    disease_stage: String,
    suspected_focus: String,
    abnormal_indicators: [String],
    clinical_interpretation: String,
    disease_classification: {
      target_disease: String,
      predicted_disease: String,
      icd10_code: String,
      disease_stage: String,
      suspected_focus: String,
      clinical_syndrome: String,
      criteria_met: [String],
      differential_diagnoses: [{
        condition: String,
        icd10: String,
        likelihood: String,
        probability: Number,
        rationale: String,
        is_rule_based: Boolean,
        clinical_status: String,
        missing_confirmatory_data: [String],
      }],
    },
    safety_alert: {
      level: {
        type: String,
        enum: ['CRITICAL', 'WARNING', 'NORMAL'],
        default: 'NORMAL',
      },
      title: String,
      triggered_indicators: [String],
      rationale: String,
      escalation_advice: String,
    },
    clinical_text_is_synthetic: Boolean,
    model: {
      type: String,
      default: 'ensemble_xgb_lgb_rf_ft',
    },
  },

  // SBAR Clinical Handover Report
  sbarReport: {
    situation: String,
    background: String,
    assessment: String,
    recommendation: String,
    generatedAt: { type: Date, default: Date.now },
  },

  // SHAP explanation
  shapExplanation: [{
    feature: String,
    value: Number,
    contribution: Number,  // positive = increases risk, negative = decreases risk
  }],

  // LLM response
  llmResponse: String,
  llmProvider: {
    type: String,
    enum: ['groq', 'gemini'],
  },

  // Consultation status
  status: {
    type: String,
    enum: ['active', 'resolved', 'escalated', 'follow_up'],
    default: 'active',
  },

  // Treatment cycle tracking
  treatmentCycle: {
    isComplete: { type: Boolean, default: false },
    startDate: Date,
    expectedEndDate: Date,
    followUpDate: Date,
    followUpNotes: String,
  },
}, {
  timestamps: true,
});

module.exports = mongoose.model('Consultation', consultationSchema);
