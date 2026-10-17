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
  messages: [messageSchema],
  uploadedFiles: [uploadedFileSchema],

  // Data extracted from uploaded reports via OCR
  extractedData: {
    vitals: {
      heartRate: Number,
      bpSystolic: Number,
      bpDiastolic: Number,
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
      enum: ['low', 'medium', 'high', 'critical'],
    },
    confidence: {
      type: Number,
      min: 0,
      max: 1,
    },
    model: {
      type: String,
      default: 'xgboost',
    },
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
