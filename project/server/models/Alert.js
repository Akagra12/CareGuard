const mongoose = require('mongoose');

const alertSchema = new mongoose.Schema({
  patientId: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Patient',
    required: true,
    index: true,
  },
  consultationId: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Consultation',
  },
  severity: {
    type: String,
    enum: ['yellow', 'red', 'critical'],
    required: true,
  },
  message: {
    type: String,
    required: true,
  },
  riskScore: Number,
  topFactors: [{
    feature: String,
    contribution: Number,
  }],
  acknowledged: {
    type: Boolean,
    default: false,
  },
  acknowledgedBy: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Patient', // doctor reference
  },
  acknowledgedAt: Date,
  escalated: {
    type: Boolean,
    default: false,
  },
  escalatedAt: Date,
  resolution: {
    type: String,
    enum: ['pending', 'acknowledged', 'resolved', 'false_alarm'],
    default: 'pending',
  },
  resolutionNotes: String,
}, {
  timestamps: true,
});

module.exports = mongoose.model('Alert', alertSchema);
