const mongoose = require('mongoose');

const auditLogSchema = new mongoose.Schema({
  event: {
    type: String,
    required: true,
    enum: [
      'user_registered',
      'user_login',
      'report_uploaded',
      'prediction_made',
      'alert_created',
      'alert_acknowledged',
      'alert_escalated',
      'consultation_started',
      'consultation_resolved',
      'llm_response_generated',
      'sbar_report_generated',
      'follow_up_scheduled',
    ],
  },
  patientId: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Patient',
  },
  consultationId: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Consultation',
  },
  performedBy: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'Patient',
  },
  details: {
    type: mongoose.Schema.Types.Mixed,  // flexible JSON snapshot
  },
  ipAddress: String,
}, {
  timestamps: true,
});

// Index for efficient querying
auditLogSchema.index({ event: 1, createdAt: -1 });
auditLogSchema.index({ patientId: 1, createdAt: -1 });

module.exports = mongoose.model('AuditLog', auditLogSchema);
