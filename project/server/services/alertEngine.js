// Alert Engine — Threshold logic, escalation, alert fatigue prevention, and real-time Socket.IO dispatch
const Alert = require('../models/Alert');
const AuditLog = require('../models/AuditLog');
const Patient = require('../models/Patient');

// Risk thresholds configurable via environment (prototype thresholds: Low < 15%, Moderate 15-35%, High >= 35%)
const THRESHOLDS = {
  LOW: parseFloat(process.env.ALERT_THRESHOLD_LOW || '0.15'),
  HIGH: parseFloat(process.env.ALERT_THRESHOLD_HIGH || '0.35'),
  CRITICAL: parseFloat(process.env.ALERT_THRESHOLD_CRITICAL || '0.70'),
};

// Escalation timeout (15 minutes in ms)
const ESCALATION_TIMEOUT_MS = 15 * 60 * 1000;

let _io = null;

const setSocketIO = (io) => {
  _io = io;
};

/**
 * Evaluate risk and create alert if needed
 * @param {Object} params
 * @param {string} params.patientId
 * @param {string} params.consultationId
 * @param {number} params.riskScore
 * @param {Array} params.shapFactors
 * @returns {Object|null} Created alert or null
 */
const evaluateAndAlert = async ({ patientId, consultationId, riskScore, shapFactors, bed }) => {
  // No alert for low risk
  if (riskScore < THRESHOLDS.LOW) {
    return null;
  }

  // Fetch patient details for enriched notifications
  const patient = await Patient.findById(patientId).select('name age gender');
  const patientName = patient ? patient.name : 'Unknown Patient';
  const patientBed = bed || 'ICU-Bed-1';

  // Determine severity and message
  let severity;
  let message;

  if (riskScore >= THRESHOLDS.CRITICAL) {
    severity = 'critical';
    message = `🚨 CRITICAL ACUITY: ${patientName} (${patientBed}) risk score ${(riskScore * 100).toFixed(1)}% — Immediate bedside resuscitation / assessment needed`;
  } else if (riskScore >= THRESHOLDS.HIGH) {
    severity = 'red';
    message = `⚠️ HIGH RISK: ${patientName} (${patientBed}) risk score ${(riskScore * 100).toFixed(1)}% — Rapid clinician review recommended`;
  } else {
    severity = 'yellow';
    message = `🟡 MODERATE RISK: ${patientName} (${patientBed}) risk score ${(riskScore * 100).toFixed(1)}% — Increased vital sign monitoring recommended`;
  }

  // Alert fatigue & deduplication prevention:
  // Check if identical active unacknowledged alert was generated within the last 15 minutes
  const recentAlert = await Alert.findOne({
    patientId,
    severity,
    acknowledged: false,
    createdAt: { $gte: new Date(Date.now() - 15 * 60 * 1000) },
  });

  if (recentAlert) {
    console.log(`[AlertEngine] Duplicate alert suppressed (fatigue prevention) for patient ${patientId}`);
    // Update score on the recent alert rather than creating clutter
    recentAlert.riskScore = riskScore;
    if (shapFactors && shapFactors.length > 0) {
      recentAlert.topFactors = shapFactors.slice(0, 5).map(f => ({
        feature: f.feature,
        contribution: f.contribution,
      }));
    }
    await recentAlert.save();
    return recentAlert;
  }

  // Create new alert
  const alert = await Alert.create({
    patientId,
    consultationId,
    severity,
    message,
    riskScore,
    topFactors: shapFactors ? shapFactors.slice(0, 5).map(f => ({
      feature: f.feature,
      contribution: f.contribution,
    })) : [],
  });

  // Log to audit
  await AuditLog.create({
    event: 'alert_created',
    patientId,
    consultationId,
    details: { severity, riskScore, alertId: alert._id },
  });

  // Real-time Socket.IO dispatch
  if (_io) {
    const alertPayload = {
      _id: alert._id,
      patientId: {
        _id: patientId,
        name: patientName,
        age: patient?.age,
        gender: patient?.gender,
      },
      consultationId,
      severity,
      message,
      riskScore,
      topFactors: alert.topFactors,
      acknowledged: false,
      createdAt: alert.createdAt,
      bed: patientBed,
    };
    _io.emit('new_alert', alertPayload);
    _io.to('icu_ward').emit('new_alert', alertPayload);
    console.log(`📢 Dispatched real-time alert via Socket.IO: [${severity.toUpperCase()}] ${patientName}`);
  }

  // Schedule escalation check for critical / red alerts
  if (severity === 'critical' || severity === 'red') {
    scheduleEscalation(alert._id);
  }

  return alert;
};

/**
 * Schedule alert escalation if not acknowledged in time
 */
const scheduleEscalation = (alertId) => {
  const timer = setTimeout(async () => {
    try {
      const alert = await Alert.findById(alertId).populate('patientId', 'name');
      if (alert && !alert.acknowledged) {
        alert.severity = 'critical';
        alert.message = `[ESCALATED] ` + alert.message;
        alert.escalated = true;
        alert.escalatedAt = new Date();
        await alert.save();

        await AuditLog.create({
          event: 'alert_escalated',
          patientId: alert.patientId?._id || alert.patientId,
          consultationId: alert.consultationId,
          details: { alertId: alert._id, reason: 'Not acknowledged within timeout' },
        });

        console.log(`🚨 ESCALATED: Alert ${alertId} not acknowledged in ${ESCALATION_TIMEOUT_MS / 60000} minutes`);

        if (_io) {
          _io.emit('alert_escalated', {
            alertId: alert._id,
            patientName: alert.patientId?.name || 'Patient',
            severity: alert.severity,
            escalatedAt: alert.escalatedAt,
          });
        }
      }
    } catch (error) {
      console.error('Escalation check failed:', error.message);
    }
  }, ESCALATION_TIMEOUT_MS);

  if (timer && timer.unref) {
    timer.unref();
  }
};

module.exports = { evaluateAndAlert, setSocketIO, THRESHOLDS };
