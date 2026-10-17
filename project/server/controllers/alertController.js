// Alert Controller — Alert management for clinicians with live Socket.IO update broadcast
const Alert = require('../models/Alert');
const AuditLog = require('../models/AuditLog');

// GET /api/alerts
const getAlerts = async (req, res) => {
  try {
    const { severity, acknowledged, limit = 50 } = req.query;

    const filter = {};
    if (severity) filter.severity = severity;
    if (acknowledged !== undefined) filter.acknowledged = acknowledged === 'true';

    const alerts = await Alert.find(filter)
      .populate('patientId', 'name email age gender')
      .sort({ createdAt: -1 })
      .limit(parseInt(limit));

    res.json(alerts);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// PUT /api/alerts/:id/acknowledge
const acknowledgeAlert = async (req, res) => {
  try {
    const { resolutionNotes, resolution } = req.body;

    const alert = await Alert.findById(req.params.id).populate('patientId', 'name age gender');
    if (!alert) {
      return res.status(404).json({ error: 'Alert not found' });
    }

    alert.acknowledged = true;
    alert.acknowledgedBy = req.user._id;
    alert.acknowledgedAt = new Date();
    alert.resolution = resolution || 'acknowledged';
    alert.resolutionNotes = resolutionNotes || '';

    await alert.save();

    // Audit log
    await AuditLog.create({
      event: 'alert_acknowledged',
      patientId: alert.patientId?._id || alert.patientId,
      consultationId: alert.consultationId,
      performedBy: req.user._id,
      details: { alertId: alert._id, resolution: alert.resolution },
    });

    // Real-time broadcast of acknowledgment to all connected clinician dashboards
    const io = req.app.get('io');
    if (io) {
      io.emit('alert_updated', alert);
      io.to('icu_ward').emit('alert_updated', alert);
    }

    res.json({ message: 'Alert acknowledged successfully', alert });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// GET /api/alerts/audit
const getAuditLogs = async (req, res) => {
  try {
    const { event, limit = 100 } = req.query;

    const filter = {};
    if (event) filter.event = event;

    const logs = await AuditLog.find(filter)
      .populate('patientId', 'name email')
      .sort({ createdAt: -1 })
      .limit(parseInt(limit));

    res.json(logs);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

module.exports = { getAlerts, acknowledgeAlert, getAuditLogs };
