// Alert Routes — Alert management for clinicians
const express = require('express');
const router = express.Router();
const { getAlerts, acknowledgeAlert, getAuditLogs } = require('../controllers/alertController');
const { auth, requireRole } = require('../middleware/auth');

router.get('/', auth, requireRole('doctor'), getAlerts);
router.put('/:id/acknowledge', auth, requireRole('doctor'), acknowledgeAlert);
router.get('/audit', auth, requireRole('doctor'), getAuditLogs);

module.exports = router;
