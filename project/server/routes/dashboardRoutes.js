// Dashboard Routes — Clinician ICU dashboard
const express = require('express');
const router = express.Router();
const {
  getPatients,
  getPatientDetail,
  getStats,
  runClinicianPrediction,
  runClinicianMultimodalPrediction,
  generateClinicianSbarReport,
  getModelsStatus,
} = require('../controllers/dashboardController');
const { auth, requireRole, optionalAuth } = require('../middleware/auth');

router.get('/patients', auth, requireRole('doctor'), getPatients);
router.get('/patients/:id', auth, requireRole('doctor'), getPatientDetail);
router.get('/stats', auth, requireRole('doctor'), getStats);

// Interactive AI endpoints for Clinicians & Live Demonstration
router.post('/predict', optionalAuth, runClinicianPrediction);
router.post('/predict/multimodal', optionalAuth, runClinicianMultimodalPrediction);
router.post('/reports/generate', optionalAuth, generateClinicianSbarReport);
router.get('/models/status', optionalAuth, getModelsStatus);

module.exports = router;
