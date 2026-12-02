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
  getAssessmentHistory,
} = require('../controllers/dashboardController');
const { auth, requireRole, optionalAuth } = require('../middleware/auth');

router.get('/patients', optionalAuth, getPatients);
router.get('/patients/:id', optionalAuth, getPatientDetail);
router.get('/history', optionalAuth, getAssessmentHistory);
router.get('/stats', optionalAuth, getStats);

// Interactive AI endpoints for Clinicians & Live Demonstration
router.post('/predict', optionalAuth, runClinicianPrediction);
router.post('/predict/multimodal', optionalAuth, runClinicianMultimodalPrediction);
router.post('/reports/generate', optionalAuth, generateClinicianSbarReport);
router.get('/models/status', optionalAuth, getModelsStatus);

module.exports = router;
