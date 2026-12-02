// Dashboard Controller — Clinician ICU dashboard data and interactive AI inference
const mongoose = require('mongoose');
const Patient = require('../models/Patient');
const Consultation = require('../models/Consultation');
const Alert = require('../models/Alert');
const AuditLog = require('../models/AuditLog');
const pythonBridge = require('../services/pythonBridge');
const { evaluateAndAlert } = require('../services/alertEngine');

// GET /api/dashboard/patients
const getPatients = async (req, res) => {
  try {
    const { search = '', sort = 'risk', page = 1, limit = 50 } = req.query;

    const query = { role: 'patient' };
    if (search.trim()) {
      query.$or = [
        { name: { $regex: search.trim(), $options: 'i' } },
        { email: { $regex: search.trim(), $options: 'i' } },
      ];
    }

    const patients = await Patient.find(query)
      .select('name email age gender bed phone createdAt')
      .lean();

    // Attach latest risk data and active alerts to each patient
    const patientsWithRisk = await Promise.all(
      patients.map(async (patient) => {
        const latestConsultation = await Consultation.findOne({ patientId: patient._id })
          .sort({ createdAt: -1 })
          .select('riskPrediction status createdAt shapExplanation extractedData messages sbarReport');

        const activeAlerts = await Alert.countDocuments({
          patientId: patient._id,
          acknowledged: false,
        });

        return {
          ...patient,
          bed: patient.bed || `ICU-Bed-${String(patient._id).slice(-2)}`,
          latestRisk: latestConsultation?.riskPrediction || null,
          consultationStatus: latestConsultation?.status || 'none',
          lastActivity: latestConsultation?.createdAt || patient.createdAt,
          activeAlerts,
          topFactors: latestConsultation?.shapExplanation?.slice(0, 3) || [],
          latestVitals: latestConsultation?.extractedData?.vitals || null,
        };
      })
    );

    // Sort
    if (sort === 'risk') {
      patientsWithRisk.sort((a, b) => {
        const scoreA = a.latestRisk?.score || 0;
        const scoreB = b.latestRisk?.score || 0;
        return scoreB - scoreA;
      });
    } else if (sort === 'name') {
      patientsWithRisk.sort((a, b) => a.name.localeCompare(b.name));
    } else {
      patientsWithRisk.sort((a, b) => new Date(b.lastActivity) - new Date(a.lastActivity));
    }

    // Pagination
    const startIndex = (parseInt(page) - 1) * parseInt(limit);
    const paginated = patientsWithRisk.slice(startIndex, startIndex + parseInt(limit));

    res.json({
      total: patientsWithRisk.length,
      page: parseInt(page),
      pages: Math.ceil(patientsWithRisk.length / parseInt(limit)),
      patients: paginated,
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// GET /api/dashboard/patients/:id
const getPatientDetail = async (req, res) => {
  try {
    const patient = await Patient.findById(req.params.id).select('-password');
    if (!patient) {
      return res.status(404).json({ error: 'Patient not found' });
    }

    // Ownership check: If requester is a patient, they can only view their own record
    if (req.user && req.user.role === 'patient' && String(req.user._id) !== String(patient._id)) {
      return res.status(403).json({ error: 'Access denied. You can only view your own patient assessments.' });
    }

    const consultations = await Consultation.find({ patientId: patient._id })
      .sort({ createdAt: -1 })
      .limit(15);

    const alerts = await Alert.find({ patientId: patient._id })
      .sort({ createdAt: -1 })
      .limit(30);

    res.json({ patient, consultations, alerts });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// GET /api/dashboard/stats
const getStats = async (req, res) => {
  try {
    const totalPatients = await Patient.countDocuments({ role: 'patient' });
    const totalConsultations = await Consultation.countDocuments();
    const activeAlerts = await Alert.countDocuments({ acknowledged: false });
    const criticalAlerts = await Alert.countDocuments({ severity: 'critical', acknowledged: false });

    // Count high risk from active consultations
    const highRiskCount = await Consultation.countDocuments({
      'riskPrediction.level': { $in: ['high', 'critical'] },
      status: 'active',
    });

    const todayStart = new Date();
    todayStart.setHours(0, 0, 0, 0);
    const todayConsultations = await Consultation.countDocuments({
      createdAt: { $gte: todayStart },
    });

    res.json({
      totalPatients,
      totalConsultations,
      todayConsultations,
      activeAlerts,
      criticalAlerts,
      highRiskPatients: highRiskCount,
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// Helper: Resolve existing Patient or auto-provision for custom patientId
const resolveOrCreatePatient = async (patientId, age, gender) => {
  if (!patientId) return null;
  const cleanId = String(patientId).trim();
  if (!cleanId) return null;

  // 1. Try by ObjectId if valid
  if (mongoose.Types.ObjectId.isValid(cleanId)) {
    const existing = await Patient.findById(cleanId);
    if (existing) return existing;
  }

  // 2. Try by pseudoEmail or Name
  const pseudoEmail = `${cleanId.toLowerCase().replace(/[^a-z0-9]/g, '') || 'anon'}@careguard.internal`;
  let patient = await Patient.findOne({
    $or: [{ email: pseudoEmail }, { name: `Patient ${cleanId}` }]
  });

  if (!patient) {
    try {
      patient = await Patient.create({
        name: `Patient ${cleanId}`,
        email: pseudoEmail,
        password: 'careguard_internal_hash_placeholder',
        age: age || 50,
        gender: (gender === 0 || gender === 'female') ? 'female' : 'male',
        role: 'patient',
        bed: `ICU-Bed-${cleanId.replace(/[^0-9]/g, '').slice(-2) || '01'}`,
      });
    } catch (err) {
      patient = await Patient.findOne({ email: pseudoEmail });
    }
  }
  return patient;
};

// POST /api/dashboard/predict (Clinician runs ad-hoc 4-model ensemble prediction)
const runClinicianPrediction = async (req, res) => {
  try {
    const { patientId, vitals, labs, age, gender } = req.body;
    const patient = await resolveOrCreatePatient(patientId, age, gender);
    const targetAge = age || patient?.age || 50;
    const targetGender = gender !== undefined ? gender : (patient?.gender === 'female' ? 0 : 1);

    const predResult = await pythonBridge.predictRisk({
      vitals: vitals || {},
      labs: labs || {},
      age: targetAge,
      gender: targetGender,
    });

    // Save as consultation
    let consultation = null;
    if (patient) {
      try {
        consultation = await Consultation.create({
          patientId: patient._id,
          customPatientId: String(patientId || patient._id),
          messages: [{ role: 'user', content: 'Bedside vital surveillance screening event.' }],
          extractedData: { vitals: vitals || {}, labs: labs || {}, medicines: [] },
          riskPrediction: {
            score: predResult.score,
            level: predResult.level,
            confidence: predResult.confidence,
            target_disease: predResult.target_disease || 'Sepsis & Septic Shock',
            predicted_disease: predResult.predicted_disease || 'Developing Sepsis / SIRS',
            icd10_code: predResult.icd10_code || 'R65.10',
            disease_stage: predResult.disease_stage || 'Developing Sepsis / SIRS',
            suspected_focus: predResult.suspected_focus || 'Systemic / Undifferentiated Source',
            abnormal_indicators: predResult.abnormal_indicators || [],
            clinical_interpretation: predResult.clinical_interpretation || '',
            disease_classification: predResult.disease_classification || null,
            safety_alert: predResult.safety_alert || null,
            physiological_safety_status: predResult.physiological_safety_status || predResult.safety_alert?.level || 'NORMAL',
            clinical_escalation: predResult.clinical_escalation || 'ROUTINE',
            clinical_text_is_synthetic: predResult.clinical_text_is_synthetic || false,
            model: predResult.model,
          },
          shapExplanation: (predResult.top_factors || []).map(f => ({
            feature: f.feature,
            value: f.value,
            contribution: f.contribution,
          })),
          status: 'active',
        });

        // Check alert thresholds
        if (predResult.score >= 0.15) {
          await evaluateAndAlert({
            patientId: patient._id,
            consultationId: consultation._id,
            riskScore: predResult.score,
            shapFactors: consultation.shapExplanation,
            bed: patient?.bed || 'ICU-Bed-1',
          });
        }
      } catch (dbErr) {
        console.warn('MongoDB consultation save notice (non-fatal):', dbErr.message);
      }
    }

    res.json({
      prediction: predResult,
      consultationId: consultation?._id,
      patientId: patient?._id,
      status: 'success',
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// POST /api/dashboard/predict/multimodal (Clinician runs multimodal FT-Transformer + ClinicalBERT)
const runClinicianMultimodalPrediction = async (req, res) => {
  try {
    const { patientId, vitals, labs, age, gender, clinical_text } = req.body;
    const patient = await resolveOrCreatePatient(patientId, age, gender);
    const targetAge = age || patient?.age || 50;
    const targetGender = gender !== undefined ? gender : (patient?.gender === 'female' ? 0 : 1);

    const predResult = await pythonBridge.predictMultimodal({
      vitals: vitals || {},
      labs: labs || {},
      age: targetAge,
      gender: targetGender,
      clinical_text: clinical_text || '',
    });

    let consultation = null;
    if (patient) {
      try {
        consultation = await Consultation.create({
          patientId: patient._id,
          customPatientId: String(patientId || patient._id),
          messages: [
            { role: 'user', content: `Multimodal evaluation note: ${clinical_text || 'Observation update'}` }
          ],
          extractedData: { vitals: vitals || {}, labs: labs || {}, medicines: [] },
          riskPrediction: {
            score: predResult.score,
            level: predResult.level,
            confidence: predResult.confidence,
            target_disease: predResult.target_disease || 'Sepsis & Septic Shock',
            predicted_disease: predResult.predicted_disease || 'Developing Sepsis / SIRS',
            icd10_code: predResult.icd10_code || 'R65.10',
            disease_stage: predResult.disease_stage || 'Developing Sepsis / SIRS',
            suspected_focus: predResult.suspected_focus || 'Systemic / Undifferentiated Source',
            abnormal_indicators: predResult.abnormal_indicators || [],
            clinical_interpretation: predResult.clinical_interpretation || '',
            disease_classification: predResult.disease_classification || null,
            safety_alert: predResult.safety_alert || null,
            physiological_safety_status: predResult.physiological_safety_status || predResult.safety_alert?.level || 'NORMAL',
            clinical_escalation: predResult.clinical_escalation || 'ROUTINE',
            clinical_text_is_synthetic: predResult.clinical_text_is_synthetic || false,
            model: predResult.model,
          },
          shapExplanation: (predResult.top_factors || []).map(f => ({
            feature: f.feature,
            value: f.value,
            contribution: f.contribution,
          })),
          status: 'active',
        });

        if (predResult.score >= 0.15) {
          await evaluateAndAlert({
            patientId: patient._id,
            consultationId: consultation._id,
            riskScore: predResult.score,
            shapFactors: consultation.shapExplanation,
            bed: patient?.bed || 'ICU-Bed-1',
          });
        }
      } catch (dbErr) {
        console.warn('MongoDB consultation save skipped (non-fatal):', dbErr.message);
      }
    }

    res.json({
      prediction: predResult,
      consultationId: consultation?._id,
      patientId: patient?._id,
      status: 'success',
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// POST /api/dashboard/reports/generate (Generate SBAR clinical report)
const generateClinicianSbarReport = async (req, res) => {
  try {
    const { patientId, consultationId, vitals, labs, riskScore, riskLevel, topFactors, clinicalText, age, gender, targetDisease, predictedDisease, icd10Code, suspectedFocus } = req.body;
    const isValidPid = patientId && mongoose.Types.ObjectId.isValid(patientId);
    const isValidCid = consultationId && mongoose.Types.ObjectId.isValid(consultationId);

    const patient = isValidPid ? await Patient.findById(patientId) : null;
    const reportPayload = {
      patient_id: patientId ? String(patientId) : 'ANONYMOUS',
      patient_name: patient ? patient.name : (patientId ? `Patient ${patientId}` : 'Monitored Patient'),
      age: age || patient?.age || 50,
      gender: gender || (patient?.gender === 'female' ? 'female' : 'male'),
      vitals: vitals || {},
      labs: labs || {},
      risk_score: riskScore !== undefined ? riskScore : 0.45,
      risk_level: riskLevel || 'HIGH',
      top_factors: topFactors || [],
      clinical_text: clinicalText || '',
      target_disease: targetDisease || 'Sepsis & Septic Shock',
      predicted_disease: predictedDisease,
      icd10_code: icd10Code,
      suspected_focus: suspectedFocus,
    };

    const sbarResponse = await pythonBridge.generateSbarReport(reportPayload);

    // If consultation exists, link the report
    if (isValidCid) {
      const consultation = await Consultation.findById(consultationId);
      if (consultation) {
        consultation.sbarReport = sbarResponse.sbar;
        await consultation.save();
      }
    }

    try {
      await AuditLog.create({
        event: 'sbar_report_generated',
        patientId: isValidPid ? patientId : undefined,
        consultationId: isValidCid ? consultationId : undefined,
        performedBy: req.user?._id || undefined,
        details: { reportId: sbarResponse.report_id, riskScore },
      });
    } catch (auditErr) {
      console.warn('AuditLog save error (non-fatal):', auditErr.message);
    }

    res.json(sbarResponse);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// GET /api/dashboard/models/status
const getModelsStatus = async (req, res) => {
  try {
    const status = await pythonBridge.getModelsStatus();
    res.json(status);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// GET /api/dashboard/history (List recent patient risk assessments with full prediction details)
const getAssessmentHistory = async (req, res) => {
  try {
    const { search = '', level = 'all', limit = 50 } = req.query;

    let query = {};
    if (level && level !== 'all') {
      query['riskPrediction.level'] = level;
    }

    let consultations = await Consultation.find(query)
      .sort({ createdAt: -1 })
      .limit(parseInt(limit))
      .populate('patientId', 'name email age gender bed phone')
      .lean();

    if (search.trim()) {
      const q = search.trim().toLowerCase();
      consultations = consultations.filter((c) => {
        const pName = (c.patientId?.name || '').toLowerCase();
        const customId = (c.customPatientId || '').toLowerCase();
        const disease = (c.riskPrediction?.predicted_disease || '').toLowerCase();
        const icd = (c.riskPrediction?.icd10_code || '').toLowerCase();
        return pName.includes(q) || customId.includes(q) || disease.includes(q) || icd.includes(q);
      });
    }

    res.json({
      total: consultations.length,
      consultations,
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

module.exports = {
  getPatients,
  getPatientDetail,
  getStats,
  runClinicianPrediction,
  runClinicianMultimodalPrediction,
  generateClinicianSbarReport,
  getModelsStatus,
  getAssessmentHistory,
};
