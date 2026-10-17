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

// POST /api/dashboard/predict (Clinician runs ad-hoc 4-model ensemble prediction)
const runClinicianPrediction = async (req, res) => {
  try {
    const { patientId, vitals, labs, age, gender } = req.body;
    const isValidPid = patientId && mongoose.Types.ObjectId.isValid(patientId);

    const patient = isValidPid ? await Patient.findById(patientId) : null;
    const targetAge = age || patient?.age || 50;
    const targetGender = gender !== undefined ? gender : (patient?.gender === 'female' ? 0 : 1);

    const predResult = await pythonBridge.predictRisk({
      vitals: vitals || {},
      labs: labs || {},
      age: targetAge,
      gender: targetGender,
    });

    // Save as consultation if valid patientId exists
    let consultation = null;
    if (isValidPid) {
      consultation = await Consultation.create({
        patientId,
        messages: [{ role: 'user', content: 'Bedside vital surveillance screening event.' }],
        extractedData: { vitals: vitals || {}, labs: labs || {}, medicines: [] },
        riskPrediction: {
          score: predResult.score,
          level: predResult.level,
          confidence: predResult.confidence,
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
          patientId,
          consultationId: consultation._id,
          riskScore: predResult.score,
          shapFactors: consultation.shapExplanation,
          bed: patient?.bed || 'ICU-Bed-1',
        });
      }
    }

    res.json({
      prediction: predResult,
      consultationId: consultation?._id,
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
    const isValidPid = patientId && mongoose.Types.ObjectId.isValid(patientId);

    const patient = isValidPid ? await Patient.findById(patientId) : null;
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
    if (isValidPid) {
      try {
        consultation = await Consultation.create({
          patientId,
          messages: [
            { role: 'user', content: `Multimodal evaluation note: ${clinical_text || 'Observation update'}` }
          ],
          extractedData: { vitals: vitals || {}, labs: labs || {}, medicines: [] },
          riskPrediction: {
            score: predResult.score,
            level: predResult.level,
            confidence: predResult.confidence,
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
            patientId,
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
      status: 'success',
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// POST /api/dashboard/reports/generate (Generate SBAR clinical report)
const generateClinicianSbarReport = async (req, res) => {
  try {
    const { patientId, consultationId, vitals, labs, riskScore, riskLevel, topFactors, clinicalText, age, gender } = req.body;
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

module.exports = {
  getPatients,
  getPatientDetail,
  getStats,
  runClinicianPrediction,
  runClinicianMultimodalPrediction,
  generateClinicianSbarReport,
  getModelsStatus,
};
