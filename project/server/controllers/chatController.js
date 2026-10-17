const Consultation = require('../models/Consultation');
const AuditLog = require('../models/AuditLog');
const pythonBridge = require('../services/pythonBridge');
const groqService = require('../services/groqService');
const geminiService = require('../services/geminiService');
const reportParser = require('../services/reportParserService');
const { evaluateAndAlert } = require('../services/alertEngine');

const cleanValues = (obj) => {
  if (!obj) return {};
  const cleaned = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v !== null && v !== undefined && !Number.isNaN(v)) {
      cleaned[k] = v;
    }
  }
  return cleaned;
};

/**
 * POST /api/chat/message
 * Patient sends a message (with optional consultationId for follow-up)
 * Full pipeline: OCR → ML Risk → SHAP → LLM Response → Alert Check
 */
const sendMessage = async (req, res) => {
  try {
    const { message, consultationId, context } = req.body;
    const patientId = req.user._id;

    // Find existing consultation or create new one
    let consultation;
    if (consultationId) {
      consultation = await Consultation.findOne({ _id: consultationId, patientId });
      if (!consultation) {
        return res.status(404).json({ error: 'Consultation not found' });
      }
    } else {
      consultation = await Consultation.create({
        patientId,
        messages: [],
        status: 'active',
      });

      await AuditLog.create({
        event: 'consultation_started',
        patientId,
        consultationId: consultation._id,
      });
    }

    // Merge any vitals passed in client context
    if (context && context.vitals && Object.keys(context.vitals).length > 0) {
      consultation.extractedData = consultation.extractedData || { vitals: {}, labs: {}, medicines: [] };
      consultation.extractedData.vitals = { ...consultation.extractedData.vitals, ...context.vitals };
    }

    // Add user message
    consultation.messages.push({ role: 'user', content: message });

    // Step 1: If we have extracted vitals or labs, run ML prediction (XGBoost + Calibrator + SHAP)
    let riskPrediction = consultation.riskPrediction;
    let shapExplanation = consultation.shapExplanation;

    const hasClinicalData = consultation.extractedData && (
      (consultation.extractedData.vitals && Object.keys(consultation.extractedData.vitals).length > 0) ||
      (consultation.extractedData.labs && Object.keys(consultation.extractedData.labs).length > 0)
    );

    if (hasClinicalData && (!riskPrediction || !riskPrediction.score)) {
      const patientAge = consultation.extractedData.patient?.age || req.user.age || 50;
      const patientGender = consultation.extractedData.patient?.gender === 'female' ? 0 : (req.user.gender === 'female' ? 0 : 1);
      const cleanVitals = cleanValues(consultation.extractedData.vitals);
      const cleanLabs = cleanValues(consultation.extractedData.labs);

      try {
        const predictionResult = await pythonBridge.predictRisk({
          vitals: cleanVitals,
          labs: cleanLabs,
          age: patientAge,
          gender: patientGender,
        });

        riskPrediction = {
          score: predictionResult.score,
          level: predictionResult.level,
          confidence: predictionResult.confidence,
          model: predictionResult.model,
        };
        consultation.riskPrediction = riskPrediction;

        // Get SHAP explanation
        const shapResult = await pythonBridge.getShapExplanation({
          vitals: cleanVitals,
          labs: cleanLabs,
          age: patientAge,
          gender: patientGender,
        });

        shapExplanation = shapResult.explanations || [];
        consultation.shapExplanation = shapExplanation;

        await AuditLog.create({
          event: 'prediction_made',
          patientId,
          consultationId: consultation._id,
          details: riskPrediction,
        });
      } catch (err) {
        console.warn('⚠️ ML prediction call failed:', err.message);
      }
    }

    // Step 2: Generate LLM response — Groq cascade → Gemini fallback → hardcoded fallback
    let llmResult = null;

    // Try Groq first (it has its own multi-model cascade internally)
    try {
      llmResult = await groqService.generateResponse({
        userMessage: message,
        extractedData: consultation.extractedData,
        riskPrediction,
        shapFactors: shapExplanation,
        previousMessages: consultation.messages.slice(-10),
      });
      console.log(`✅ LLM response via Groq model: ${llmResult.model}`);
    } catch (groqErr) {
      console.warn('⚠️ All Groq models failed, trying Gemini...', groqErr.message);

      // Fallback to Gemini
      try {
        llmResult = await geminiService.generateResponse({
          userMessage: message,
          extractedData: consultation.extractedData,
          riskPrediction,
          shapFactors: shapExplanation,
          previousMessages: consultation.messages.slice(-10),
        });
        console.log('✅ LLM response via Gemini');
      } catch (geminiErr) {
        console.warn('⚠️ Gemini also failed:', geminiErr.message);

        // Final hardcoded safety fallback — never crash the chat
        const riskNote = riskPrediction
          ? ` Your current AI risk score is ${Math.round((riskPrediction.score ?? 0) * 100)}% (${riskPrediction.level || 'unknown'} risk).`
          : '';
        llmResult = {
          response: `🏥 **HealthGuard AI — Guidance**\n\nThank you for your message. Our AI language model is temporarily unreachable, but I can still share general guidance.${riskNote}\n\n💊 **General Recommendations:**\n- Ensure you stay well-hydrated (8+ glasses of water/day)\n- Get adequate rest and avoid strenuous activity\n- Monitor your symptoms closely every few hours\n- Take all prescribed medications on schedule\n\n⚠️ **Seek immediate care if you experience:**\n- Severe chest pain or difficulty breathing\n- High fever above 39°C (102.2°F)\n- Sudden confusion or loss of consciousness\n- Rapidly worsening symptoms\n\nPlease consult your healthcare provider for personalized medical advice. I am not a replacement for professional medical care.`,
          provider: 'hardcoded_fallback',
          model: 'none',
        };
      }
    }

    // Add AI response
    consultation.messages.push({ role: 'ai', content: llmResult.response });
    consultation.llmResponse = llmResult.response;
    consultation.llmProvider = llmResult.provider;

    // Log LLM response
    await AuditLog.create({
      event: 'llm_response_generated',
      patientId,
      consultationId: consultation._id,
      details: { provider: llmResult.provider, model: llmResult.model },
    });

    // Step 3: Check if alert needs to be created (Moderate >= 15%, High >= 35%)
    if (riskPrediction && (riskPrediction.score ?? riskPrediction.risk_score ?? 0) >= 0.15) {
      await evaluateAndAlert({
        patientId,
        consultationId: consultation._id,
        riskScore: riskPrediction.score ?? riskPrediction.risk_score,
        shapFactors: shapExplanation,
      });
    }

    await consultation.save();

    res.json({
      consultationId: consultation._id,
      aiResponse: llmResult.response,
      reply: llmResult.response,    // alias for frontend compatibility
      riskPrediction,
      shapExplanation: shapExplanation ? shapExplanation.slice(0, 5) : [],
      provider: llmResult.provider,
      model: llmResult.model,
    });

  } catch (error) {
    console.error('Chat Error:', error);
    res.status(500).json({ error: 'Failed to process message', details: error.message });
  }
};

/**
 * POST /api/chat/upload
 * Patient uploads medical report / prescription / medicine photo
 * Files are processed by Python OCR service
 */
const uploadReport = async (req, res) => {
  try {
    const { consultationId } = req.body;
    const patientId = req.user._id;
    const files = req.files;

    if (!files || files.length === 0) {
      return res.status(400).json({ error: 'No files uploaded' });
    }

    // Find or create consultation
    let consultation;
    if (consultationId) {
      consultation = await Consultation.findOne({ _id: consultationId, patientId });
    }
    if (!consultation) {
      consultation = await Consultation.create({
        patientId,
        messages: [],
        status: 'active',
      });
    }

    // Process each uploaded file
    let allExtractedData = { vitals: {}, labs: {}, medicines: [], summary: [], patient: {} };

    for (const file of files) {
      // Store file reference
      consultation.uploadedFiles.push({
        originalName: file.originalname,
        filename: file.filename,
        filePath: file.path,
        fileType: file.mimetype.includes('pdf') ? 'report' : 'image',
      });

      // 1. Send to Python OCR service for extraction
      const extracted = await pythonBridge.analyzeReport(file.path);

      if (extracted.vitals) {
        allExtractedData.vitals = { ...allExtractedData.vitals, ...extracted.vitals };
      }
      if (extracted.labs) {
        allExtractedData.labs = { ...allExtractedData.labs, ...extracted.labs };
      }
      if (extracted.medicines) {
        allExtractedData.medicines.push(...extracted.medicines);
      }

      // 2. If raw OCR text was extracted, run smart clinical report parser
      if (extracted.raw_text && extracted.raw_text.trim().length > 20) {
        try {
          const parsed = await reportParser.parseMedicalReport(extracted.raw_text);
          if (parsed.labs && Object.keys(parsed.labs).length > 0) {
            allExtractedData.labs = { ...allExtractedData.labs, ...parsed.labs };
          }
          if (parsed.vitals && Object.keys(parsed.vitals).length > 0) {
            allExtractedData.vitals = { ...allExtractedData.vitals, ...parsed.vitals };
          }
          if (parsed.medicines && parsed.medicines.length > 0) {
            allExtractedData.medicines.push(...parsed.medicines);
          }
          if (parsed.patient && (parsed.patient.age || parsed.patient.gender || parsed.patient.name)) {
            allExtractedData.patient = { ...allExtractedData.patient, ...parsed.patient };
          }
          if (parsed.summary && parsed.summary.length > 0) {
            allExtractedData.summary = parsed.summary;
          }
          if (parsed.reportTitle) {
            allExtractedData.reportTitle = parsed.reportTitle;
          }
        } catch (parseErr) {
          console.warn('[WARN] reportParser failed:', parseErr.message);
        }
      }
    }

    consultation.extractedData = allExtractedData;

    // 3. Run the 3 trained ML models (XGBoost + Calibrator + SHAP)
    let riskPrediction = null;
    let shapExplanation = [];
    const hasClinicalData =
      (allExtractedData.vitals && Object.keys(allExtractedData.vitals).length > 0) ||
      (allExtractedData.labs && Object.keys(allExtractedData.labs).length > 0);

    if (hasClinicalData) {
      const patientAge = allExtractedData.patient?.age || req.user.age || 50;
      const patientGender = allExtractedData.patient?.gender === 'female' ? 0 : (req.user.gender === 'female' ? 0 : 1);
      const cleanVitals = cleanValues(allExtractedData.vitals);
      const cleanLabs = cleanValues(allExtractedData.labs);

      try {
        const predResult = await pythonBridge.predictRisk({
          vitals: cleanVitals,
          labs: cleanLabs,
          age: patientAge,
          gender: patientGender,
        });

        riskPrediction = predResult;
        consultation.riskPrediction = {
          score: predResult.score,
          level: predResult.level,
          confidence: predResult.confidence,
          model: predResult.model,
        };
        console.log(`✅ ML Risk predicted: ${predResult.level} (${(predResult.score * 100).toFixed(1)}%) via ${predResult.model}`);

        const shapResult = await pythonBridge.getShapExplanation({
          vitals: cleanVitals,
          labs: cleanLabs,
          age: patientAge,
          gender: patientGender,
        });
        shapExplanation = shapResult.explanations || [];
        consultation.shapExplanation = shapExplanation;

        // Trigger alert engine if risk is elevated (Moderate >= 15%, High >= 35%)
        if (riskPrediction && (riskPrediction.score ?? riskPrediction.risk_score ?? 0) >= 0.15) {
          await evaluateAndAlert({
            patientId,
            consultationId: consultation._id,
            riskScore: riskPrediction.score ?? riskPrediction.risk_score,
            shapFactors: shapExplanation,
            bed: req.user?.bed || 'Ward-Bed-1',
          });
        }
      } catch (mlErr) {
        console.warn('⚠️ ML prediction failed:', mlErr.message);
      }
    }

    // 4. Generate intelligent doctor-like response analyzing the uploaded document
    let aiResponse = null;
    const summaryItems = [];
    if (allExtractedData.reportTitle) summaryItems.push(`Report: ${allExtractedData.reportTitle}`);
    if (allExtractedData.patient?.age) summaryItems.push(`Age: ${allExtractedData.patient.age}`);
    if (Object.keys(allExtractedData.labs).length > 0) {
      summaryItems.push(`Key Labs: ` + Object.entries(allExtractedData.labs).filter(([_, v]) => v != null).map(([k, v]) => `${k}=${v}`).join(', '));
    }
    if (Object.keys(allExtractedData.vitals).length > 0) {
      summaryItems.push(`Vitals: ` + Object.entries(allExtractedData.vitals).filter(([_, v]) => v != null).map(([k, v]) => `${k}=${v}`).join(', '));
    }

    const clinicalSummary = summaryItems.join(' | ') || 'Medical Report Uploaded';
    const uploadMessage = `I just uploaded my medical report (${allExtractedData.reportTitle || files[0].originalname}). Extracted details: ${clinicalSummary}. Please analyze my results thoroughly, explain what my numbers mean in plain language, explain what the AI risk score means, and advise me on what I should do next.`;

    try {
      const llmResult = await groqService.generateResponse({
        userMessage: uploadMessage,
        extractedData: allExtractedData,
        riskPrediction,
        shapFactors: shapExplanation,
        previousMessages: consultation.messages.slice(-6),
      });
      aiResponse = llmResult.response;
      consultation.messages.push({ role: 'user', content: `📄 Uploaded report: ${files[0].originalname}` });
      consultation.messages.push({ role: 'ai', content: aiResponse });
    } catch (llmErr) {
      console.warn('⚠️ LLM report analysis failed:', llmErr.message);
      aiResponse = `✅ **Report uploaded and analyzed!**\n\nI reviewed your document and extracted the clinical values.\n\n${riskPrediction ? `Trained AI Risk Assessment: **${Math.round(riskPrediction.score * 100)}%** (${riskPrediction.level.toUpperCase()} risk level).` : ''}\n\nPlease tell me what symptoms you are experiencing so I can help guide your next steps.`;
    }

    // Audit log
    await AuditLog.create({
      event: 'report_uploaded',
      patientId,
      consultationId: consultation._id,
      details: { fileCount: files.length, extractedFields: Object.keys(allExtractedData.vitals) },
    });

    await consultation.save();

    res.json({
      consultationId: consultation._id,
      extractedData: allExtractedData,
      riskPrediction,
      riskAssessment: riskPrediction,
      shapExplanation,
      aiResponse,
      reply: aiResponse,
      filesUploaded: files.length,
      message: 'Reports uploaded and analysed successfully',
    });

  } catch (error) {
    console.error('Upload Error:', error);
    res.status(500).json({ error: 'Failed to process upload', details: error.message });
  }
};

/**
 * GET /api/chat/history
 * Get all consultations for the logged-in patient
 */
const getChatHistory = async (req, res) => {
  try {
    const consultations = await Consultation.find({ patientId: req.user._id })
      .sort({ createdAt: -1 })
      .select('status riskPrediction createdAt messages')
      .limit(20);

    // Return summary of each consultation
    const history = consultations.map(c => ({
      _id: c._id,
      status: c.status,
      riskLevel: c.riskPrediction?.level || 'unknown',
      riskScore: c.riskPrediction?.score,
      messageCount: c.messages.length,
      lastMessage: c.messages.length > 0 ? c.messages[c.messages.length - 1].content.substring(0, 100) : '',
      createdAt: c.createdAt,
    }));

    res.json(history);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

/**
 * GET /api/chat/consultation/:id
 * Get full consultation with messages, extracted data, predictions
 */
const getConsultation = async (req, res) => {
  try {
    const consultation = await Consultation.findOne({
      _id: req.params.id,
      patientId: req.user._id,
    });

    if (!consultation) {
      return res.status(404).json({ error: 'Consultation not found' });
    }

    res.json(consultation);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

/**
 * POST /api/chat/explain
 * Get SHAP explanation for patient vitals/labs
 */
const getExplanation = async (req, res) => {
  try {
    const { vitals, labs } = req.body;
    const shapResult = await pythonBridge.getShapExplanation({
      vitals: vitals || {},
      labs: labs || {},
      age: req.user?.age || 50,
      gender: req.user?.gender === 'female' ? 0 : 1,
    });
    res.json({
      features: shapResult.explanations || [],
      status: 'success',
    });
  } catch (error) {
    console.error('Explanation Error:', error);
    res.status(500).json({ error: 'Failed to generate explanation', details: error.message });
  }
};

module.exports = { sendMessage, uploadReport, getChatHistory, getConsultation, getExplanation };
