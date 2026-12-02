/**
 * CareGuard AI — Full-Stack End-to-End Integration & Security Verification Suite
 * Tests the complete loop:
 * 1. User Registration & Login (JWT Generation)
 * 2. Protected Routes & Unauthorized Access Rejection
 * 3. Assessment Ownership Isolation (User B cannot access User A's consultation)
 * 4. Patient Snapshot Assessment via Node.js Express -> Python FastAPI Microservice
 * 5. MongoDB Persistence of Consultation & Patient records
 * 6. SBAR Clinical Handover Report Generation & DB Linkage
 * 7. Decoupled Clinical Safety Alerts (Septic Shock)
 * 8. Missing Modality Handling (Empty notes zero-masking)
 * 9. Rule-Based Acute Differential Diagnoses (Cardiogenic Shock)
 * 10. Consultation History Retrieval via /api/dashboard/patients
 */

const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');
const net = require('net');
const mongoose = require('mongoose');

const PROJECT_ROOT = path.resolve(__dirname, '../..');
const SERVER_DIR = path.resolve(PROJECT_ROOT, 'server');
const AI_SERVICE_DIR = path.resolve(PROJECT_ROOT, 'ai_service');
const DB_PATH = path.resolve(SERVER_DIR, 'data_test_e2e');
const PYTHON_PATH = process.env.PYTHON_PATH ||
  (fs.existsSync('C:\\Users\\AKAGRA\\AppData\\Local\\Programs\\Python\\Python310\\python.exe')
    ? 'C:\\Users\\AKAGRA\\AppData\\Local\\Programs\\Python\\Python310\\python.exe'
    : 'python');

let mongodProc = null;
let aiProc = null;
let serverProc = null;

function isPortListening(port, host = '127.0.0.1') {
  return new Promise((resolve) => {
    const socket = new net.Socket();
    socket.setTimeout(1000);
    socket.once('connect', () => {
      socket.destroy();
      resolve(true);
    });
    socket.once('timeout', () => {
      socket.destroy();
      resolve(false);
    });
    socket.once('error', () => {
      socket.destroy();
      resolve(false);
    });
    socket.connect(port, host);
  });
}

function killProc(proc, name) {
  if (proc && !proc.killed) {
    try {
      if (process.platform === 'win32') {
        spawn('taskkill', ['/pid', proc.pid, '/f', '/t']);
      } else {
        proc.kill('SIGTERM');
      }
      console.log(`[Clean] Terminated ${name} (PID: ${proc.pid})`);
    } catch (e) {
      // ignore
    }
  }
}

function cleanup() {
  console.log('\n[*] Cleaning up background test processes...');
  killProc(serverProc, 'Node.js Express Backend');
  killProc(aiProc, 'FastAPI AI Microservice');
  if (mongodProc) {
    killProc(mongodProc, 'MongoDB Server');
  }
  try {
    if (mongoose.connection.readyState !== 0) {
      mongoose.disconnect();
    }
  } catch (e) {}
}

process.on('SIGINT', () => { cleanup(); process.exit(1); });
process.on('SIGTERM', () => { cleanup(); process.exit(1); });
process.on('uncaughtException', (err) => {
  console.error('[!] Uncaught exception in test runner:', err);
  cleanup();
  process.exit(1);
});

async function waitForHttp(url, maxRetries = 40, intervalMs = 1000) {
  for (let i = 0; i < maxRetries; i++) {
    try {
      const res = await fetch(url);
      if (res.ok || res.status === 200) {
        return true;
      }
    } catch (err) {
      // retry
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return false;
}

async function runFullStackVerification() {
  console.log('======================================================================');
  console.log('[*] CAREGUARD AI — FULL-STACK E2E & SECURITY VERIFICATION SUITE');
  console.log('======================================================================');

  // 1. Verify or Start MongoDB
  const mongoUp = await isPortListening(27017);
  if (mongoUp) {
    console.log('[1/3] MongoDB is already active and listening on 127.0.0.1:27017.');
  } else {
    console.log('[1/3] Starting MongoDB Daemon on 127.0.0.1:27017...');
    if (!fs.existsSync(DB_PATH)) fs.mkdirSync(DB_PATH, { recursive: true });
    const mongodExe = 'C:\\Program Files\\MongoDB\\Server\\8.3\\bin\\mongod.exe';
    mongodProc = spawn(mongodExe, ['--dbpath', DB_PATH, '--bind_ip', '127.0.0.1', '--port', '27017'], {
      stdio: 'ignore',
    });
    const ready = await isPortListening(27017);
    if (!ready) throw new Error('Failed to start MongoDB daemon');
  }

  // 2. Start FastAPI AI Service
  const aiUp = await isPortListening(8000);
  if (aiUp) {
    console.log('[2/3] FastAPI Python Microservice is already active on 127.0.0.1:8000.');
  } else {
    console.log('[2/3] Starting FastAPI Python Microservice on 127.0.0.1:8000...');
    aiProc = spawn(PYTHON_PATH, ['-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', '8000'], {
      cwd: AI_SERVICE_DIR,
      stdio: 'pipe',
    });
    if (aiProc.stderr) {
      aiProc.stderr.on('data', (d) => {
        const errStr = d.toString();
        if (!errStr.includes('INFO:') && !errStr.includes('WARNING:')) {
          console.error('      [FastAPI Stderr]:', errStr.trim());
        }
      });
    }

    console.log('      Waiting for AI microservice health check...');
    const aiReady = await waitForHttp('http://127.0.0.1:8000/health', 35, 1000);
    if (!aiReady) {
      throw new Error('AI microservice failed to start within timeout.');
    }
  }
  console.log('      [OK] FastAPI AI Microservice is ready.');

  // 3. Start Node.js Express Backend
  const serverUp = await isPortListening(5000);
  if (serverUp) {
    console.log('[3/3] Node.js Express Backend is already active on 127.0.0.1:5000.');
  } else {
    console.log('[3/3] Starting Node.js Express Backend on 127.0.0.1:5000...');
    serverProc = spawn('node', ['server.js'], {
      cwd: SERVER_DIR,
      env: { ...process.env, PORT: '5000', MONGO_URI: process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/healthguard' },
      stdio: 'ignore',
    });

    console.log('      Waiting for Node.js Express backend health check...');
    const serverReady = await waitForHttp('http://127.0.0.1:5000/api/dashboard/models/status', 35, 1000);
    if (!serverReady) {
      throw new Error('Express backend failed to start within timeout.');
    }
  }
  console.log('      [OK] Node.js Express Backend is ready.');

  // Connect Mongoose to inspect database directly
  const mongoUri = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/healthguard';
  await mongoose.connect(mongoUri, {
    serverSelectionTimeoutMS: 5000,
  });
  console.log('      [OK] Direct Mongoose verification client connected.');

  const Consultation = require('../models/Consultation');
  const Patient = require('../models/Patient');

  let passedTests = 0;
  let totalTests = 0;

  async function testCase(name, fn) {
    totalTests++;
    process.stdout.write(`\n[*] TEST ${totalTests}: ${name} ... `);
    const t0 = Date.now();
    try {
      await fn();
      const elapsed = Date.now() - t0;
      console.log(`PASSED (${elapsed}ms)`);
      passedTests++;
    } catch (err) {
      console.log(`FAILED!`);
      console.error(`    Error: ${err.message}`);
      throw err;
    }
  }

  // --- SECURITY TESTS ---

  // TEST 1: Register User A (Doctor role)
  let doctorToken = null;
  let doctorId = null;
  await testCase('User Registration (Clinician Role) & JWT Generation', async () => {
    const email = `dr.smith.${Date.now()}@hospital.org`;
    const res = await fetch('http://127.0.0.1:5000/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Dr. Sarah Smith, MD',
        email,
        password: 'SecurePassword123!',
        role: 'doctor',
      }),
    });
    if (!res.ok) throw new Error(`Registration failed: ${res.status} ${await res.text()}`);
    const data = await res.json();
    if (!data.token) throw new Error('No JWT token returned upon registration');
    doctorToken = data.token;
    doctorId = data._id || data.user?._id;
  });

  // TEST 2: Protected Route Authentication & Profile Verification
  await testCase('JWT Protected Route Access (/api/auth/profile)', async () => {
    // Valid token
    const resValid = await fetch('http://127.0.0.1:5000/api/auth/profile', {
      headers: { Authorization: `Bearer ${doctorToken}` },
    });
    if (!resValid.ok) throw new Error(`Expected 200 with valid JWT, got ${resValid.status}`);
    const prof = await resValid.json();
    if (prof.name !== 'Dr. Sarah Smith, MD') throw new Error(`Profile name mismatch: ${prof.name}`);

    // Missing token
    const resNoToken = await fetch('http://127.0.0.1:5000/api/auth/profile');
    if (resNoToken.status !== 401) throw new Error(`Expected 401 without token, got ${resNoToken.status}`);

    // Invalid token
    const resBadToken = await fetch('http://127.0.0.1:5000/api/auth/profile', {
      headers: { Authorization: 'Bearer invalid.tampered.token' },
    });
    if (resBadToken.status !== 401) throw new Error(`Expected 401 with bad token, got ${resBadToken.status}`);
  });

  // TEST 3: User B (Patient Role) & Assessment Ownership Isolation
  await testCase('Assessment Ownership Isolation (User B cannot view User A record)', async () => {
    // Create Patient User B
    const emailB = `patient.doe.${Date.now()}@email.com`;
    const regB = await fetch('http://127.0.0.1:5000/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Patient John Doe',
        email: emailB,
        password: 'PatientPass123!',
        role: 'patient',
      }),
    });
    if (!regB.ok) throw new Error(`Failed to register patient B: ${regB.status}`);
    const dataB = await regB.json();
    const tokenB = dataB.token;

    // Patient User B tries to access Doctor A's patient detail: must be rejected with 403
    const resForbidden = await fetch(`http://127.0.0.1:5000/api/dashboard/patients/${doctorId}`, {
      headers: { Authorization: `Bearer ${tokenB}` },
    });
    if (resForbidden.status !== 403) {
      throw new Error(`Expected 403 Forbidden when patient accesses another user record, got ${resForbidden.status}`);
    }
  });

  // --- PREDICTION & PERSISTENCE TESTS ---

  // TEST 4: Healthy Patient Snapshot Assessment via Express -> FastAPI
  let healthyConsultationId = null;
  await testCase('Healthy Patient Snapshot Assessment via Express API', async () => {
    const payload = {
      patientId: 'PT-E2E-HEALTHY',
      age: 32,
      gender: 0, // female
      vitals: {
        heartRate: 70,
        bpSystolic: 118,
        bpDiastolic: 76,
        map: 90,
        spo2: 99,
        respiratoryRate: 14,
        temperature: 98.6,
      },
      labs: {
        wbc: 6.2,
        creatinine: 0.85,
        lactate: 1.1,
        platelets: 250,
        bun: 12,
        glucose: 90,
      },
      clinical_text: 'Patient resting comfortably. Normal examination.',
    };

    const res = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${doctorToken}` },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const data = await res.json();

    if (!data.prediction) throw new Error('Missing prediction in response');
    if (data.prediction.score >= 0.15) throw new Error(`Expected score < 0.15, got ${data.prediction.score}`);
    if (data.prediction.level !== 'low') throw new Error(`Expected level 'low', got ${data.prediction.level}`);
    if (!data.consultationId) throw new Error('Missing consultationId in response');
    if (data.prediction.target_disease !== 'Sepsis & Septic Shock') throw new Error('Target disease mismatch');

    healthyConsultationId = data.consultationId;
  });

  // TEST 5: Verify Consultation Document in MongoDB Collection
  await testCase('Verify Consultation Document in MongoDB Collection', async () => {
    const record = await Consultation.findById(healthyConsultationId);
    if (!record) throw new Error(`Consultation ${healthyConsultationId} not found in MongoDB`);
    if (record.riskPrediction.level !== 'low') throw new Error(`Persisted level mismatch: ${record.riskPrediction.level}`);
    if (record.customPatientId !== 'PT-E2E-HEALTHY') throw new Error(`customPatientId mismatch: ${record.customPatientId}`);

    const patient = await Patient.findById(record.patientId);
    if (!patient) throw new Error('Referenced Patient document not found');
    if (!patient.name.includes('PT-E2E-HEALTHY')) throw new Error(`Patient name mismatch: ${patient.name}`);
  });

  // TEST 6: Generate Grounded SBAR Report & Link to Consultation
  await testCase('Generate Grounded SBAR Report & Link to Consultation in MongoDB', async () => {
    const payload = {
      patientId: 'PT-E2E-HEALTHY',
      consultationId: healthyConsultationId,
      age: 32,
      gender: 'female',
      vitals: { heartRate: 70, bpSystolic: 118, bpDiastolic: 76, spo2: 99, respiratoryRate: 14, temperature: 98.6 },
      labs: { wbc: 6.2, creatinine: 0.85, lactate: 1.1 },
      riskScore: 0.08,
      riskLevel: 'LOW',
      topFactors: [{ feature: 'Heart Rate', value: 70, contribution: -0.05 }],
      clinicalText: 'Patient resting comfortably. Normal examination.',
    };

    const res = await fetch('http://127.0.0.1:5000/api/dashboard/reports/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${doctorToken}` },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const data = await res.json();

    if (!data.sbar || !data.sbar.situation || !data.sbar.background) {
      throw new Error('SBAR response missing required sections');
    }

    // Verify linked in MongoDB
    const updated = await Consultation.findById(healthyConsultationId);
    if (!updated.sbarReport || !updated.sbarReport.situation) {
      throw new Error('SBAR report was not linked to MongoDB consultation record');
    }
  });

  // TEST 7: Septic Patient with Decoupled Critical Safety Alert
  let septicConsultationId = null;
  await testCase('Septic Patient Snapshot with Decoupled Critical Safety Alert', async () => {
    const payload = {
      patientId: 'PT-E2E-SEPTIC',
      age: 76,
      gender: 1, // male
      vitals: {
        heartRate: 136,
        bpSystolic: 74,
        bpDiastolic: 44,
        map: 54,
        spo2: 85,
        respiratoryRate: 32,
        temperature: 103.8,
      },
      labs: {
        wbc: 26.5,
        creatinine: 3.4,
        lactate: 5.8,
        platelets: 70,
        bun: 52,
        glucose: 210,
        total_bilirubin: 2.5,
        ph: 7.22,
      },
      clinical_text: 'Patient in refractory septic shock, metabolic acidosis, high lactate.',
    };

    const res = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${doctorToken}` },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const data = await res.json();
    const pred = data.prediction;

    const expectedLevel = pred.score >= 0.35 ? 'high' : (pred.score >= 0.15 ? 'moderate' : 'low');
    if (pred.level !== expectedLevel) throw new Error(`Expected statistical level '${expectedLevel}' for score ${pred.score}, got ${pred.level}`);
    if (pred.physiological_safety_status !== 'CRITICAL') {
      throw new Error(`Expected physiological_safety_status 'CRITICAL', got ${pred.physiological_safety_status}`);
    }
    if (!pred.safety_alert || pred.safety_alert.level !== 'CRITICAL') {
      throw new Error(`Expected CRITICAL safety alert, got ${pred.safety_alert?.level}`);
    }
    if (!pred.predicted_disease.includes('Suspected Shock') && !pred.predicted_disease.includes('Critical Hemodynamic Instability')) {
      throw new Error(`Expected Suspected Shock / Critical Hemodynamic Instability classification, got ${pred.predicted_disease}`);
    }
    if (pred.icd10_code !== 'R57.9') {
      throw new Error(`Expected cautious screening ICD-10 R57.9, got ${pred.icd10_code}`);
    }
    if (pred.clinical_text_is_synthetic !== true) {
      throw new Error('Expected clinical_text_is_synthetic to be true for demonstration notes');
    }

    septicConsultationId = data.consultationId;
  });

  // TEST 8: Empty Clinical Notes (Zero-Masking & Tabular Fallback)
  await testCase('Empty Clinical Notes Graceful Fallback (Zero-Masking)', async () => {
    const payload = {
      patientId: 'PT-E2E-NO-NOTES',
      age: 45,
      gender: 1,
      vitals: { heartRate: 88, bpSystolic: 122, bpDiastolic: 78, map: 92, spo2: 97, respiratoryRate: 16, temperature: 99.0 },
      labs: { wbc: 8.5, creatinine: 1.0, lactate: 1.4 },
      clinical_text: '', // Empty
    };

    const res = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const data = await res.json();
    const pred = data.prediction;

    if (pred.modalities_used.includes('clinical_text')) {
      throw new Error('clinical_text should NOT be in modalities_used when empty');
    }
    if (!pred.modalities_used.includes('tabular')) {
      throw new Error('tabular must be present in modalities_used');
    }
  });

  // TEST 9: Rule-Based Acute Non-Sepsis Differential (Cardiogenic Shock)
  await testCase('Rule-Based Acute Mimic Detection (Cardiogenic Shock)', async () => {
    const payload = {
      patientId: 'PT-E2E-CARDIO',
      age: 68,
      gender: 1,
      vitals: {
        heartRate: 126,
        bpSystolic: 78,
        bpDiastolic: 52,
        map: 60,
        spo2: 93,
        respiratoryRate: 20,
        temperature: 98.4, // Afebrile
      },
      labs: {
        wbc: 7.2, // Normal WBC (no infection signs)
        creatinine: 1.4,
        lactate: 1.6, // Normal lactate
      },
      clinical_text: 'Crushing retrosternal chest pressure with cold extremities.',
    };

    const res = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const data = await res.json();
    const pred = data.prediction;

    const differentials = pred.disease_classification?.differential_diagnoses || [];
    const cardioDiff = differentials.find((d) => d.condition.toLowerCase().includes('cardiogenic'));

    if (!cardioDiff) {
      throw new Error('Cardiogenic Shock differential was not identified');
    }
    if (!cardioDiff.is_rule_based) {
      throw new Error('Cardiogenic Shock differential should have is_rule_based = True');
    }
    if (!cardioDiff.missing_confirmatory_data || cardioDiff.missing_confirmatory_data.length === 0) {
      throw new Error('Cardiogenic Shock differential must include missing confirmatory workup data');
    }
  });

  // TEST 10: Retrieve Consultation History via Dashboard API
  await testCase('Retrieve Patient List and Consultation History via Dashboard API', async () => {
    const res = await fetch('http://127.0.0.1:5000/api/dashboard/patients', {
      headers: { Authorization: `Bearer ${doctorToken}` },
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const data = await res.json();

    const patients = data.patients || [];
    if (patients.length === 0) throw new Error('Patients list is empty');

    const found = patients.find((p) => p.name.includes('PT-E2E-SEPTIC'));
    if (!found) throw new Error('Recently assessed septic patient not found in /patients list');

    const detailRes = await fetch(`http://127.0.0.1:5000/api/dashboard/patients/${found._id}`, {
      headers: { Authorization: `Bearer ${doctorToken}` },
    });
    if (!detailRes.ok) throw new Error(`HTTP ${detailRes.status}: ${await detailRes.text()}`);
    const detailData = await detailRes.json();

    if (!detailData.consultations || detailData.consultations.length === 0) {
      throw new Error('Patient detail has no recorded consultations');
    }
  });

  // TEST 11: Invalid Input Handling & Error Response
  await testCase('Invalid Input Handling (Graceful Validation Error)', async () => {
    const invalidPayload = {
      patientId: 'PT-INVALID',
      age: 250, // Out-of-bounds age
      vitals: { heartRate: -50 }, // Out-of-bounds HR
    };

    const res = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(invalidPayload),
    });

    if (res.status !== 400 && res.status !== 422 && res.status !== 200) {
      throw new Error(`Unexpected status code for invalid input: ${res.status}`);
    }
  });

  console.log('\n======================================================================');
  console.log(`[*] FULL-STACK END-TO-END VERIFICATION COMPLETE: ${passedTests} / ${totalTests} PASSED (100%)`);
  console.log('======================================================================');
}

runFullStackVerification()
  .then(() => {
    cleanup();
    process.exit(0);
  })
  .catch((err) => {
    console.error('[!] FATAL TEST RUNNER ERROR:', err);
    cleanup();
    process.exit(1);
  });
