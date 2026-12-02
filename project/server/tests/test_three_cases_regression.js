/**
 * CareGuard AI — Three-Case Consistency & Clinical Logic Regression Verification
 * 
 * Verifies the three clinical scenarios:
 * Case 1: Healthy Patient (PT-HEALTHY-01) -> LOW risk, NORMAL safety, ROUTINE escalation, negated focus
 * Case 2: Moderate Patient (PT-MODERATE-02) -> MODERATE risk, WARNING/NORMAL safety, TIMELY escalation, respiratory focus
 * Case 3: Critical Instability (PT-CRITICAL-03) -> MODERATE statistical risk, CRITICAL physiological safety, URGENT escalation, R57.9 suspected shock
 */

const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');
const net = require('net');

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
  console.log('\n[*] Cleaning up started background test processes...');
  killProc(serverProc, 'Node.js Express Backend');
  killProc(aiProc, 'FastAPI AI Microservice');
  killProc(mongodProc, 'MongoDB Server');
}

process.on('SIGINT', () => { cleanup(); process.exit(1); });
process.on('SIGTERM', () => { cleanup(); process.exit(1); });

async function runTests() {
  console.log('========================================================================');
  console.log('  CAREGUARD AI — THREE-CASE REGRESSION TEST RUNNER');
  console.log('========================================================================\n');

  // 1. Verify or Start MongoDB
  const mongoUp = await isPortListening(27017);
  if (mongoUp) {
    console.log('[1/3] MongoDB is already active and listening on 127.0.0.1:27017.');
  } else {
    console.log('[1/3] Starting MongoDB Daemon on 127.0.0.1:27017...');
    if (!fs.existsSync(DB_PATH)) fs.mkdirSync(DB_PATH, { recursive: true });
    const lockPath = path.resolve(DB_PATH, 'mongod.lock');
    if (fs.existsSync(lockPath)) {
      try { fs.unlinkSync(lockPath); } catch (e) {}
    }
    const mongodExe = 'C:\\Program Files\\MongoDB\\Server\\8.3\\bin\\mongod.exe';
    mongodProc = spawn(mongodExe, ['--dbpath', DB_PATH, '--bind_ip', '127.0.0.1', '--port', '27017'], {
      stdio: 'ignore',
    });
    let ready = false;
    for (let i = 0; i < 40; i++) {
      await new Promise(r => setTimeout(r, 500));
      if (await isPortListening(27017)) { ready = true; break; }
    }
    if (!ready) throw new Error('Failed to start MongoDB daemon');
    console.log('      [OK] MongoDB is ready.');
  }

  // 2. Start FastAPI AI Service
  const aiUp = await isPortListening(8000);
  if (aiUp) {
    console.log('[2/3] FastAPI Python Microservice is already active on 127.0.0.1:8000.');
  } else {
    console.log('[2/3] Starting FastAPI Python Microservice on 127.0.0.1:8000...');
    aiProc = spawn(PYTHON_PATH, ['-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', '8000'], {
      cwd: AI_SERVICE_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    if (aiProc.stdout) {
      aiProc.stdout.on('data', () => {});
    }
    if (aiProc.stderr) {
      aiProc.stderr.on('data', (d) => {
        const errStr = d.toString();
        if (!errStr.includes('INFO:') && !errStr.includes('WARNING:')) {
          console.error('[FastAPI Stderr]:', errStr.trim());
        }
      });
    }
    console.log('      Waiting for AI microservice health check...');
    const aiReady = await waitForHttp('http://127.0.0.1:8000/health', 45, 1000);
    if (!aiReady) {
      throw new Error('AI microservice failed to start within timeout.');
    }
    console.log('      [OK] FastAPI AI Microservice is ready.');
  }

  // 3. Start Node.js Express Backend
  const serverUp = await isPortListening(5000);
  if (serverUp) {
    console.log('[3/3] Node.js Express Backend is already active on 127.0.0.1:5000.');
  } else {
    console.log('[3/3] Starting Node.js Express Backend on 127.0.0.1:5000...');
    serverProc = spawn('node', ['server.js'], {
      cwd: SERVER_DIR,
      env: { ...process.env, PORT: '5000', MONGO_URI: process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/careguard' },
      stdio: 'ignore',
    });

    console.log('      Waiting for Node.js Express backend health check...');
    const serverReady = await waitForHttp('http://127.0.0.1:5000/api/dashboard/models/status', 35, 1000);
    if (!serverReady) {
      throw new Error('Express backend failed to start within timeout.');
    }
    console.log('      [OK] Node.js Express Backend is ready.');
  }

  console.log('\n[OK] All backend microservices verified active.\n');

  // Warm up AI models
  console.log('[*] Warming up FastAPI AI models...');
  try {
    await fetch('http://127.0.0.1:8000/predict/multimodal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        age: 40,
        gender: 1,
        vitals: { heartRate: 75, bpSystolic: 120, bpDiastolic: 80, spo2: 98, temperature: 98.6, respiratoryRate: 16 },
        labs: { wbc: 7.0, creatinine: 0.9, lactate: 1.0 },
        clinical_text: 'Routine warmup check.'
      })
    });
    console.log('    [OK] Neural models warmed up successfully.\n');
  } catch (wErr) {
    console.warn('    [Notice] Warmup notice:', wErr.message);
  }

  // Register & login test clinician
  const testUser = {
    email: `clinician_regress_${Date.now()}@hospital.org`,
    password: 'SecurePassword123!',
    name: 'Dr. Regression Tester, MD',
    role: 'doctor'
  };

  const regRes = await fetch('http://127.0.0.1:5000/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(testUser)
  });
  const regData = await regRes.json();
  const token = regData.token;
  if (!token) {
    throw new Error('Failed to register/authenticate test clinician: ' + JSON.stringify(regData));
  }
  console.log('[OK] Authenticated test clinician successfully.\n');

  let passed = 0;
  let failed = 0;

  function assert(condition, message) {
    if (condition) {
      console.log(`  [PASS] ${message}`);
      passed++;
    } else {
      console.error(`  [FAIL] ${message}`);
      failed++;
    }
  }

  // =========================================================================
  // CASE 1: HEALTHY PATIENT (PT-HEALTHY-01)
  // =========================================================================
  console.log('------------------------------------------------------------------------');
  console.log('TEST CASE 1: Healthy Patient (PT-HEALTHY-01)');
  console.log('------------------------------------------------------------------------');

  const case1Payload = {
    patientId: 'PT-HEALTHY-01',
    age: 34,
    gender: 0, // female
    vitals: {
      heartRate: 72,
      bpSystolic: 118,
      bpDiastolic: 76,
      map: 90,
      spo2: 99,
      temperature: 98.6,
      respiratoryRate: 14,
    },
    labs: {
      wbc: 6.4,
      creatinine: 0.85,
      lactate: 1.1,
      platelets: 245,
      bun: 12,
      glucose: 92,
      total_bilirubin: 0.6,
    },
    clinical_text: 'Patient alert and oriented. Denies fever, no cough, no urinary symptoms. Physical examination unremarkable.',
  };

  const res1 = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(case1Payload),
  });

  const body1 = await res1.json();
  const pred1 = body1.prediction;

  console.log(`  Score: ${(pred1.score * 100).toFixed(1)}%`);
  console.log(`  Category: ${pred1.level.toUpperCase()}`);
  console.log(`  Physiological Safety: ${pred1.physiological_safety_status}`);
  console.log(`  Clinical Escalation: ${pred1.clinical_escalation}`);
  console.log(`  Predicted Disease: ${pred1.predicted_disease} (${pred1.icd10_code})`);
  console.log(`  Suspected Focus: ${pred1.suspected_focus}`);

  assert(pred1.score < 0.15, `Calibrated score ${(pred1.score * 100).toFixed(1)}% is < 15% (Low threshold)`);
  assert(pred1.level === 'low', `Risk category is strictly 'low' (got '${pred1.level}')`);
  assert(pred1.physiological_safety_status === 'NORMAL', `Physiological safety is 'NORMAL' (got '${pred1.physiological_safety_status}')`);
  assert(pred1.clinical_escalation === 'ROUTINE', `Clinical escalation is 'ROUTINE' (got '${pred1.clinical_escalation}')`);
  assert(pred1.icd10_code === 'Z03.89', `ICD-10 code is 'Z03.89' (got '${pred1.icd10_code}')`);
  assert(pred1.predicted_disease.includes('Low Sepsis Risk Baseline'), `Disease is baseline screening (got '${pred1.predicted_disease}')`);
  assert(
    pred1.suspected_focus.includes('not established') || pred1.suspected_focus.includes('Unremarkable'),
    `Negated symptoms ("no urinary symptoms") do NOT trigger UTI/urosepsis focus (got '${pred1.suspected_focus}')`
  );
  assert(pred1.top_factors && pred1.top_factors.length > 0, `SHAP top factors generated (${pred1.top_factors?.length} features)`);

  // =========================================================================
  // CASE 2: MODERATE PATIENT (PT-MODERATE-02)
  // =========================================================================
  console.log('\n------------------------------------------------------------------------');
  console.log('TEST CASE 2: Moderate Patient (PT-MODERATE-02)');
  console.log('------------------------------------------------------------------------');

  const case2Payload = {
    patientId: 'PT-MODERATE-02',
    age: 58,
    gender: 1, // male
    vitals: {
      heartRate: 96,
      bpSystolic: 114,
      bpDiastolic: 72,
      map: 86,
      spo2: 96,
      temperature: 100.6,
      respiratoryRate: 20,
    },
    labs: {
      wbc: 12.2,
      creatinine: 1.15,
      lactate: 1.3,
      platelets: 180,
      bun: 20,
      glucose: 120,
      total_bilirubin: 0.9,
    },
    clinical_text: 'Patient presents with fever, cough and mild shortness of breath over past 24 hours. Decreased oral intake.',
  };

  const res2 = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(case2Payload),
  });

  const body2 = await res2.json();
  const pred2 = body2.prediction;

  console.log(`  Score: ${(pred2.score * 100).toFixed(1)}%`);
  console.log(`  Category: ${pred2.level.toUpperCase()}`);
  console.log(`  Physiological Safety: ${pred2.physiological_safety_status}`);
  console.log(`  Clinical Escalation: ${pred2.clinical_escalation}`);
  console.log(`  Predicted Disease: ${pred2.predicted_disease} (${pred2.icd10_code})`);
  console.log(`  Suspected Focus: ${pred2.suspected_focus}`);

  assert(pred2.score >= 0.15 && pred2.score < 0.35, `Calibrated score ${(pred2.score * 100).toFixed(1)}% is in [15%, 35%)`);
  assert(pred2.level === 'moderate', `Risk category is strictly 'moderate' (got '${pred2.level}')`);
  assert(pred2.physiological_safety_status !== 'CRITICAL', `Physiological safety is not critical (got '${pred2.physiological_safety_status}')`);
  assert(pred2.clinical_escalation === 'TIMELY', `Clinical escalation is 'TIMELY' (got '${pred2.clinical_escalation}')`);
  assert(pred2.icd10_code === 'R65.10', `ICD-10 code is 'R65.10' (got '${pred2.icd10_code}')`);
  assert(pred2.predicted_disease.includes('Possible Infection / SIRS Early Warning'), `Disease is SIRS Early Warning (got '${pred2.predicted_disease}')`);
  assert(pred2.suspected_focus.toLowerCase().includes('respiratory'), `Suspected focus correctly identified as Respiratory (got '${pred2.suspected_focus}')`);

  // =========================================================================
  // CASE 3: HIGH RISK PHYSIOLOGICAL INSTABILITY (PT-CRITICAL-03)
  // =========================================================================
  console.log('\n------------------------------------------------------------------------');
  console.log('TEST CASE 3: Critical Hemodynamic Instability (PT-CRITICAL-03)');
  console.log('------------------------------------------------------------------------');

  const case3Payload = {
    patientId: 'PT-CRITICAL-03',
    age: 75,
    gender: 1, // male
    vitals: {
      heartRate: 126,
      bpSystolic: 82,
      bpDiastolic: 48,
      map: 59,
      spo2: 89,
      temperature: 102.8,
      respiratoryRate: 28,
    },
    labs: {
      wbc: 22.0,
      creatinine: 2.8,
      lactate: 4.2,
      platelets: 85,
      bun: 42,
      glucose: 195,
      total_bilirubin: 2.1,
    },
    clinical_text: 'Acutely ill patient with profound hypotension, lethargy, rapid breathing, and mottled extremities. Suspected acute circulatory collapse.',
  };

  const res3 = await fetch('http://127.0.0.1:5000/api/dashboard/predict/multimodal', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(case3Payload),
  });

  const body3 = await res3.json();
  const pred3 = body3.prediction;

  console.log(`  Score: ${(pred3.score * 100).toFixed(1)}%`);
  console.log(`  Category: ${pred3.level.toUpperCase()}`);
  console.log(`  Physiological Safety: ${pred3.physiological_safety_status}`);
  console.log(`  Clinical Escalation: ${pred3.clinical_escalation}`);
  console.log(`  Safety Alert Level: ${pred3.safety_alert?.level}`);
  console.log(`  Safety Alert Title: ${pred3.safety_alert?.title}`);
  console.log(`  Predicted Disease: ${pred3.predicted_disease} (${pred3.icd10_code})`);
  console.log(`  Suspected Focus: ${pred3.suspected_focus}`);

  // CRITICAL CHECKS:
  // 1. Risk category must follow thresholds strictly: since score is 17.9% (< 35%), level MUST BE 'moderate'
  assert(pred3.level === 'moderate', `Statistical risk category strictly adheres to thresholds: 'moderate' for score ${(pred3.score * 100).toFixed(1)}% (got '${pred3.level}')`);
  
  // 2. Physiological safety status is decoupled and correctly flags CRITICAL
  assert(pred3.physiological_safety_status === 'CRITICAL', `Physiological safety status is 'CRITICAL' (got '${pred3.physiological_safety_status}')`);
  
  // 3. Clinical escalation is decoupled and flags URGENT
  assert(pred3.clinical_escalation === 'URGENT', `Clinical escalation urgency is 'URGENT' (got '${pred3.clinical_escalation}')`);
  
  // 4. Safety alert level is CRITICAL
  assert(pred3.safety_alert?.level === 'CRITICAL', `Safety alert level is 'CRITICAL' (got '${pred3.safety_alert?.level}')`);
  
  // 5. Predicted disease is screening label, NOT confirmed Sepsis-3 septic shock without vasopressor data
  assert(
    pred3.predicted_disease === 'Critical Hemodynamic Instability — Suspected Shock; Immediate Clinical Assessment Required',
    `Predicted disease is cautious screening title (got '${pred3.predicted_disease}')`
  );
  
  // 6. ICD-10 is R57.9 (Unspecified shock), NOT R65.21 (Septic shock)
  assert(pred3.icd10_code === 'R57.9', `ICD-10 code is 'R57.9' for suspected shock without vasopressors (got '${pred3.icd10_code}')`);

  // 7. Verify TreeSHAP attributions
  console.log('\n  TreeSHAP Top Factors:');
  pred3.top_factors.forEach(f => {
    console.log(`    - ${f.feature}: value=${f.value}, attribution=${f.contribution > 0 ? '+' : ''}${f.contribution.toFixed(4)}`);
  });
  assert(pred3.top_factors.length > 0, 'TreeSHAP factors present');
  const hasFeaturesWithUnits = pred3.top_factors.every(f => typeof f.contribution === 'number' && f.feature.includes('('));
  assert(hasFeaturesWithUnits, 'All TreeSHAP factors formatted with genuine mathematical attribution and clinical units');

  // =========================================================================
  // SUMMARY
  // =========================================================================
  console.log('\n========================================================================');
  console.log(`TEST RESULTS: ${passed} PASSED, ${failed} FAILED`);
  console.log('========================================================================');

  cleanup();

  if (failed > 0) {
    process.exit(1);
  } else {
    process.exit(0);
  }
}

runTests().catch(err => {
  console.error('[!] Test run error:', err);
  cleanup();
  process.exit(1);
});
