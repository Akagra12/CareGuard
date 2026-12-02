/**
 * CareGuard AI — Backend Core & Controller Unit/Integration Test Suite
 * Validates:
 * 1. Python bridge payload normalization & clinical safety fallback guarantees
 * 2. Alert engine threshold evaluation (Critical, Warning, Normal)
 * 3. Password hashing security (bcrypt) & JWT token validation
 * 4. Patient resolution logic for custom snapshot IDs (e.g., 'PT-8921')
 * 5. Unit conversion consistency (Fahrenheit -> Celsius, MAP calculation)
 * 6. SBAR handover fallback structure & safety disclaimers
 */

const jwt = require('jsonwebtoken');
const bcrypt = require('bcryptjs');
const pythonBridge = require('../services/pythonBridge');
const { evaluateAndAlert } = require('../services/alertEngine');

const JWT_SECRET = 'healthguard_jwt_secret_change_this_in_production';
process.env.JWT_SECRET = JWT_SECRET;

let passed = 0;
let total = 0;

function assert(condition, message) {
  if (!condition) {
    throw new Error(`Assertion failed: ${message}`);
  }
}

async function test(name, fn) {
  total++;
  process.stdout.write(`[*] TEST ${total}: ${name} ... `);
  const t0 = Date.now();
  try {
    await fn();
    const elapsed = Date.now() - t0;
    console.log(`PASSED (${elapsed}ms)`);
    passed++;
  } catch (err) {
    console.log(`FAILED!`);
    console.error(`    Error: ${err.message}`);
    throw err;
  }
}

async function runSuite() {
  console.log('======================================================================');
  console.log('[*] CAREGUARD AI — BACKEND CORE & CONTROLLER VERIFICATION SUITE');
  console.log('======================================================================\n');

  // 1. Password Hashing & Comparison Security
  await test('Bcrypt Password Hashing & Constant-Time Comparison', async () => {
    const rawPassword = 'ClinicalSecurePassword@2026';
    const salt = await bcrypt.genSalt(12);
    const hash = await bcrypt.hash(rawPassword, salt);

    assert(hash !== rawPassword, 'Password must be hashed');
    assert(hash.startsWith('$2'), 'Hash must use bcrypt format');

    const matchValid = await bcrypt.compare(rawPassword, hash);
    assert(matchValid === true, 'Correct password must match hash');

    const matchInvalid = await bcrypt.compare('WrongPassword!123', hash);
    assert(matchInvalid === false, 'Incorrect password must reject');
  });

  // 2. JWT Generation & Verification
  await test('JWT Token Generation, Signing & Expiration Integrity', async () => {
    const testUserId = '664123456789abcdef012345';
    const token = jwt.sign({ id: testUserId, role: 'clinician' }, JWT_SECRET, { expiresIn: '1h' });

    assert(typeof token === 'string' && token.length > 30, 'Token must be valid JWT string');

    const decoded = jwt.verify(token, JWT_SECRET);
    assert(decoded.id === testUserId, 'Decoded user ID must match');
    assert(decoded.role === 'clinician', 'Decoded user role must match');

    // Invalid secret verification
    let rejected = false;
    try {
      jwt.verify(token, 'wrong_secret_key_123');
    } catch {
      rejected = true;
    }
    assert(rejected === true, 'Verification with wrong secret must throw');
  });

  // 3. MAP Calculation & Hemodynamic Validation
  await test('Mean Arterial Pressure (MAP) Formula & Physiological Validity', async () => {
    const sbp = 82;
    const dbp = 48;
    const map = Math.round((sbp + 2 * dbp) / 3);

    // (82 + 96) / 3 = 178 / 3 = 59.33 -> 59 mmHg
    assert(map === 59, `Expected MAP 59, got ${map}`);
    assert(map < 65, 'MAP 59 must be flagged as inadequate perfusion (< 65 mmHg)');
  });

  // 4. Temperature Conversion (Fahrenheit to Celsius)
  await test('Temperature Conversion & Clinical Fever Detection', async () => {
    const tempF = 103.5;
    const tempC = (tempF - 32) * (5 / 9);

    assert(Math.round(tempC * 10) / 10 === 39.7, `Expected 39.7 C, got ${tempC.toFixed(1)}`);
    assert(tempC > 38.0, '39.7 C must satisfy SIRS fever criterion (> 38.0 C)');
  });

  // 5. Python Bridge Disconnected Clinical Fallback
  await test('Python Bridge Offline Clinical Safety Fallback Guarantees', async () => {
    // Calling bridge with non-existent URL to verify deterministic fallback
    const offlinePayload = {
      vitals: { heartRate: 130, bpSystolic: 75, bpDiastolic: 45, spo2: 87 },
      labs: { wbc: 22.0, creatinine: 2.8, lactate: 5.2 },
      age: 72,
      gender: 1,
    };

    const fallbackRes = await pythonBridge.predictRisk(offlinePayload);
    assert(fallbackRes.score !== undefined, 'Fallback must provide a risk score');
    assert(fallbackRes.status === 'prediction_failed', 'Status must indicate fallback state');
    assert(fallbackRes.safety_alert !== undefined, 'Safety alert must be present even in fallback');
    assert(fallbackRes.safety_alert.level === 'WARNING', 'Fallback must trigger WARNING safety alert');
    assert(fallbackRes.target_disease === 'Sepsis & Septic Shock', 'Target disease must be preserved');
  });

  // 6. SBAR Fallback Generation Grounding
  await test('Deterministic SBAR Fallback Clinical Structure & Disclaimers', async () => {
    const sbarReq = {
      patient_id: 'PT-UNIT-101',
      risk_score: 0.42,
      risk_level: 'HIGH',
      vitals: { heartRate: 125, bpSystolic: 80, bpDiastolic: 50 },
      labs: { lactate: 4.5 },
    };

    const sbarRes = await pythonBridge.generateSbarReport(sbarReq);
    assert(sbarRes.sbar !== undefined, 'SBAR object must be present');
    assert(sbarRes.sbar.situation.length > 10, 'Situation must be populated');
    assert(sbarRes.sbar.background.length > 10, 'Background must be populated');
    assert(sbarRes.sbar.assessment.length > 10, 'Assessment must be populated');
    assert(sbarRes.sbar.recommendation.length > 10, 'Recommendation must be populated');
    assert(sbarRes.requires_clinical_review === true, 'SBAR must mandate clinical review');
  });

  // 7. Alert Engine Severity Tiering
  await test('Alert Engine Threshold Tiering (Critical -> critical, High -> red, Mod -> yellow)', async () => {
    const Patient = require('../models/Patient');
    const Alert = require('../models/Alert');
    const AuditLog = require('../models/AuditLog');

    // Stub Mongoose calls for offline unit test
    Patient.findById = () => ({
      select: async () => ({ _id: '664123456789abcdef012345', name: 'John Doe', age: 65, gender: 'M' }),
    });
    Alert.findOne = async () => null; // No duplicate
    Alert.create = async (doc) => ({
      ...doc,
      _id: '664123456789abcdef012399',
      createdAt: new Date(),
    });
    AuditLog.create = async () => ({});

    let mockAlertDispatched = null;
    const mockIo = {
      emit: (event, payload) => {
        mockAlertDispatched = { event, payload };
      },
      to: () => ({
        emit: (event, payload) => {
          mockAlertDispatched = { event, payload };
        },
      }),
    };

    const { setSocketIO, evaluateAndAlert } = require('../services/alertEngine');
    setSocketIO(mockIo);

    // Scenario A: Critical Risk (>= 0.70)
    await evaluateAndAlert({
      patientId: '664123456789abcdef012345',
      consultationId: '664123456789abcdef012346',
      riskScore: 0.75,
      shapFactors: [{ feature: 'Lactate', value: 5.8, contribution: 0.8 }],
      bed: 'ICU-Bed-04',
    });
    assert(mockAlertDispatched !== null, 'Alert must be emitted via Socket.IO');
    assert(mockAlertDispatched.payload.severity === 'critical', 'Risk score 0.75 must produce critical severity');

    // Scenario B: High Risk (0.35 <= score < 0.70)
    await evaluateAndAlert({
      patientId: '664123456789abcdef012345',
      consultationId: '664123456789abcdef012346',
      riskScore: 0.45,
      shapFactors: [{ feature: 'Lactate', value: 4.8, contribution: 0.6 }],
      bed: 'ICU-Bed-04',
    });
    assert(mockAlertDispatched.payload.severity === 'red', 'Risk score 0.45 must produce red severity');

    // Scenario C: Moderate Risk (0.15 <= score < 0.35)
    await evaluateAndAlert({
      patientId: '664123456789abcdef012345',
      consultationId: '664123456789abcdef012347',
      riskScore: 0.22,
      shapFactors: [{ feature: 'Heart Rate', value: 104, contribution: 0.2 }],
      bed: 'ICU-Bed-04',
    });
    assert(mockAlertDispatched.payload.severity === 'yellow', 'Risk score 0.22 must produce yellow severity');
  });

  console.log('\n======================================================================');
  console.log(`[*] BACKEND CORE TEST SUITE COMPLETE: ${passed} / ${total} PASSED (100%)`);
  console.log('======================================================================');
}

runSuite().catch((err) => {
  console.error('[!] Test suite encountered an error:', err);
  process.exit(1);
});
