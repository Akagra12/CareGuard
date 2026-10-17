import * as XLSX from 'xlsx';

/**
 * Normalizes a raw column header key:
 * 1. Strips parenthetical or bracketed unit suffixes e.g. "Heart Rate (bpm)" -> "Heart Rate"
 * 2. Trims and lowercases
 * 3. Strips non-alphanumeric characters
 */
export function cleanHeaderKey(rawKey) {
  if (!rawKey) return '';
  return String(rawKey)
    .replace(/\([^)]*\)/g, ' ')
    .replace(/\[[^\]]*\]/g, ' ')
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '')
    .trim();
}

/**
 * Normalizes an Excel (.xlsx, .xls) or CSV file buffer/array into a clean row object.
 * Rejects multi-patient spreadsheets with an explicit error message.
 */
export async function parseExcelOrCsv(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();

    reader.onload = (e) => {
      try {
        const data = new Uint8Array(e.target.result);
        const workbook = XLSX.read(data, { type: 'array' });
        const firstSheetName = workbook.SheetNames[0];
        if (!firstSheetName) {
          return reject(new Error('Uploaded spreadsheet contains no sheets. Please check the file.'));
        }

        const worksheet = workbook.Sheets[firstSheetName];
        const rows = XLSX.utils.sheet_to_json(worksheet, { defval: '' });

        if (!rows || rows.length === 0) {
          return reject(new Error('Uploaded file is empty. Please provide patient data.'));
        }

        if (rows.length > 1) {
          return reject(new Error(`Please upload a file containing exactly one patient record. Found ${rows.length} rows.`));
        }

        const rawRow = rows[0];
        const normalized = {};

        // Store both cleaned keys and preserve raw values
        for (const [key, val] of Object.entries(rawRow)) {
          const cleanKey = cleanHeaderKey(key);
          if (cleanKey) {
            normalized[cleanKey] = val;
          }
        }

        resolve(normalized);
      } catch (err) {
        reject(new Error(`Failed to parse file: ${err.message}. Please verify file format.`));
      }
    };

    reader.onerror = () => reject(new Error('Error reading uploaded file from disk.'));
    reader.readAsArrayBuffer(file);
  });
}

/**
 * Validates and extracts a numeric measurement from a candidate list of keys.
 */
function extractNumericValue(row, keys, label, minVal, maxVal) {
  for (const k of keys) {
    if (row[k] !== undefined && row[k] !== null && String(row[k]).trim() !== '') {
      const raw = String(row[k]).trim();
      const num = Number(raw);
      if (isNaN(num) || !isFinite(num)) {
        throw new Error(`Invalid numeric value for ${label}: '${raw}'. Please provide a valid number.`);
      }
      if (minVal !== undefined && num < minVal) {
        throw new Error(`${label} (${num}) is below the physiologically plausible minimum (${minVal}).`);
      }
      if (maxVal !== undefined && num > maxVal) {
        throw new Error(`${label} (${num}) exceeds the physiologically plausible maximum (${maxVal}).`);
      }
      return num;
    }
  }
  return undefined;
}

/**
 * Extracts and maps vitals from normalized spreadsheet row
 * Supports: patientId, timestamp, heartRate, bpSystolic, bpDiastolic, spo2, temperature, respiratoryRate, age, gender.
 */
export function extractVitalsFromRow(row) {
  if (!row || typeof row !== 'object') {
    throw new Error('Invalid row data provided for vitals extraction.');
  }

  const vitals = {};

  // Check composite blood pressure column e.g. "BP": "120/80"
  const compositeBpKeys = ['bp', 'bloodpressure', 'bloodpress'];
  for (const k of compositeBpKeys) {
    if (row[k] && typeof row[k] === 'string' && row[k].includes('/')) {
      const parts = row[k].split('/').map(p => p.trim());
      const s = Number(parts[0]);
      const d = Number(parts[1]);
      if (!isNaN(s) && isFinite(s)) vitals.bpSystolic = s;
      if (!isNaN(d) && isFinite(d)) vitals.bpDiastolic = d;
      break;
    }
  }

  // Heart Rate
  const hr = extractNumericValue(row, ['heartrate', 'hr', 'pulse', 'pulserate', 'bpm'], 'Heart Rate', 20, 300);
  if (hr !== undefined) vitals.heartRate = hr;

  // Systolic BP
  if (vitals.bpSystolic === undefined) {
    const sbp = extractNumericValue(
      row,
      ['bpsystolic', 'sbp', 'systolic', 'systolicbp', 'bloodpressuresystolic', 'bpsys', 'sysbp', 'sys'],
      'Systolic Blood Pressure',
      30,
      300
    );
    if (sbp !== undefined) vitals.bpSystolic = sbp;
  }

  // Diastolic BP
  if (vitals.bpDiastolic === undefined) {
    const dbp = extractNumericValue(
      row,
      ['bpdiastolic', 'dbp', 'diastolic', 'diastolicbp', 'bloodpressurediastolic', 'bpdia', 'diabp', 'dia'],
      'Diastolic Blood Pressure',
      20,
      200
    );
    if (dbp !== undefined) vitals.bpDiastolic = dbp;
  }

  // SpO2
  const o2 = extractNumericValue(
    row,
    ['spo2', 'sp02', 'o2sat', 'oxygensaturation', 'oxygenlevel', 'oximetry', 'sao2', 'o2'],
    'SpO₂ Oxygen Saturation',
    40,
    100
  );
  if (o2 !== undefined) vitals.spo2 = o2;

  // Temperature (supports °F and °C)
  const temp = extractNumericValue(
    row,
    ['temperature', 'temp', 'bodytemperature', 'tempf', 'tempc', 'temperaturef', 'temperaturec'],
    'Temperature',
    25,
    115
  );
  if (temp !== undefined) vitals.temperature = temp;

  // Respiratory Rate
  const rr = extractNumericValue(
    row,
    ['respiratoryrate', 'resprate', 'rr', 'breathingrate', 'respirations', 'resp'],
    'Respiratory Rate',
    4,
    80
  );
  if (rr !== undefined) vitals.respiratoryRate = rr;

  // Patient ID & Timestamp
  let patientId;
  const pidKeys = ['patientid', 'pid', 'mrn', 'subjectid', 'id', 'patient', 'caseid'];
  for (const k of pidKeys) {
    if (row[k] !== undefined && row[k] !== null && String(row[k]).trim() !== '') {
      patientId = String(row[k]).trim();
      break;
    }
  }

  let timestamp;
  const timeKeys = ['timestamp', 'time', 'date', 'datetime', 'recordedat', 'recordtime', 'readingtime'];
  for (const k of timeKeys) {
    if (row[k] !== undefined && row[k] !== null && String(row[k]).trim() !== '') {
      timestamp = String(row[k]).trim();
      break;
    }
  }

  // Demographics (Age & Gender)
  let age;
  const ageVal = extractNumericValue(row, ['age', 'patientage', 'ageyears'], 'Age', 1, 120);
  if (ageVal !== undefined) age = ageVal;

  let gender;
  const genderKeys = ['gender', 'sex'];
  for (const k of genderKeys) {
    if (row[k] !== undefined && row[k] !== null && String(row[k]).trim() !== '') {
      const gStr = String(row[k]).trim().toLowerCase();
      if (gStr.includes('f') || gStr === '0') gender = 'female';
      else if (gStr.includes('m') || gStr === '1') gender = 'male';
      break;
    }
  }

  if (Object.keys(vitals).length === 0) {
    throw new Error(
      'No recognized vitals columns found in file. Expected columns such as: Heart Rate (heartRate/HR), Systolic BP (bpSystolic/SBP), Diastolic BP (bpDiastolic/DBP), SpO2, Temperature, or Respiratory Rate (respiratoryRate/RR).'
    );
  }

  return {
    ...vitals,
    vitals,
    patientId,
    timestamp,
    age,
    gender,
  };
}

/**
 * Extracts and maps labs from normalized spreadsheet row or JSON
 * Supports: patientId, timestamp, wbc, creatinine, lactate.
 */
export function extractLabsFromRow(row) {
  if (!row || typeof row !== 'object') {
    throw new Error('Invalid row data provided for lab extraction.');
  }

  const labs = {};

  // WBC
  const wbc = extractNumericValue(
    row,
    ['wbc', 'whitebloodcells', 'whitebloodcell', 'whitebloodcellcount', 'leukocytes', 'wbccount', 'wbcc'],
    'White Blood Cells (WBC)',
    0.1,
    250
  );
  if (wbc !== undefined) labs.wbc = wbc;

  // Creatinine
  const creat = extractNumericValue(
    row,
    ['creatinine', 'creat', 'serumcreatinine', 'cr', 'scr'],
    'Serum Creatinine',
    0.1,
    30
  );
  if (creat !== undefined) labs.creatinine = creat;

  // Lactate
  const lac = extractNumericValue(
    row,
    ['lactate', 'lac', 'lacticacid', 'serumlactate'],
    'Blood Lactate',
    0.1,
    30
  );
  if (lac !== undefined) labs.lactate = lac;

  // Patient ID & Timestamp
  let patientId;
  const pidKeys = ['patientid', 'pid', 'mrn', 'subjectid', 'id', 'patient', 'caseid'];
  for (const k of pidKeys) {
    if (row[k] !== undefined && row[k] !== null && String(row[k]).trim() !== '') {
      patientId = String(row[k]).trim();
      break;
    }
  }

  let timestamp;
  const timeKeys = ['timestamp', 'time', 'date', 'datetime', 'recordedat', 'recordtime', 'readingtime'];
  for (const k of timeKeys) {
    if (row[k] !== undefined && row[k] !== null && String(row[k]).trim() !== '') {
      timestamp = String(row[k]).trim();
      break;
    }
  }

  if (Object.keys(labs).length === 0) {
    throw new Error(
      'No recognized lab columns found in file. Expected columns such as: WBC (wbc), Creatinine (creatinine), or Lactate (lactate).'
    );
  }

  return {
    ...labs,
    labs,
    patientId,
    timestamp,
  };
}

/**
 * Parses JSON file content for laboratory values or notes
 */
export async function parseJsonFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const parsed = JSON.parse(e.target.result);
        if (Array.isArray(parsed)) {
          if (parsed.length === 0) {
            return reject(new Error('Uploaded JSON array is empty. Please provide patient data.'));
          }
          if (parsed.length > 1) {
            return reject(new Error(`Please upload a file containing exactly one patient record. Found ${parsed.length} records.`));
          }
          const normalized = {};
          for (const [k, v] of Object.entries(parsed[0])) {
            normalized[cleanHeaderKey(k)] = v;
          }
          return resolve(normalized);
        }

        if (typeof parsed === 'object' && parsed !== null) {
          const normalized = {};
          for (const [k, v] of Object.entries(parsed)) {
            normalized[cleanHeaderKey(k)] = v;
          }
          return resolve(normalized);
        }

        reject(new Error('Invalid JSON format: expected a patient object.'));
      } catch (err) {
        reject(new Error(`Invalid JSON format: ${err.message}`));
      }
    };
    reader.onerror = () => reject(new Error('Error reading uploaded JSON file.'));
    reader.readAsText(file);
  });
}

/**
 * Parses plain text file (.txt)
 */
export async function parseTextFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (e) => resolve(e.target.result);
    reader.onerror = () => reject(new Error('Error reading uploaded text file.'));
    reader.readAsText(file);
  });
}
