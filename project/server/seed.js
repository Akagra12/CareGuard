// HealthGuard AI — Database Seeder
const mongoose = require('mongoose');
const dotenv = require('dotenv');
dotenv.config();

const Patient = require('./models/Patient');
const Consultation = require('./models/Consultation');
const Alert = require('./models/Alert');

const seedData = async () => {
  try {
    const uri = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/healthguard';
    await mongoose.connect(uri);
    console.log('Connected to MongoDB for seeding...');

    // Clean existing demo users
    await Patient.deleteMany({ email: { $in: ['demo.patient@healthguard.ai', 'demo.doctor@healthguard.ai', 'patient.marcus@healthguard.ai', 'patient.elena@healthguard.ai'] } });

    // Create Patient Demo
    const patientUser = await Patient.create({
      name: 'John Doe',
      email: 'demo.patient@healthguard.ai',
      password: 'Demo@1234',
      role: 'patient',
      age: 42,
      gender: 'male',
      phone: '+1 555-0199',
      medicalHistory: [{ condition: 'Mild Hypertension', status: 'chronic' }],
    });

    // Create Doctor / Clinician Demo
    const doctorUser = await Patient.create({
      name: 'Dr. Sarah Jenkins',
      email: 'demo.doctor@healthguard.ai',
      password: 'Demo@1234',
      role: 'clinician',
      age: 38,
      gender: 'female',
      phone: '+1 555-0120',
    });

    // Create Additional sample patients
    const patient2 = await Patient.create({
      name: 'Marcus Vance',
      email: 'patient.marcus@healthguard.ai',
      password: 'Demo@1234',
      role: 'patient',
      age: 64,
      gender: 'male',
    });

    const patient3 = await Patient.create({
      name: 'Elena Rostova',
      email: 'patient.elena@healthguard.ai',
      password: 'Demo@1234',
      role: 'patient',
      age: 29,
      gender: 'female',
    });

    // Seed a consultation for Marcus (Critical / High sepsis alert)
    await Consultation.create({
      patientId: patient2._id,
      messages: [
        { role: 'user', content: 'High fever 39.2C, rapid heart rate, severe shivering' },
        { role: 'ai', content: 'Urgent medical evaluation needed. Symptoms and vitals indicate high probability of early sepsis.' },
      ],
      extractedData: {
        vitals: { heartRate: 118, bpSystolic: 88, bpDiastolic: 54, temp: 39.2, spo2: 91, respRate: 24 },
        labs: { wbc: 16.4, lactate: 3.2, creatinine: 1.8 },
      },
      riskPrediction: {
        score: 0.84,
        level: 'critical',
        confidence: 0.91,
        model: 'xgboost_baseline_v1',
      },
      shapExplanation: [
        { feature: 'heartRate', importance: 0.32, value: 118, impact: 'increases' },
        { feature: 'temp', importance: 0.28, value: 39.2, impact: 'increases' },
        { feature: 'bpSystolic', importance: 0.22, value: 88, impact: 'increases' },
      ],
      status: 'active',
    });

    // Seed alert for clinician dashboard
    await Alert.create({
      patientId: patient2._id,
      severity: 'critical',
      riskScore: 0.84,
      message: 'Sepsis alert: Heart Rate > 110, SBP < 90 mmHg, Temp > 39.0°C',
      acknowledged: false,
    });

    console.log('✅ Demo accounts seeded successfully:');
    console.log('   - Patient: demo.patient@healthguard.ai / Demo@1234');
    console.log('   - Doctor:  demo.doctor@healthguard.ai / Demo@1234');
    process.exit(0);
  } catch (err) {
    console.error('Seeding error:', err);
    process.exit(1);
  }
};

seedData();
