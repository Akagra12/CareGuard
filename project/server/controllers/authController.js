// Auth Controller — Register, Login, Profile
const jwt = require('jsonwebtoken');
const Patient = require('../models/Patient');
const AuditLog = require('../models/AuditLog');

// Generate JWT
const generateToken = (id) => {
  return jwt.sign({ id }, process.env.JWT_SECRET, { expiresIn: '7d' });
};

// POST /api/auth/register
const register = async (req, res) => {
  try {
    const { name, email, password, role, age, gender, phone } = req.body;

    // Check if user exists
    const existingUser = await Patient.findOne({ email });
    if (existingUser) {
      return res.status(400).json({ error: 'Email already registered' });
    }

    const user = await Patient.create({
      name,
      email,
      password,
      role: role || 'patient',
      age,
      gender,
      phone,
    });

    // Audit log
    await AuditLog.create({
      event: 'user_registered',
      patientId: user._id,
      details: { role: user.role },
    });

    const userData = {
      _id: user._id,
      name: user.name,
      email: user.email,
      role: user.role,
    };

    res.status(201).json({
      ...userData,
      user: userData,
      token: generateToken(user._id),
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// POST /api/auth/login
const login = async (req, res) => {
  try {
    const { email, password } = req.body;

    const user = await Patient.findOne({ email }).select('+password');
    if (!user) {
      return res.status(401).json({ error: 'Invalid email or password' });
    }

    const isMatch = await user.comparePassword(password);
    if (!isMatch) {
      return res.status(401).json({ error: 'Invalid email or password' });
    }

    // Audit log
    await AuditLog.create({
      event: 'user_login',
      patientId: user._id,
      performedBy: user._id,
    });

    const userData = {
      _id: user._id,
      name: user.name,
      email: user.email,
      role: user.role,
    };

    res.json({
      ...userData,
      user: userData,
      token: generateToken(user._id),
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

// GET /api/auth/profile
const getProfile = async (req, res) => {
  try {
    const user = await Patient.findById(req.user._id);
    res.json(user);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};

module.exports = { register, login, getProfile };
