// Chat Routes — Patient chat portal endpoints
const express = require('express');
const router = express.Router();
const multer = require('multer');
const path = require('path');
const { sendMessage, uploadReport, getChatHistory, getConsultation, getExplanation } = require('../controllers/chatController');
const { auth } = require('../middleware/auth');

// Multer config for file uploads
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, 'uploads/');
  },
  filename: (req, file, cb) => {
    const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
    cb(null, uniqueSuffix + path.extname(file.originalname));
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 10 * 1024 * 1024 }, // 10MB max
  fileFilter: (req, file, cb) => {
    const allowedTypes = /jpeg|jpg|png|pdf|webp/;
    const extname = allowedTypes.test(path.extname(file.originalname).toLowerCase());
    const mimetype = allowedTypes.test(file.mimetype);
    if (extname && mimetype) {
      return cb(null, true);
    }
    cb(new Error('Only PDF and image files are allowed'));
  },
});

router.post('/message', auth, sendMessage);
// upload.any() accepts ANY field name — fixes 'report', 'files', 'file', etc.
router.post('/upload', auth, upload.any(), uploadReport);
router.post('/upload-report', auth, upload.any(), uploadReport); // alias
router.post('/explain', auth, getExplanation);
router.get('/history', auth, getChatHistory);
router.get('/consultation/:id', auth, getConsultation);

module.exports = router;
