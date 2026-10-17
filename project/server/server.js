const dotenv = require('dotenv');
dotenv.config();

const http = require('http');
const express = require('express');
const cors = require('cors');
const morgan = require('morgan');
const helmet = require('helmet');
const { Server } = require('socket.io');
const connectDB = require('./config/db');
const { setSocketIO } = require('./services/alertEngine');

// Connect to MongoDB
connectDB();

const app = express();
const server = http.createServer(app);

// Initialize Socket.IO with CORS
const io = new Server(server, {
  cors: {
    origin: '*',
    methods: ['GET', 'POST', 'PUT', 'DELETE'],
  },
});

// Pass Socket.IO instance to alertEngine
setSocketIO(io);
app.set('io', io);

// Socket.IO event handlers
io.on('connection', (socket) => {
  console.log(`🔌 Clinician / Nurse connected to live alert feed: ${socket.id}`);

  socket.on('join_ward', (ward) => {
    const room = ward || 'icu_ward';
    socket.join(room);
    console.log(`Socket ${socket.id} subscribed to room: ${room}`);
  });

  socket.on('disconnect', () => {
    console.log(`🔌 Client disconnected from live feed: ${socket.id}`);
  });
});

// Middleware
app.use(helmet());
app.use(cors());
app.use(morgan('dev'));
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true }));

// Static uploads folder
app.use('/uploads', express.static('uploads'));

// Routes
app.use('/api/auth', require('./routes/authRoutes'));
app.use('/api/chat', require('./routes/chatRoutes'));
app.use('/api/dashboard', require('./routes/dashboardRoutes'));
app.use('/api/alerts', require('./routes/alertRoutes'));

// Health check
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'careguard-backend',
    version: '2.0.0',
    socket_connected: io.engine.clientsCount,
    timestamp: new Date()
  });
});

// Error handler
app.use((err, req, res, next) => {
  console.error('[ServerError]', err.stack || err.message);
  res.status(500).json({ error: 'Server error', message: err.message });
});

const PORT = process.env.PORT || 5000;
server.listen(PORT, () => {
  console.log(`🏥 CareGuard AI Server running on port ${PORT} with real-time Socket.IO`);
});

module.exports = { app, server, io };
