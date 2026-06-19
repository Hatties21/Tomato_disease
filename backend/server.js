/**
 * Tomato Disease Detection Backend Server
 * 
 * Node.js + Express backend cho hệ thống chẩn đoán bệnh cây cà chua
 * 
 * Features:
 * - Chẩn đoán bệnh cà chua từ ảnh lá
 * - Lưu trữ lịch sử chẩn đoán
 * - Quản lý khuyến nghị điều trị
 * - MongoDB Atlas integration
 * - Health monitoring
 */

const express = require('express');
const cors = require('cors');
const mongoose = require('mongoose');
const path = require('path');
require('dotenv').config();

// Import logging và monitoring
const { logger } = require('./logging/winston_logger');
const { register: metricsRegister } = require('./monitoring/prometheus_metrics');

// Import database config
const { connectDatabase } = require('./config/database');

const app = express();

// ========== Middleware Setup ==========

// CORS - Allow frontend access
const corsOptions = {
  origin: process.env.FRONTEND_URL || 'http://localhost:3000',
  credentials: true,
  optionsSuccessStatus: 200
};
app.use(cors(corsOptions));

// Body parsers
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Serve static files (uploaded images, heatmaps)
app.use('/uploads', express.static(path.join(__dirname, 'uploads')));

// Request logging middleware
app.use((req, res, next) => {
  const startTime = Date.now();
  
  res.on('finish', () => {
    const duration = Date.now() - startTime;
    logger.info(`${req.method} ${req.path}`, {
      method: req.method,
      path: req.path,
      status: res.statusCode,
      duration: `${duration}ms`,
      ip: req.ip
    });
  });
  
  next();
});

// ========== Database Connection ==========

const mongoUri = process.env.MONGODB_URI || 'mongodb://localhost:27017/tomato_disease';

if (require.main === module) {
  connectDatabase(mongoUri)
  .then(() => {
    logger.info('✓ MongoDB connected successfully');
  })
  .catch((err) => {
    logger.error('✗ MongoDB connection failed:', err);
    // Continue running without database (graceful degradation)
  });
}

// ========== Routes ==========

// Health check endpoint
app.get('/health', (req, res) => {
  const dbStatus = mongoose.connection.readyState === 1 ? 'connected' : 'disconnected';
  
  res.json({
    status: 'healthy',
    state: 'ok',
    service: 'tomato-disease-backend',
    timestamp: new Date().toISOString(),
    uptime: process.uptime(),
    database: dbStatus,
    features: [
      'Chẩn đoán bệnh cà chua',
      'Lưu trữ lịch sử',
      'Khuyến nghị điều trị',
      'Grad-CAM heatmaps'
    ]
  });
});

// Prometheus metrics endpoint
app.get('/metrics', async (req, res) => {
  try {
    res.set('Content-Type', metricsRegister.contentType);
    const metrics = await metricsRegister.metrics();
    res.end(metrics);
  } catch (err) {
    logger.error('Error generating metrics:', err);
    res.status(500).end();
  }
});

// API Routes
const authRoutes = require('./routes/auth');
const tomatoRoutes = require('./routes/tomato');
app.use('/api/auth', authRoutes);
app.use('/api/tomato', tomatoRoutes);

// Root endpoint
app.get('/', (req, res) => {
  res.json({
    message: 'Tomato Disease Detection API',
    version: '1.0.0',
    endpoints: {
      health: 'GET /health',
      metrics: 'GET /metrics',
      diagnose: 'POST /api/tomato/diagnose',
      history: 'GET /api/tomato/history/:userId',
      statistics: 'GET /api/tomato/statistics',
      recommendations: 'GET /api/tomato/recommendations'
    },
    documentation: 'https://github.com/yourusername/tomato-disease-detection'
  });
});

// ========== Error Handling ==========

// 404 handler
app.use((req, res) => {
  res.status(404).json({
    success: false,
    error: {
      code: 'NOT_FOUND',
      message: 'Endpoint không tồn tại',
      path: req.path,
      timestamp: new Date().toISOString()
    }
  });
});

// Global error handler
app.use((err, req, res, next) => {
  logger.error('Unhandled error:', {
    error: err.message,
    stack: err.stack,
    path: req.path,
    method: req.method
  });
  
  res.status(err.status || 500).json({
    success: false,
    error: {
      code: err.code || 'INTERNAL_ERROR',
      message: err.message || 'Lỗi server nội bộ',
      details: process.env.NODE_ENV === 'development' ? err.stack : undefined,
      timestamp: new Date().toISOString()
    }
  });
});

// ========== Server Startup ==========

const PORT = process.env.PORT || 5000;

let server = null;

function startServer() {
  server = app.listen(PORT, () => {
  console.log('='.repeat(70));
  console.log('🍅 Tomato Disease Detection Backend Server');
  console.log('='.repeat(70));
  console.log(`📡 Server đang chạy trên port ${PORT}`);
  console.log(`🏥 Health check: http://localhost:${PORT}/health`);
  console.log(`📊 Metrics: http://localhost:${PORT}/metrics`);
  console.log('');
  console.log('📋 API Endpoints:');
  console.log(`   • POST /api/tomato/diagnose - Chẩn đoán bệnh cà chua`);
  console.log(`   • GET  /api/tomato/history/:userId - Lịch sử chẩn đoán`);
  console.log(`   • GET  /api/tomato/statistics - Thống kê`);
  console.log(`   • GET  /api/tomato/recommendations - Danh sách khuyến nghị`);
  console.log('');
  console.log('✨ Features:');
  console.log('   • 10 loại bệnh cà chua');
  console.log('   • Grad-CAM heatmaps');
  console.log('   • MongoDB Atlas storage');
  console.log('   • Khuyến nghị điều trị bằng tiếng Việt');
  console.log('   • Performance monitoring');
  console.log('');
  console.log(`🗄️  Database: ${mongoose.connection.readyState === 1 ? 'Connected' : 'Disconnected'}`);
  console.log(`🌍 Environment: ${process.env.NODE_ENV || 'development'}`);
  console.log('='.repeat(70));
  
  logger.info('Server started successfully', {
    port: PORT,
    environment: process.env.NODE_ENV || 'development',
    database: mongoose.connection.readyState === 1 ? 'connected' : 'disconnected'
  });
  });

  return server;
}

if (require.main === module) {
  startServer();
}

// Graceful shutdown
process.on('SIGTERM', () => {
  logger.info('SIGTERM signal received: closing HTTP server');
  
  mongoose.connection.close(false, () => {
    logger.info('MongoDB connection closed');
    process.exit(0);
  });
});

process.on('SIGINT', () => {
  logger.info('SIGINT signal received: closing HTTP server');
  
  mongoose.connection.close(false, () => {
    logger.info('MongoDB connection closed');
    process.exit(0);
  });
});

module.exports = app;
module.exports.startServer = startServer;
