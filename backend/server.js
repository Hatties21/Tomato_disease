// server.js
// Node.js backend for Health Prediction App with Python-CLI integration (synchronous call)

const express = require('express');
const mongoose = require('mongoose');
const session = require('express-session');
const MongoStore = require('connect-mongo');
const bcrypt = require('bcrypt');
const cors = require('cors');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const ExcelJS = require('exceljs');
const { spawn } = require('child_process');
const { createServer } = require('http');
const { Server } = require('socket.io');
require('dotenv').config();

const app = express();
const httpServer = createServer(app);

// CORS setup for React frontend
const corsOptions = {
  origin: process.env.FRONTEND_URL || 'http://localhost:3000',
  credentials: true
};
app.use(cors(corsOptions));

// Socket.io setup with CORS
const io = new Server(httpServer, {
  cors: corsOptions
});

// Body parsers
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// MongoDB connection and session store
mongoose.connect(process.env.MONGO_URI || 'mongodb://localhost:27017/health_app', {
  useNewUrlParser: true,
  useUnifiedTopology: true
});
const db = mongoose.connection;
db.on('connected', () => console.log('✅ MongoDB connected'));
db.on('error', err => console.error('❌ MongoDB error:', err));

// ✅ Validate SESSION_SECRET (CRITICAL SECURITY)
const SESSION_SECRET = process.env.SESSION_SECRET;
if (!SESSION_SECRET) {
  if (process.env.NODE_ENV === 'production') {
    console.error('❌ FATAL: SESSION_SECRET environment variable is required in production!');
    process.exit(1);
  } else {
    console.warn('⚠️ WARNING: SESSION_SECRET not set. Using default for development only.');
  }
}

// ✅ Session config (đã fix sameSite/secure)
app.use(session({
  secret: SESSION_SECRET || 'dev_secret_change_in_production',
  resave: false,
  saveUninitialized: false,
  store: MongoStore.create({
    mongoUrl: process.env.MONGO_URI || 'mongodb://localhost:27017/health_app'
  }),
  cookie: {
    secure: process.env.NODE_ENV === 'production', // HTTPS prod
    httpOnly: true,
    sameSite: process.env.NODE_ENV === 'production' ? 'none' : 'lax',
    maxAge: 24 * 60 * 60 * 1000
  }
}));

// ========== Mongoose schemas ==========
const User = mongoose.model('User', new mongoose.Schema({
  username: { type: String, unique: true },
  password: String,
  name: String,
  role: { 
    type: String, 
    enum: ['patient', 'doctor', 'admin'], 
    default: 'patient' 
  },
  // Thông tin cơ bản
  email: String,
  phone: String,
  dateOfBirth: Date,
  gender: { type: String, enum: ['male', 'female', 'other'] },
  address: String,
  
  // Thông tin cho Doctor
  specialization: String, // "Cardiology", "General", etc.
  licenseNumber: String,
  assignedPatients: [{ type: mongoose.Schema.Types.ObjectId, ref: 'Patient' }],
  
  // Trạng thái
  isActive: { type: Boolean, default: true },
  isVerified: { type: Boolean, default: false }, // Doctor cần verify
  lastLogin: Date
}, { timestamps: true }));

const Patient = mongoose.model('Patient', new mongoose.Schema({
  mrn: String,
  name: String,
  sex: { type: String, enum: ['M','F','O'], default: 'O' },
  dob: Date,
  createdBy: { type: mongoose.Schema.Types.ObjectId, ref: 'User' }
}, { timestamps: true }));

const Encounter = mongoose.model('Encounter', new mongoose.Schema({
  patient: { type: mongoose.Schema.Types.ObjectId, ref: 'Patient' },
  note: String,
  parsedFields: mongoose.Schema.Types.Mixed
}, { timestamps: true }));

const Document = mongoose.model('Document', new mongoose.Schema({
  encounter: { type: mongoose.Schema.Types.ObjectId, ref: 'Encounter' },
  filename: String,
  mimeType: String,
  storagePath: String,
  ocrText: String,
  parsedJSON: mongoose.Schema.Types.Mixed
}, { timestamps: true }));

const Prediction = mongoose.model('Prediction', new mongoose.Schema({
  user: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
  patient: { type: mongoose.Schema.Types.ObjectId, ref: 'Patient' },
  encounter: { type: mongoose.Schema.Types.ObjectId, ref: 'Encounter' },
  timestamp: { type: Date, default: Date.now },
  
  // AI Predictions
  inputData: mongoose.Schema.Types.Mixed,
  results: mongoose.Schema.Types.Mixed, // AI predictions
  aiSuggestion: String,
  
  // Doctor Review
  status: { 
    type: String, 
    enum: ['pending_review', 'confirmed', 'adjusted', 'rejected'],
    default: 'pending_review'
  },
  reviewedBy: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
  reviewDate: Date,
  doctorNotes: String,
  finalDiagnosis: mongoose.Schema.Types.Mixed,
  
  // Treatment Plan
  prescription: String,
  followUpDate: Date,
  recommendedTests: [String],
  
  // Consultation
  consultationRequested: { type: Boolean, default: false },
  urgency: { type: String, enum: ['low', 'medium', 'high'] }
}));

const DoctorNote = mongoose.model('DoctorNote', new mongoose.Schema({
  patient: { type: mongoose.Schema.Types.ObjectId, ref: 'Patient' },
  doctor: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
  prediction: { type: mongoose.Schema.Types.ObjectId, ref: 'Prediction' },
  
  noteType: { 
    type: String, 
    enum: ['consultation', 'follow_up', 'prescription', 'general'],
    default: 'general'
  },
  content: String,
  prescription: String,
  attachments: [String],
  isPrivate: { type: Boolean, default: false }
}, { timestamps: true }));

const ConsultationRequest = mongoose.model('ConsultationRequest', new mongoose.Schema({
  patient: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
  assignedDoctor: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
  prediction: { type: mongoose.Schema.Types.ObjectId, ref: 'Prediction' },
  
  urgency: { 
    type: String, 
    enum: ['low', 'medium', 'high'],
    default: 'medium'
  },
  message: String,
  symptoms: [String],
  
  status: { 
    type: String, 
    enum: ['pending', 'in_progress', 'completed', 'cancelled'],
    default: 'pending'
  },
  
  response: {
    doctor: { type: mongoose.Schema.Types.ObjectId, ref: 'User' },
    responseDate: Date,
    message: String,
    actions: [String]
  }
}, { timestamps: true }));

const Notification = mongoose.model('Notification', new mongoose.Schema({
  recipient: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  type: { 
    type: String, 
    enum: ['prediction_created', 'prediction_reviewed', 'consultation_requested', 'consultation_responded'],
    required: true
  },
  title: { type: String, required: true },
  message: { type: String, required: true },
  link: String, // URL to navigate to
  relatedPrediction: { type: mongoose.Schema.Types.ObjectId, ref: 'Prediction' },
  relatedConsultation: { type: mongoose.Schema.Types.ObjectId, ref: 'ConsultationRequest' },
  isRead: { type: Boolean, default: false },
  readAt: Date
}, { timestamps: true }));

// ========== Socket.io Connection Management ==========
const userSockets = new Map(); // userId -> socketId mapping

io.on('connection', (socket) => {
  console.log('🔌 Socket connected:', socket.id);
  
  // User authentication via socket
  socket.on('authenticate', (userId) => {
    if (userId) {
      userSockets.set(userId.toString(), socket.id);
      socket.userId = userId.toString();
      console.log(`✅ User ${userId} authenticated on socket ${socket.id}`);
    }
  });
  
  socket.on('disconnect', () => {
    if (socket.userId) {
      userSockets.delete(socket.userId);
      console.log(`❌ User ${socket.userId} disconnected`);
    }
  });
});

// Helper function to emit notification to specific user
function emitNotificationToUser(userId, notification) {
  const socketId = userSockets.get(userId.toString());
  if (socketId) {
    io.to(socketId).emit('notification', notification);
    console.log(`📨 Notification sent to user ${userId}`);
  }
}

// Helper function to create and emit notification
async function createAndEmitNotification(recipientId, type, title, message, link, relatedData = {}) {
  try {
    const notification = await Notification.create({
      recipient: recipientId,
      type,
      title,
      message,
      link,
      ...relatedData
    });
    
    // Emit to user if online
    emitNotificationToUser(recipientId, {
      id: notification._id.toString(),
      type: notification.type,
      title: notification.title,
      message: notification.message,
      link: notification.link,
      createdAt: notification.createdAt,
      isRead: false
    });
    
    return notification;
  } catch (err) {
    console.error('❌ Error creating notification:', err);
  }
}

// ========== Auth middleware ==========
function isAuth(req, res, next) {
  if (req.session.userId) return next();
  return res.status(401).json({ error: 'Not authenticated' });
}

// ========== Role-based Authorization Middleware ==========
async function attachUser(req, res, next) {
  if (req.session.userId) {
    try {
      const user = await User.findById(req.session.userId).select('-password');
      if (user) {
        req.user = user;
      }
    } catch (err) {
      console.error('Error attaching user:', err);
    }
  }
  next();
}

function requireRole(...allowedRoles) {
  return (req, res, next) => {
    if (!req.user) {
      return res.status(401).json({ error: 'Not authenticated' });
    }
    if (!allowedRoles.includes(req.user.role)) {
      return res.status(403).json({ 
        error: 'Forbidden', 
        message: `This action requires one of these roles: ${allowedRoles.join(', ')}` 
      });
    }
    next();
  };
}

// ========== File upload middleware ==========
const upload = multer(); // cho /diagnose (đơn file xray_image)
const uploadRecords = multer({ storage: multer.memoryStorage() });

// ========== Auth routes ==========
app.post('/register', async (req, res) => {
  const { username, password, name, email, role } = req.body;
  if (!username || !password || !name) {
    return res.status(400).json({ error: 'Thiếu thông tin bắt buộc' });
  }
  
  // ✅ Validate password strength
  if (password.length < 8) {
    return res.status(400).json({ error: 'Mật khẩu phải có ít nhất 8 ký tự' });
  }
  
  const hasUpperCase = /[A-Z]/.test(password);
  const hasLowerCase = /[a-z]/.test(password);
  const hasNumber = /[0-9]/.test(password);
  const hasSpecialChar = /[!@#$%^&*(),.?":{}|<>]/.test(password);
  
  if (!hasUpperCase || !hasLowerCase || !hasNumber || !hasSpecialChar) {
    return res.status(400).json({ 
      error: 'Mật khẩu phải chứa chữ hoa, chữ thường, số và ký tự đặc biệt' 
    });
  }
  
  // ✅ Validate email format if provided
  if (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    return res.status(400).json({ error: 'Email không hợp lệ' });
  }
  
  try {
    const hash = await bcrypt.hash(password, 10);
    const newUser = await User.create({ 
      username, 
      password: hash, 
      name,
      email,
      role: role || 'patient', // default patient
      isVerified: (role === 'patient') // patient auto-verified, doctor needs approval
    });
    res.json({ 
      message: 'Đăng ký thành công',
      role: newUser.role,
      needsVerification: !newUser.isVerified
    });
  } catch (err) {
    console.error(err);
    if (err.code === 11000) {
      res.status(400).json({ error: 'Tên đăng nhập đã tồn tại' });
    } else {
      res.status(400).json({ error: 'Lỗi đăng ký tài khoản' });
    }
  }
});

app.post('/login', async (req, res) => {
  const { username, password } = req.body;
  const user = await User.findOne({ username });
  if (!user) return res.status(400).json({ error: 'Invalid credentials' });
  
  // Check if account is active
  if (!user.isActive) {
    return res.status(403).json({ error: 'Account is deactivated' });
  }
  
  // Check if doctor is verified
  if (user.role === 'doctor' && !user.isVerified) {
    return res.status(403).json({ error: 'Doctor account pending verification' });
  }
  
  const match = await bcrypt.compare(password, user.password);
  if (!match) return res.status(400).json({ error: 'Invalid credentials' });
  
  // Update last login
  user.lastLogin = new Date();
  await user.save();
  
  req.session.userId   = user._id;
  req.session.userName = user.name;
  req.session.userRole = user.role;
  
  res.json({ 
    message: 'Login successful', 
    name: user.name,
    role: user.role,
    userId: user._id
  });
});

app.post('/logout', (req, res) => {
  req.session.destroy(err => {
    if (err) return res.status(500).json({ error: 'Logout failed' });
    res.clearCookie('connect.sid');
    res.json({ message: 'Logout successful' });
  });
});

app.get('/api/check-session', (req, res) => {
  return req.session.userId ? res.sendStatus(200) : res.sendStatus(401);
});

app.get('/api/me', isAuth, async (req, res) => {
  try {
    const user = await User.findById(req.session.userId).select('-password');
    if (!user) {
      return res.status(404).json({ error: 'User not found' });
    }
    res.json({ 
      id: user._id,
      name: user.name,
      username: user.username,
      email: user.email,
      role: user.role,
      phone: user.phone,
      dateOfBirth: user.dateOfBirth,
      gender: user.gender,
      address: user.address,
      specialization: user.specialization,
      licenseNumber: user.licenseNumber,
      isVerified: user.isVerified
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Update profile endpoint
app.put('/api/profile/update', isAuth, async (req, res) => {
  try {
    const { name, email, phone, dateOfBirth, gender, address, specialization, licenseNumber } = req.body;
    
    // Validation
    if (!name || name.trim() === '') {
      return res.status(400).json({ error: 'Tên không được để trống' });
    }

    // Email validation if provided
    if (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      return res.status(400).json({ error: 'Email không hợp lệ' });
    }

    // Phone validation if provided
    if (phone && !/^[0-9]{10,11}$/.test(phone)) {
      return res.status(400).json({ error: 'Số điện thoại không hợp lệ (10-11 chữ số)' });
    }

    const user = await User.findById(req.session.userId);
    if (!user) {
      return res.status(404).json({ error: 'Không tìm thấy người dùng' });
    }

    // Update fields
    user.name = name.trim();
    if (email) user.email = email.trim().toLowerCase();
    if (phone) user.phone = phone.trim();
    if (dateOfBirth) user.dateOfBirth = new Date(dateOfBirth);
    if (gender) user.gender = gender;
    if (address) user.address = address.trim();
    
    // Doctor-specific fields
    if (user.role === 'doctor') {
      if (specialization) user.specialization = specialization.trim();
      if (licenseNumber) user.licenseNumber = licenseNumber.trim();
    }

    await user.save();

    res.json({
      success: true,
      message: 'Cập nhật thông tin thành công',
      name: user.name,
      email: user.email
    });
  } catch (err) {
    console.error('Update profile error:', err);
    res.status(500).json({ error: 'Có lỗi xảy ra khi cập nhật thông tin' });
  }
});

// Change password endpoint
app.post('/api/profile/change-password', isAuth, async (req, res) => {
  try {
    const { currentPassword, newPassword } = req.body;
    
    // Validation
    if (!currentPassword || !newPassword) {
      return res.status(400).json({ error: 'Vui lòng điền đầy đủ thông tin' });
    }

    if (newPassword.length < 8) {
      return res.status(400).json({ error: 'Mật khẩu mới phải có ít nhất 8 ký tự' });
    }

    // Password strength validation
    const hasUpperCase = /[A-Z]/.test(newPassword);
    const hasLowerCase = /[a-z]/.test(newPassword);
    const hasNumber = /[0-9]/.test(newPassword);
    const hasSpecialChar = /[!@#$%^&*(),.?":{}|<>]/.test(newPassword);

    if (!hasUpperCase || !hasLowerCase || !hasNumber || !hasSpecialChar) {
      return res.status(400).json({ 
        error: 'Mật khẩu mới phải có chữ hoa, chữ thường, số và ký tự đặc biệt' 
      });
    }

    if (currentPassword === newPassword) {
      return res.status(400).json({ error: 'Mật khẩu mới không được trùng với mật khẩu hiện tại' });
    }

    const user = await User.findById(req.session.userId);
    if (!user) {
      return res.status(404).json({ error: 'Không tìm thấy người dùng' });
    }

    // Verify current password
    const isPasswordValid = await bcrypt.compare(currentPassword, user.password);
    if (!isPasswordValid) {
      return res.status(401).json({ error: 'Mật khẩu hiện tại không đúng' });
    }

    // Hash and save new password
    const hashedPassword = await bcrypt.hash(newPassword, 10);
    user.password = hashedPassword;
    await user.save();

    // Destroy session to force re-login
    req.session.destroy((err) => {
      if (err) {
        console.error('Session destroy error:', err);
      }
    });

    res.json({
      success: true,
      message: 'Đổi mật khẩu thành công. Vui lòng đăng nhập lại.'
    });
  } catch (err) {
    console.error('Change password error:', err);
    res.status(500).json({ error: 'Có lỗi xảy ra khi đổi mật khẩu' });
  }
});

// ========== Data Normalization Helper ==========
/**
 * Normalize payload for ML service
 * - Convert string numbers to actual numbers
 * - Derive Age from patient DOB if not provided
 * - Map Gender from patient sex if not provided
 * - Validate required fields
 * 
 * @param {Object} rawPayload - Raw payload from request
 * @param {Object} patient - Patient object (optional, for deriving Age/Gender)
 * @returns {Object} Normalized payload
 * @throws {Error} If required fields are missing or invalid
 */
function normalizePayloadForML(rawPayload, patient = null) {
  const payload = {};
  
  // Convert all string numbers to actual numbers
  Object.entries(rawPayload).forEach(([key, value]) => {
    if (value === '' || value === undefined || value === null) {
      return; // Skip empty values
    }
    
    // Try to convert to number
    const numValue = parseFloat(value);
    if (!isNaN(numValue)) {
      payload[key] = numValue;
    } else {
      payload[key] = value; // Keep as string (for categorical)
    }
  });
  
  // Ensure Age is present
  if (payload.Age === undefined && patient?.dob) {
    const years = Math.floor(
      (Date.now() - new Date(patient.dob).getTime()) / (365.25 * 24 * 3600 * 1000)
    );
    if (years < 0 || years > 150) {
      throw new Error(`Tuổi không hợp lệ: ${years}. Vui lòng kiểm tra ngày sinh.`);
    }
    payload.Age = years;
    console.log(`✓ Calculated Age from DOB: ${years}`);
  }
  
  // Ensure Gender is present and correctly mapped
  if (payload.Gender === undefined && patient?.sex) {
    const sex = patient.sex.toUpperCase();
    if (sex === 'F') {
      payload.Gender = 0;
    } else if (sex === 'M') {
      payload.Gender = 1;
    } else {
      // Default to Male for 'O' (Other)
      payload.Gender = 1;
      console.warn(`⚠️ Patient has unknown sex: ${sex}, defaulting to Male (Gender=1)`);
    }
    console.log(`✓ Mapped Gender from sex '${sex}': ${payload.Gender}`);
  }
  
  // Validate required fields
  if (payload.Age === undefined) {
    throw new Error('Thiếu thông tin tuổi (Age). Vui lòng cung cấp tuổi hoặc ngày sinh.');
  }
  if (payload.Gender === undefined) {
    throw new Error('Thiếu thông tin giới tính (Gender). Vui lòng cung cấp giới tính.');
  }
  
  // Validate Age range
  if (payload.Age < 0 || payload.Age > 150) {
    throw new Error(`Tuổi không hợp lệ: ${payload.Age}. Tuổi phải từ 0-150.`);
  }
  
  // Validate Gender value
  if (payload.Gender !== 0 && payload.Gender !== 1) {
    throw new Error(`Giới tính không hợp lệ: ${payload.Gender}. Giá trị phải là 0 (Nữ) hoặc 1 (Nam).`);
  }
  
  console.log(`✓ Payload normalized: Age=${payload.Age}, Gender=${payload.Gender}`);
  return payload;
}

// ========== Python spawn helpers (ASYNC) ==========
function runOcrPython(filePath, lang = 'vie') {
  return new Promise((resolve, reject) => {
    const script = path.join(__dirname, '../ml_service/extract.py');
    const python = process.env.PYTHON_PATH || 'python';
    const proc = spawn(python, [script]);
    
    let stdout = '';
    let stderr = '';
    
    proc.stdin.write(JSON.stringify({ file_path: filePath, lang }));
    proc.stdin.end();
    
    proc.stdout.on('data', chunk => stdout += chunk.toString());
    proc.stderr.on('data', chunk => stderr += chunk.toString());
    
    proc.on('close', code => {
      if (code !== 0) {
        console.error('OCR stderr:', stderr);
        resolve({ text: '' });
      } else {
        try {
          resolve(JSON.parse(stdout.trim()));
        } catch (e) {
          console.error('OCR JSON parse error:', e);
          resolve({ text: '' });
        }
      }
    });
    
    proc.on('error', err => {
      console.error('OCR spawn error:', err);
      resolve({ text: '' });
    });
  });
}

function runParseFields(text) {
  return new Promise((resolve, reject) => {
    const script = path.join(__dirname, '../ml_service/parse_fields.py');
    const python = process.env.PYTHON_PATH || 'python';
    const proc = spawn(python, [script]);
    
    let stdout = '';
    let stderr = '';
    
    proc.stdin.write(JSON.stringify({ text, lang: 'vi' }));
    proc.stdin.end();
    
    proc.stdout.on('data', chunk => stdout += chunk.toString());
    proc.stderr.on('data', chunk => stderr += chunk.toString());
    
    proc.on('close', code => {
      if (code !== 0) {
        console.error('Parser stderr:', stderr);
        resolve({ fields: {}, warnings: ['Parser error'] });
      } else {
        try {
          resolve(JSON.parse(stdout.trim()));
        } catch (e) {
          console.error('Parser JSON parse error:', e);
          resolve({ fields: {}, warnings: ['Parser JSON error'] });
        }
      }
    });
    
    proc.on('error', err => {
      console.error('Parser spawn error:', err);
      resolve({ fields: {}, warnings: ['Parser spawn error'] });
    });
  });
}

function enrichParsedFieldsWithPatient(fields, patient) {
  const out = { ...(fields || {}) };
  
  // Derive Age from DOB if missing
  if (out.Age === undefined && patient?.dob) {
    const birth = new Date(patient.dob);
    if (!Number.isNaN(birth.getTime())) {
      const age = Math.floor((Date.now() - birth.getTime()) / (365.25 * 24 * 3600 * 1000));
      if (age >= 0 && age < 150) {
        out.Age = age;
      }
    }
  }
  
  // Derive Gender from patient sex if missing
  if (out.Gender === undefined && patient?.sex) {
    const sex = (patient.sex || '').toUpperCase();
    if (sex === 'F') out.Gender = 0;
    else if (sex === 'M') out.Gender = 1;
  }
  
  return out;
}

/** Gọi Python local (spawn) - fallback khi ML service không khả dụng */
function runPredictLocal(payload) {
  return new Promise((resolve, reject) => {
    const script = path.join(__dirname, '../ml_service/predict.py');
    const python = process.env.PYTHON_PATH || 'python';
    const proc = spawn(python, [script]);
    
    let stdout = '';
    let stderr = '';
    
    proc.stdin.write(JSON.stringify(payload));
    proc.stdin.end();
    
    proc.stdout.on('data', chunk => stdout += chunk.toString());
    proc.stderr.on('data', chunk => stderr += chunk.toString());
    
    proc.on('close', code => {
      if (code !== 0) {
        console.error('Prediction stderr:', stderr);
        reject(new Error('Prediction error'));
      } else {
        try {
          resolve(JSON.parse(stdout.trim()));
        } catch (e) {
          console.error('Prediction JSON parse error:', e);
          reject(new Error('Invalid JSON from Python'));
        }
      }
    });
    
    proc.on('error', err => {
      console.error('Prediction spawn error:', err);
      reject(err);
    });
  });
}

/** Thử gọi ML service (HTTP); nếu fail sẽ fallback sang Python local */
async function runPredict(payload) {
  const mlBase = process.env.ML_SERVICE_URL;
  const hasFetch = typeof fetch !== 'undefined';

  // Ưu tiên ML service nếu được cấu hình và có fetch
  if (mlBase && hasFetch) {
    const controller = new AbortController();
    const timeoutMs = Number(process.env.ML_SERVICE_TIMEOUT || 60000);
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const url = mlBase.replace(/\/$/, '') + '/predict';
      const resp = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal
      });
      clearTimeout(timeout);

      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(`ML service error ${resp.status}: ${text}`);
      }
      const data = await resp.json();
      console.log('✓ ML service responded');
      return data;
    } catch (err) {
      clearTimeout(timeout);
      console.error('⚠️ ML service call failed, fallback to local spawn:', err.message || err);
    }
  } else if (mlBase && !hasFetch) {
    console.warn('⚠️ ML_SERVICE_URL được đặt nhưng Node không có fetch; fallback sang spawn.');
  }

  // Fallback
  return runPredictLocal(payload);
}

// ========== Diagnose endpoint ==========
app.post('/diagnose', isAuth, upload.single('xray_image'), async (req, res) => {
  try {
    let payload;
    let savedXrayPath = null;
    
    // Handle X-ray image if provided
    if (req.file) {
      const uploadsDir = path.join(__dirname, 'uploads', 'xrays');
      if (!fs.existsSync(uploadsDir)) {
        fs.mkdirSync(uploadsDir, { recursive: true });
      }
      const imgPath = path.join(uploadsDir, `${Date.now()}_${req.file.originalname}`);
      fs.writeFileSync(imgPath, req.file.buffer);
      savedXrayPath = imgPath;
    }
    
    // Normalize payload
    try {
      payload = normalizePayloadForML(req.body);
      if (savedXrayPath) {
        payload.xray_path = savedXrayPath;
      }
      console.log('✓ Normalized payload for ML service:', Object.keys(payload));
    } catch (normError) {
      console.error('❌ Normalization error:', normError.message);
      return res.status(400).json({
        error: 'Dữ liệu đầu vào không hợp lệ',
        details: normError.message
      });
    }
    
    // Call ML service
    let result;
    try {
      console.log('→ Calling ML service with payload...');
      result = await runPredict(payload);
      console.log('✓ ML service returned results');
    } catch (mlError) {
      console.error('❌ ML Service error:', mlError);
      return res.status(500).json({
        error: 'Lỗi dịch vụ dự đoán',
        details: mlError.message,
        suggestion: 'Vui lòng kiểm tra xem các ML models đã được train chưa. Chạy: python train_all_models.py'
      });
    }
    
    // Handle ML service errors
    if (result.error) {
      console.error('❌ ML service returned error:', result.error);
      return res.status(500).json({
        error: 'Dự đoán thất bại',
        details: result.error,
        action: result.action || 'Vui lòng liên hệ quản trị viên'
      });
    }
    
    // Save prediction to database
    try {
      const prediction = await Prediction.create({
        user: req.session.userId,
        inputData: { ...payload, xray_path: savedXrayPath },
        results: result,
        status: 'pending_review',
        aiSuggestion: generateAISuggestion(result)
      });
      
      console.log('✓ Prediction saved with ID:', prediction._id);
      
      // 🔔 Notify all doctors about new prediction
      const doctors = await User.find({ role: 'doctor', isActive: true, isVerified: true });
      for (const doctor of doctors) {
        await createAndEmitNotification(
          doctor._id,
          'prediction_created',
          'Chẩn đoán mới cần xem xét',
          `Có một chẩn đoán mới từ bệnh nhân cần được xem xét`,
          `/doctor/review/${prediction._id}`,
          { relatedPrediction: prediction._id }
        );
      }
      
      // Return normalized response
      res.json({
        probabilities: result.probabilities || result,
        explanations: result.explanations || {},
        predictionId: prediction._id
      });
    } catch (dbErr) {
      console.error('⚠️ Failed to save prediction:', dbErr);
      // Still return results even if DB save fails
      res.json({
        probabilities: result.probabilities || result,
        explanations: result.explanations || {},
        warning: 'Kết quả đã được tạo nhưng không lưu vào database'
      });
    }
  } catch (err) {
    console.error('❌ Error /diagnose:', err);
    res.status(500).json({
      error: 'Lỗi server',
      details: err.message
    });
  }
});

// Helper: Tạo AI suggestion dựa trên kết quả
function generateAISuggestion(result) {
  const probs = result.probabilities || {};
  const highRiskDiseases = Object.entries(probs)
    .filter(([_, prob]) => {
      // ✅ Handle both number and object format
      const probValue = typeof prob === 'number' ? prob : null;
      return probValue !== null && probValue > 70;
    })
    .map(([disease, prob]) => {
      const probValue = typeof prob === 'number' ? prob : prob.probability;
      return `${disease} (${probValue}%)`;
    });
  
  if (highRiskDiseases.length > 0) {
    return `⚠️ High risk detected: ${highRiskDiseases.join(', ')}. Recommend urgent doctor consultation.`;
  }
  
  const mediumRiskDiseases = Object.entries(probs)
    .filter(([_, prob]) => {
      const probValue = typeof prob === 'number' ? prob : null;
      return probValue !== null && probValue > 40 && probValue <= 70;
    })
    .map(([disease, prob]) => {
      const probValue = typeof prob === 'number' ? prob : prob.probability;
      return `${disease} (${probValue}%)`;
    });
  
  if (mediumRiskDiseases.length > 0) {
    return `⚠️ Medium risk: ${mediumRiskDiseases.join(', ')}. Consider follow-up examination.`;
  }
  
  return '✅ Low risk detected. Continue routine health monitoring.';
}

// ========== History endpoint (có patientId) ==========
app.get('/history', isAuth, async (req, res) => {
  const { disease, start_date, end_date, patientId } = req.query;
  let query = { user: req.session.userId };
  if (patientId) query.patient = patientId;

  if (start_date || end_date) {
    query.timestamp = {};
    if (start_date) query.timestamp.$gte = new Date(start_date);
    if (end_date)   query.timestamp.$lte = new Date(end_date);
  }

  const docs = await Prediction.find(query)
    .populate('patient', 'name mrn')
    .sort({ timestamp: -1 });

  let rows = [];
  docs.forEach(doc => {
    const resObj = doc.results.probabilities || doc.results;
    Object.keys(resObj || {}).forEach(d => {
      if (!disease || d === disease) {
        rows.push({
          timestamp: doc.timestamp,
          disease: d,
          probability: typeof resObj[d] === 'number' ? resObj[d] : null,
          patient: doc.patient ? {
            id: doc.patient._id.toString(),
            name: doc.patient.name,
            mrn: doc.patient.mrn
          } : null
        });
      }
    });
  });

  res.json(rows);
});

// ========== Patients API ==========
app.get('/patients', isAuth, async (req, res) => {
  try {
    const patients = await Patient.find({ createdBy: req.session.userId })
      .sort({ createdAt: -1 })
      .select('name mrn dob sex');
    res.json(patients.map(p => ({
      id: p._id.toString(),
      name: p.name,
      mrn: p.mrn,
      dob: p.dob,
      sex: p.sex
    })));
  } catch (err) {
    res.status(500).json({ error: 'Cannot load patients' });
  }
});


// ========== Export Excel ==========
app.get('/export_excel', isAuth, async (req, res) => {
  const { disease, start_date, end_date } = req.query;
  let query = { user: req.session.userId };

  if (start_date || end_date) {
    query.timestamp = {};
    if (start_date) query.timestamp.$gte = new Date(start_date);
    if (end_date)   query.timestamp.$lte = new Date(end_date);
  }

  const docs = await Prediction.find(query).sort({ timestamp: -1 });

  let rows = [];
  docs.forEach(doc => {
    const resObj = doc.results.probabilities || doc.results;
    Object.keys(resObj || {}).forEach(d => {
      if (!disease || d === disease) {
        rows.push({
          timestamp: doc.timestamp,
          disease: d,
          probability: typeof resObj[d] === 'number' ? resObj[d] : null
        });
      }
    });
  });

  const workbook = new ExcelJS.Workbook();
  const worksheet = workbook.addWorksheet('Lịch sử dự đoán');
  worksheet.columns = [
    { header: 'Thời gian', key: 'timestamp', width: 25 },
    { header: 'Loại bệnh', key: 'disease', width: 20 },
    { header: 'Xác suất (%)', key: 'probability', width: 15 }
  ];
  const diseaseLabels = {
    diabetes: 'Tiểu đường',
    heart: 'Tim mạch',
    liver: 'Bệnh gan',
    lung: 'Phổi (X-ray)',
    ckd: 'Suy thận (CKD)',
    hypertension: 'Tăng huyết áp',
    stroke: 'Đột quỵ'
  };
  rows.forEach(r => {
    worksheet.addRow({
      timestamp: new Date(r.timestamp).toLocaleString('vi-VN'),
      disease: diseaseLabels[r.disease] || r.disease,
      probability: (typeof r.probability === 'number') ? r.probability.toFixed(2) : '-'
    });
  });
  res.setHeader(
    'Content-Type',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
  );
  res.setHeader(
    'Content-Disposition',
    `attachment; filename="lich_su_du_doan.xlsx"`
  );
  await workbook.xlsx.write(res);
  res.end();
});

// ========== Medical Records APIs (Bước 1 giữ nguyên, thêm parse & diagnose) ==========

// Upload hồ sơ (PDF/JPG/PNG) + OCR preview
app.post('/records/upload', isAuth, uploadRecords.array('files', 10), async (req, res) => {
  try {
    const { mrn, name, sex, dob, note, patientId } = req.body;

    // 1) Tạo / lấy Patient
    let patient;
    if (patientId) {
      patient = await Patient.findById(patientId);
      if (!patient) return res.status(400).json({ error: 'Invalid patientId' });
      if (!patient.createdBy || patient.createdBy.toString() !== req.session.userId.toString()) {
        return res.status(403).json({ error: 'Access denied for this patient' });
      }
    } else {
      patient = await Patient.create({
        mrn: mrn || undefined,
        name: name || 'Chưa đặt tên',
        sex: (sex === 'M' || sex === 'F') ? sex : 'O',
        dob: dob ? new Date(dob) : undefined,
        createdBy: req.session.userId
      });
    }

    // 2) Tạo Encounter
    const encounter = await Encounter.create({
      patient: patient._id,
      note: note || ''
    });

    // 3) Lưu file + OCR
    const uploadsDir = path.join(__dirname, 'uploads');
    if (!fs.existsSync(uploadsDir)) fs.mkdirSync(uploadsDir);

    const docsOut = [];
    for (const file of (req.files || [])) {
      const safeName = `${Date.now()}_${file.originalname.replace(/[^\w.\-]+/g,'_')}`;
      const storagePath = path.join(uploadsDir, safeName);
      fs.writeFileSync(storagePath, file.buffer);

      // ✅ Await async OCR
      const ocr = await runOcrPython(storagePath, 'vie');
      const doc = await Document.create({
        encounter: encounter._id,
        filename: file.originalname,
        mimeType: file.mimetype,
        storagePath,
        ocrText: ocr.text || ''
      });
      docsOut.push({
        documentId: doc._id.toString(),
        filename: doc.filename,
        mimeType: doc.mimeType,
        ocrPreview: (doc.ocrText || '').slice(0, 1200)
      });
    }

    res.json({
      patient: { id: patient._id.toString(), name: patient.name, mrn: patient.mrn },
      encounter: { id: encounter._id.toString(), note: encounter.note, createdAt: encounter.createdAt },
      documents: docsOut
    });
  } catch (err) {
    console.error('Error /records/upload:', err);
    res.status(500).json({ error: 'Upload OCR failed' });
  }
});

// NEW: Parse OCR -> normalized fields cho cả Encounter
app.post('/records/parse', isAuth, async (req, res) => {
  try {
    const { encounterId } = req.body;
    if (!encounterId) return res.status(400).json({ error: 'Missing encounterId' });

    const enc = await Encounter.findById(encounterId).populate('patient');
    if (!enc) return res.status(404).json({ error: 'Encounter not found' });
    if (!enc.patient || enc.patient.createdBy?.toString() !== req.session.userId.toString()) {
      return res.status(403).json({ error: 'Access denied for this encounter' });
    }

    const docs = await Document.find({ encounter: enc._id }).sort({ createdAt: 1 });
    const joinedText = docs.map(d => d.ocrText || '').join('\n\n');
    
    // Debug: log OCR text
    console.log('=== OCR TEXT FOR PARSING ===');
    console.log(joinedText);
    console.log('=== END OCR TEXT ===');
    
    // ✅ Await async parseFields
    const parsed = await runParseFields(joinedText);
    const enrichedFields = enrichParsedFieldsWithPatient(parsed.fields, enc.patient);

    // Cập nhật patient nếu tên/MRN/DOB đang trống và parser có
    let patientUpdated = false;
    if (parsed.fields?.PatientName && (!enc.patient.name || enc.patient.name === 'Chưa đặt tên')) {
      enc.patient.name = parsed.fields.PatientName;
      patientUpdated = true;
    }
    if (parsed.fields?.MRN && !enc.patient.mrn) {
      enc.patient.mrn = parsed.fields.MRN;
      patientUpdated = true;
    }
    if (parsed.fields?.DOB && !enc.patient.dob) {
      const d = new Date(parsed.fields.DOB);
      if (!Number.isNaN(d.getTime())) {
        enc.patient.dob = d;
        patientUpdated = true;
      }
    }
    if (patientUpdated) {
      await enc.patient.save();
    }

    // Lưu vào Encounter
    enc.parsedFields = enrichedFields;
    await enc.save();

    res.json({
      patient: { id: enc.patient._id.toString(), name: enc.patient.name, mrn: enc.patient.mrn, dob: enc.patient.dob },
      encounter: { id: enc._id.toString(), createdAt: enc.createdAt },
      fields: enc.parsedFields || {},
      warnings: parsed.warnings || []
    });
  } catch (e) {
    console.error('Error /records/parse:', e);
    res.status(500).json({ error: 'Parse failed' });
  }
});

// NEW: Chẩn đoán từ Encounter.parsedFields + overrides
app.post('/records/diagnose', isAuth, async (req, res) => {
  try {
    const { encounterId, overrides } = req.body;
    
    if (!encounterId) {
      return res.status(400).json({
        error: 'Thiếu encounterId'
      });
    }
    
    // Fetch encounter with patient data
    const enc = await Encounter.findById(encounterId).populate('patient');
    if (!enc) {
      return res.status(404).json({
        error: 'Không tìm thấy Encounter'
      });
    }
    
    if (!enc.patient) {
      return res.status(400).json({
        error: 'Không tìm thấy thông tin bệnh nhân cho Encounter này'
      });
    }
    
    // Check access
    if (enc.patient.createdBy?.toString() !== req.session.userId.toString()) {
      return res.status(403).json({
        error: 'Bạn không có quyền truy cập Encounter này'
      });
    }
    
    // Merge parsed fields with overrides
    const baseFields = enc.parsedFields || {};
    const mergedFields = { ...baseFields, ...(overrides || {}) };
    
    console.log('→ Records diagnose: merged fields:', Object.keys(mergedFields));
    
    // Normalize payload with patient data
    let payload;
    try {
      payload = normalizePayloadForML(mergedFields, enc.patient);
      console.log('✓ Normalized payload for records diagnosis');
    } catch (normError) {
      console.error('❌ Normalization error:', normError.message);
      return res.status(400).json({
        error: 'Dữ liệu không hợp lệ để chẩn đoán',
        details: normError.message
      });
    }
    
    console.log('→ Payload for ML service:', payload);
    
    // Call ML service
    let result;
    try {
      result = await runPredict(payload);
      console.log('✓ ML service returned results');
    } catch (mlError) {
      console.error('❌ ML Service error:', mlError);
      return res.status(500).json({
        error: 'Lỗi dịch vụ dự đoán',
        details: mlError.message
      });
    }
    
    // Handle ML service errors
    if (result.error) {
      console.error('❌ ML service returned error:', result.error);
      return res.status(500).json({
        error: 'Dự đoán thất bại',
        details: result.error,
        action: result.action || 'Vui lòng liên hệ quản trị viên'
      });
    }
    
    console.log('→ ML service result:', result);
    
    // Save prediction
    try {
      const prediction = await Prediction.create({
        user: req.session.userId,
        patient: enc.patient._id,
        encounter: enc._id,
        inputData: payload,
        results: result,
        status: 'pending_review',
        aiSuggestion: generateAISuggestion(result)
      });
      console.log('✓ Prediction saved from records');
      
      // 🔔 Notify all doctors about new prediction
      const doctors = await User.find({ role: 'doctor', isActive: true, isVerified: true });
      for (const doctor of doctors) {
        await createAndEmitNotification(
          doctor._id,
          'prediction_created',
          'Chẩn đoán mới từ hồ sơ bệnh án',
          `Có chẩn đoán mới từ hồ sơ bệnh án của ${enc.patient.name}`,
          `/doctor/review/${prediction._id}`,
          { relatedPrediction: prediction._id }
        );
      }
    } catch (dbErr) {
      console.error('⚠️ Failed to save prediction from records:', dbErr);
    }
    
    // Return normalized response
    return res.json({
      encounter: { id: enc._id.toString() },
      patient: { id: enc.patient._id.toString(), name: enc.patient.name },
      probabilities: result.probabilities || result,
      explanations: result.explanations || {}
    });
  } catch (err) {
    console.error('❌ Error /records/diagnose:', err);
    return res.status(500).json({
      error: 'Chẩn đoán từ hồ sơ thất bại',
      details: err.message
    });
  }
});


// Chi tiết encounter + doc preview
app.get('/records/encounter/:id', isAuth, async (req, res) => {
  try {
    const enc = await Encounter.findById(req.params.id).populate('patient');
    if (!enc) return res.status(404).json({ error: 'Not found' });
    if (!enc.patient || enc.patient.createdBy?.toString() !== req.session.userId.toString()) {
      return res.status(403).json({ error: 'Access denied for this encounter' });
    }
    const docs = await Document.find({ encounter: enc._id }).sort({ createdAt: -1 });
    res.json({
      patient: { id: enc.patient._id.toString(), name: enc.patient.name, mrn: enc.patient.mrn },
      encounter: { id: enc._id.toString(), note: enc.note, createdAt: enc.createdAt, fields: enc.parsedFields || {} },
      documents: docs.map(d => ({
        id: d._id.toString(),
        filename: d.filename,
        mimeType: d.mimeType,
        ocrPreview: (d.ocrText || '').slice(0, 2000)
      }))
    });
  } catch (e) {
    console.error('Error /records/encounter:', e);
    res.status(500).json({ error: 'Cannot load encounter' });
  }
});

// ========== DOCTOR API ENDPOINTS ==========

// Doctor Dashboard - Thống kê overview
app.get('/api/doctor/dashboard', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const doctorId = req.user._id;
    
    // Tổng số bệnh nhân
    const totalPatients = Array.isArray(req.user.assignedPatients)
      ? req.user.assignedPatients.length
      : 0;
    
    // Chẩn đoán chờ review
    const pendingReviews = await Prediction.countDocuments({ 
      status: 'pending_review'
    });
    
    // Yêu cầu tư vấn chờ xử lý
    const pendingConsultations = await ConsultationRequest.countDocuments({
      assignedDoctor: doctorId,
      status: 'pending'
    });
    
    // Đã xử lý hôm nay
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const processedToday = await Prediction.countDocuments({
      reviewedBy: doctorId,
      reviewDate: { $gte: today }
    });
    
    res.json({
      totalPatients,
      pendingReviews,
      pendingConsultations,
      processedToday
    });
  } catch (err) {
    console.error('Error /api/doctor/dashboard:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Danh sách chẩn đoán chờ review
app.get('/api/doctor/pending-reviews', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const predictions = await Prediction.find({ 
      status: 'pending_review' 
    })
    .populate('user', 'name username email')
    .sort({ timestamp: -1 })
    .limit(50);
    
    res.json({ predictions });
  } catch (err) {
    console.error('Error /api/doctor/pending-reviews:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Xem chi tiết 1 chẩn đoán
app.get('/api/doctor/prediction/:id', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const prediction = await Prediction.findById(req.params.id)
      .populate('user', 'name username email phone')
      .populate('reviewedBy', 'name specialization');
    
    if (!prediction) {
      return res.status(404).json({ error: 'Prediction not found' });
    }
    
    res.json({ prediction });
  } catch (err) {
    console.error('Error /api/doctor/prediction:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Review/Confirm chẩn đoán
app.post('/api/doctor/review-prediction/:id', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const { status, doctorNotes, finalDiagnosis, prescription, followUpDate, recommendedTests } = req.body;
    
    const prediction = await Prediction.findById(req.params.id);
    if (!prediction) {
      return res.status(404).json({ error: 'Prediction not found' });
    }
    
    prediction.status = status || 'confirmed';
    prediction.reviewedBy = req.session.userId; // Dùng session thay vì req.user._id
    prediction.reviewDate = new Date();
    prediction.doctorNotes = doctorNotes;
    prediction.finalDiagnosis = finalDiagnosis || prediction.results;
    prediction.prescription = prescription;
    prediction.followUpDate = followUpDate;
    prediction.recommendedTests = recommendedTests;
    
    await prediction.save();
    
    console.log('✅ Prediction reviewed:', prediction._id, 'by doctor:', prediction.reviewedBy);
    
    // 🔔 Notify patient about review
    if (prediction.user) {
      const doctor = await User.findById(req.session.userId);
      await createAndEmitNotification(
        prediction.user,
        'prediction_reviewed',
        'Chẩn đoán đã được bác sĩ xem xét',
        `Bác sĩ ${doctor?.name || 'Bác sĩ'} đã xem xét chẩn đoán của bạn`,
        `/patient/my-predictions`,
        { relatedPrediction: prediction._id }
      );
    }
    
    res.json({ 
      message: 'Prediction reviewed successfully',
      prediction 
    });
  } catch (err) {
    console.error('Error /api/doctor/review-prediction:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Thêm ghi chú cho bệnh nhân
app.post('/api/doctor/add-note', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const { patientId, predictionId, noteType, content, prescription, isPrivate } = req.body;
    
    const note = await DoctorNote.create({
      patient: patientId,
      doctor: req.user._id,
      prediction: predictionId,
      noteType,
      content,
      prescription,
      isPrivate
    });
    
    res.json({ 
      message: 'Note added successfully',
      note 
    });
  } catch (err) {
    console.error('Error /api/doctor/add-note:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Danh sách yêu cầu tư vấn
app.get('/api/doctor/consultations', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    // Define urgency order for sorting
    const urgencyOrder = { 'high': 1, 'medium': 2, 'low': 3 };
    
    const consultations = await ConsultationRequest.find({
      assignedDoctor: req.user._id,
      status: { $in: ['pending', 'in_progress'] }
    })
    .populate('patient', 'name email phone')
    .populate('prediction')
    .sort({ createdAt: 1 }); // Get oldest first, then sort by urgency in code
    
    // Sort by urgency (high first) then by createdAt (oldest first)
    consultations.sort((a, b) => {
      const urgencyDiff = (urgencyOrder[a.urgency] || 999) - (urgencyOrder[b.urgency] || 999);
      if (urgencyDiff !== 0) return urgencyDiff;
      return new Date(a.createdAt) - new Date(b.createdAt);
    });
    
    res.json({ consultations });
  } catch (err) {
    console.error('Error /api/doctor/consultations:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Phản hồi yêu cầu tư vấn
app.post('/api/doctor/respond-consultation/:id', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const { message, actions } = req.body;
    
    const consultation = await ConsultationRequest.findById(req.params.id);
    if (!consultation) {
      return res.status(404).json({ error: 'Consultation not found' });
    }
    
    // Check ownership: Only assigned doctor can respond (unless admin)
    if (req.user.role === 'doctor' && consultation.assignedDoctor.toString() !== req.user._id.toString()) {
      return res.status(403).json({ error: 'You are not authorized to respond to this consultation' });
    }
    
    consultation.status = 'completed';
    consultation.response = {
      doctor: req.user._id,
      responseDate: new Date(),
      message,
      actions: actions || []
    };
    
    await consultation.save();
    
    // 🔔 Notify patient about response
    await createAndEmitNotification(
      consultation.patient,
      'consultation_responded',
      'Bác sĩ đã phản hồi tư vấn',
      `Bác sĩ ${req.user.name} đã phản hồi yêu cầu tư vấn của bạn`,
      `/patient/consultations`,
      { relatedConsultation: consultation._id }
    );
    
    res.json({ 
      message: 'Response sent successfully',
      consultation 
    });
  } catch (err) {
    console.error('Error /api/doctor/respond-consultation:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// ========== PATIENT API ENDPOINTS ==========

// Bệnh nhân yêu cầu tư vấn
app.post('/api/patient/request-consultation', isAuth, attachUser, requireRole('patient'), async (req, res) => {
  try {
    const { predictionId, urgency, message, symptoms } = req.body;

    if (!predictionId) {
      return res.status(400).json({ error: 'Missing predictionId' });
    }

    // Xác nhận prediction thuộc về bệnh nhân hiện tại
    const prediction = await Prediction.findOne({
      _id: predictionId,
      user: req.session.userId
    });

    if (!prediction) {
      return res.status(404).json({ error: 'Prediction not found' });
    }

    if (prediction.consultationRequested) {
      return res.status(400).json({ error: 'Consultation already requested for this prediction' });
    }
    
    // Tìm bác sĩ available (tạm thời lấy random doctor)
    const doctor = await User.findOne({ role: 'doctor', isVerified: true, isActive: true });
    if (!doctor) {
      return res.status(404).json({ error: 'No doctor available' });
    }
    
    const consultation = await ConsultationRequest.create({
      patient: req.user._id,
      assignedDoctor: doctor._id,
      prediction: prediction._id,
      urgency: urgency || 'medium',
      message,
      symptoms
    });
    
    // Cập nhật prediction
    prediction.consultationRequested = true;
    prediction.urgency = urgency;
    await prediction.save();
    
    // 🔔 Notify assigned doctor
    await createAndEmitNotification(
      doctor._id,
      'consultation_requested',
      'Yêu cầu tư vấn mới',
      `${req.user.name} yêu cầu tư vấn với mức độ ${urgency === 'high' ? 'khẩn cấp' : urgency === 'medium' ? 'trung bình' : 'thấp'}`,
      `/doctor/consultations`,
      { relatedConsultation: consultation._id }
    );
    
    res.json({ 
      message: 'Consultation requested successfully',
      consultation 
    });
  } catch (err) {
    console.error('Error /api/patient/request-consultation:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Lịch sử chẩn đoán của bệnh nhân
app.get('/api/patient/my-predictions', isAuth, async (req, res) => {
  try {
    // ✅ Dùng req.session.userId thay vì req.user._id (không cần attachUser middleware)
    const predictions = await Prediction.find({ user: req.session.userId })
      .populate('reviewedBy', 'name specialization')
      .sort({ timestamp: -1 });
    
    res.json({ predictions });
  } catch (err) {
    console.error('Error /api/patient/my-predictions:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Xem danh sách yêu cầu tư vấn của bệnh nhân
app.get('/api/patient/my-consultations', isAuth, attachUser, requireRole('patient'), async (req, res) => {
  try {
    const consultations = await ConsultationRequest.find({ 
      patient: req.user._id 
    })
    .populate('assignedDoctor', 'name specialization')
    .populate({
      path: 'prediction',
      populate: {
        path: 'reviewedBy',
        select: 'name specialization'
      }
    })
    .sort({ createdAt: -1 });
    
    res.json({ consultations });
  } catch (err) {
    console.error('Error /api/patient/my-consultations:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// ========== ADMIN API ENDPOINTS ==========

// Quản lý tất cả users
app.get('/api/admin/users', isAuth, attachUser, requireRole('admin'), async (req, res) => {
  try {
    const users = await User.find().select('-password').sort({ createdAt: -1 });
    res.json({ users });
  } catch (err) {
    console.error('Error /api/admin/users:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Đổi role user
app.put('/api/admin/users/:id/role', isAuth, attachUser, requireRole('admin'), async (req, res) => {
  try {
    const { role } = req.body;
    
    // ✅ Ngăn admin tự đổi role chính mình
    if (req.params.id === req.session.userId.toString()) {
      return res.status(400).json({ 
        error: 'Không thể thay đổi vai trò của chính mình. Hãy nhờ admin khác.' 
      });
    }
    
    const user = await User.findByIdAndUpdate(
      req.params.id,
      { role },
      { new: true }
    ).select('-password');
    
    res.json({ message: 'Role updated', user });
  } catch (err) {
    console.error('Error /api/admin/users/role:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Active/Deactive user
app.put('/api/admin/users/:id/status', isAuth, attachUser, requireRole('admin'), async (req, res) => {
  try {
    const { isActive, isVerified } = req.body;
    
    // ✅ Ngăn admin tự vô hiệu hóa chính mình
    if (req.params.id === req.session.userId.toString() && isActive === false) {
      return res.status(400).json({ 
        error: 'Không thể vô hiệu hóa tài khoản của chính mình.' 
      });
    }
    
    const user = await User.findByIdAndUpdate(
      req.params.id,
      { isActive, isVerified },
      { new: true }
    ).select('-password');
    
    res.json({ message: 'Status updated', user });
  } catch (err) {
    console.error('Error /api/admin/users/status:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Thống kê toàn hệ thống
app.get('/api/admin/statistics', isAuth, attachUser, requireRole('admin'), async (req, res) => {
  try {
    const totalUsers = await User.countDocuments();
    const totalPatients = await User.countDocuments({ role: 'patient' });
    const totalDoctors = await User.countDocuments({ role: 'doctor' });
    const totalPredictions = await Prediction.countDocuments();
    const pendingReviews = await Prediction.countDocuments({ status: 'pending_review' });
    
    res.json({
      totalUsers,
      totalPatients,
      totalDoctors,
      totalPredictions,
      pendingReviews
    });
  } catch (err) {
    console.error('Error /api/admin/statistics:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// ========== ANALYTICS API ENDPOINTS ==========

// Disease trends over time
app.get('/api/analytics/disease-trends', isAuth, async (req, res) => {
  try {
    const { startDate, endDate, disease } = req.query;
    
    // Build query
    let query = {};
    if (startDate || endDate) {
      query.timestamp = {};
      if (startDate) query.timestamp.$gte = new Date(startDate);
      if (endDate) query.timestamp.$lte = new Date(endDate);
    }
    
    // Get predictions
    const predictions = await Prediction.find(query)
      .sort({ timestamp: 1 })
      .select('timestamp results');
    
    // Process data for trends
    const trends = {};
    predictions.forEach(pred => {
      const date = new Date(pred.timestamp).toISOString().split('T')[0];
      const probs = pred.results?.probabilities || pred.results || {};
      
      Object.entries(probs).forEach(([diseaseName, prob]) => {
        if (disease && diseaseName !== disease) return;
        
        if (!trends[diseaseName]) {
          trends[diseaseName] = {};
        }
        
        if (!trends[diseaseName][date]) {
          trends[diseaseName][date] = { total: 0, count: 0 };
        }
        
        const probValue = typeof prob === 'number' ? prob : prob?.probability || 0;
        trends[diseaseName][date].total += probValue;
        trends[diseaseName][date].count += 1;
      });
    });
    
    // Calculate averages
    const result = {};
    Object.entries(trends).forEach(([diseaseName, dates]) => {
      result[diseaseName] = Object.entries(dates).map(([date, data]) => ({
        date,
        avgProbability: data.total / data.count,
        count: data.count
      }));
    });
    
    res.json({ trends: result });
  } catch (err) {
    console.error('Error /api/analytics/disease-trends:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Risk distribution
app.get('/api/analytics/risk-distribution', isAuth, async (req, res) => {
  try {
    const { startDate, endDate } = req.query;
    
    let query = {};
    if (startDate || endDate) {
      query.timestamp = {};
      if (startDate) query.timestamp.$gte = new Date(startDate);
      if (endDate) query.timestamp.$lte = new Date(endDate);
    }
    
    const predictions = await Prediction.find(query).select('results');
    
    // Count by disease
    const diseaseCount = {};
    const riskLevels = { low: 0, medium: 0, high: 0 };
    
    predictions.forEach(pred => {
      const probs = pred.results?.probabilities || pred.results || {};
      
      Object.entries(probs).forEach(([disease, prob]) => {
        const probValue = typeof prob === 'number' ? prob : prob?.probability || 0;
        
        diseaseCount[disease] = (diseaseCount[disease] || 0) + 1;
        
        if (probValue < 30) riskLevels.low++;
        else if (probValue < 70) riskLevels.medium++;
        else riskLevels.high++;
      });
    });
    
    res.json({
      diseaseCount,
      riskLevels,
      totalPredictions: predictions.length
    });
  } catch (err) {
    console.error('Error /api/analytics/risk-distribution:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Doctor performance metrics
app.get('/api/analytics/doctor-performance', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const { startDate, endDate, doctorId } = req.query;
    
    // Build query
    let query = { reviewedBy: { $exists: true, $ne: null } };
    
    if (startDate || endDate) {
      query.reviewDate = {};
      if (startDate) query.reviewDate.$gte = new Date(startDate);
      if (endDate) query.reviewDate.$lte = new Date(endDate);
    }
    
    // If not admin, only show own performance
    if (req.user.role === 'doctor' && !doctorId) {
      query.reviewedBy = req.user._id;
    } else if (doctorId) {
      query.reviewedBy = doctorId;
    }
    
    const predictions = await Prediction.find(query)
      .populate('reviewedBy', 'name specialization')
      .select('reviewedBy reviewDate timestamp status');
    
    // Calculate metrics by doctor
    const doctorMetrics = {};
    
    predictions.forEach(pred => {
      const doctorId = pred.reviewedBy?._id?.toString();
      if (!doctorId) return;
      
      if (!doctorMetrics[doctorId]) {
        doctorMetrics[doctorId] = {
          doctorName: pred.reviewedBy.name,
          specialization: pred.reviewedBy.specialization,
          totalReviewed: 0,
          avgResponseTime: 0,
          responseTimes: [],
          statusBreakdown: {
            confirmed: 0,
            adjusted: 0,
            rejected: 0
          }
        };
      }
      
      doctorMetrics[doctorId].totalReviewed++;
      doctorMetrics[doctorId].statusBreakdown[pred.status]++;
      
      // Calculate response time (hours)
      if (pred.reviewDate && pred.timestamp) {
        const responseTime = (new Date(pred.reviewDate) - new Date(pred.timestamp)) / (1000 * 60 * 60);
        doctorMetrics[doctorId].responseTimes.push(responseTime);
      }
    });
    
    // Calculate average response times
    Object.values(doctorMetrics).forEach(metrics => {
      if (metrics.responseTimes.length > 0) {
        metrics.avgResponseTime = metrics.responseTimes.reduce((a, b) => a + b, 0) / metrics.responseTimes.length;
      }
      delete metrics.responseTimes; // Remove raw data
    });
    
    res.json({ doctorMetrics: Object.values(doctorMetrics) });
  } catch (err) {
    console.error('Error /api/analytics/doctor-performance:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Patient demographics
app.get('/api/analytics/patient-demographics', isAuth, attachUser, requireRole('doctor', 'admin'), async (req, res) => {
  try {
    const predictions = await Prediction.find()
      .populate('user', 'gender dateOfBirth')
      .select('user inputData');
    
    const demographics = {
      ageGroups: { '0-18': 0, '19-35': 0, '36-50': 0, '51-65': 0, '65+': 0 },
      genderDistribution: { male: 0, female: 0, other: 0 },
      totalPatients: 0
    };
    
    const uniqueUsers = new Set();
    
    predictions.forEach(pred => {
      if (!pred.user) return;
      
      const userId = pred.user._id.toString();
      if (uniqueUsers.has(userId)) return;
      uniqueUsers.add(userId);
      
      demographics.totalPatients++;
      
      // Gender
      const gender = pred.user.gender || 'other';
      demographics.genderDistribution[gender]++;
      
      // Age from DOB or inputData
      let age = null;
      if (pred.user.dateOfBirth) {
        age = Math.floor((Date.now() - new Date(pred.user.dateOfBirth).getTime()) / (365.25 * 24 * 3600 * 1000));
      } else if (pred.inputData?.Age) {
        age = pred.inputData.Age;
      }
      
      if (age !== null) {
        if (age <= 18) demographics.ageGroups['0-18']++;
        else if (age <= 35) demographics.ageGroups['19-35']++;
        else if (age <= 50) demographics.ageGroups['36-50']++;
        else if (age <= 65) demographics.ageGroups['51-65']++;
        else demographics.ageGroups['65+']++;
      }
    });
    
    res.json({ demographics });
  } catch (err) {
    console.error('Error /api/analytics/patient-demographics:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Summary analytics for dashboard
app.get('/api/analytics/summary', isAuth, async (req, res) => {
  try {
    const { period = '30' } = req.query; // days
    const startDate = new Date();
    startDate.setDate(startDate.getDate() - parseInt(period));
    
    const query = { timestamp: { $gte: startDate } };
    
    const [
      totalPredictions,
      pendingReviews,
      recentPredictions,
      topDiseases
    ] = await Promise.all([
      Prediction.countDocuments(query),
      Prediction.countDocuments({ ...query, status: 'pending_review' }),
      Prediction.find(query).sort({ timestamp: -1 }).limit(5).populate('user', 'name'),
      Prediction.aggregate([
        { $match: query },
        { $project: { results: 1 } },
        { $limit: 1000 } // Limit for performance
      ])
    ]);
    
    // Count top diseases
    const diseaseFrequency = {};
    topDiseases.forEach(pred => {
      const probs = pred.results?.probabilities || pred.results || {};
      Object.keys(probs).forEach(disease => {
        diseaseFrequency[disease] = (diseaseFrequency[disease] || 0) + 1;
      });
    });
    
    const topDiseasesList = Object.entries(diseaseFrequency)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([disease, count]) => ({ disease, count }));
    
    res.json({
      period: parseInt(period),
      totalPredictions,
      pendingReviews,
      recentPredictions,
      topDiseases: topDiseasesList
    });
  } catch (err) {
    console.error('Error /api/analytics/summary:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// ========== NOTIFICATION API ENDPOINTS ==========

// Get all notifications for current user
app.get('/api/notifications', isAuth, async (req, res) => {
  try {
    const notifications = await Notification.find({ 
      recipient: req.session.userId 
    })
    .sort({ createdAt: -1 })
    .limit(50);
    
    res.json({ notifications });
  } catch (err) {
    console.error('Error /api/notifications:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Get unread notification count
app.get('/api/notifications/unread-count', isAuth, async (req, res) => {
  try {
    const count = await Notification.countDocuments({ 
      recipient: req.session.userId,
      isRead: false
    });
    
    res.json({ count });
  } catch (err) {
    console.error('Error /api/notifications/unread-count:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Mark notification as read
app.put('/api/notifications/:id/read', isAuth, async (req, res) => {
  try {
    const notification = await Notification.findOneAndUpdate(
      { 
        _id: req.params.id,
        recipient: req.session.userId 
      },
      { 
        isRead: true,
        readAt: new Date()
      },
      { new: true }
    );
    
    if (!notification) {
      return res.status(404).json({ error: 'Notification not found' });
    }
    
    res.json({ notification });
  } catch (err) {
    console.error('Error /api/notifications/read:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// Mark all notifications as read
app.put('/api/notifications/read-all', isAuth, async (req, res) => {
  try {
    await Notification.updateMany(
      { 
        recipient: req.session.userId,
        isRead: false
      },
      { 
        isRead: true,
        readAt: new Date()
      }
    );
    
    res.json({ message: 'All notifications marked as read' });
  } catch (err) {
    console.error('Error /api/notifications/read-all:', err);
    res.status(500).json({ error: 'Server error' });
  }
});

// ========== Global Error Handler ==========
app.use((err, req, res, next) => {
  console.error('❌ Unhandled error:', err);
  res.status(500).json({ error: 'Internal server error', message: err.message });
});

// ========== Start server ==========
const PORT = process.env.PORT || 5000;
httpServer.listen(PORT, () => console.log(`🚀 Server listening on port ${PORT}`));
