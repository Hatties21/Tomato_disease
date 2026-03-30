// server.js
// Node.js backend for AI Inference Only (No MongoDB, No Auth)

const express = require('express');
// const mongoose = require('mongoose'); // DISABLED - No MongoDB needed
const cors = require('cors');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const ExcelJS = require('exceljs');
const { spawn } = require('child_process');
const { createServer } = require('http');
// const { Server } = require('socket.io'); // DISABLED - No Socket.io needed
require('dotenv').config();

const app = express();
const httpServer = createServer(app);

// CORS setup for React frontend - Allow all origins
const corsOptions = {
  origin: '*',
  credentials: false
};
app.use(cors(corsOptions));

// Body parsers
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Serve static files (heatmaps, xrays)
app.use('/uploads', express.static(path.join(__dirname, 'uploads')));

// ========== MongoDB DISABLED ==========
// MongoDB connection removed - AI inference only mode
// No database needed for X-ray detection
/*
mongoose.connect(process.env.MONGO_URI || 'mongodb://localhost:27017/health_app', {
  useNewUrlParser: true,
  useUnifiedTopology: true
});
const db = mongoose.connection;
db.on('connected', () => console.log('✅ MongoDB connected'));
db.on('error', err => console.error('❌ MongoDB error:', err));
*/

// ========== Mongoose schemas DISABLED ==========
// All database models removed - AI inference only mode
/*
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
  urgency: { type: String, enum: ['low', 'medium', 'high'] },
  
  // ========== QA & Monitoring Fields (Task 11.1) ==========
  // Model versioning for tracking which models made predictions
  modelVersions: {
    lungModel: String,
    cardiacModel: String,
    fusionModel: String,
    otherModels: mongoose.Schema.Types.Mixed
  },
  
  // Confidence intervals for predictions
  confidenceIntervals: mongoose.Schema.Types.Mixed, // { disease: [lower, upper], ... }
  
  // Explainability data
  explainability: {
    gradCamHeatmaps: mongoose.Schema.Types.Mixed, // { disease: heatmapUrl, ... }
    shapValues: mongoose.Schema.Types.Mixed, // { feature: importance, ... }
    pathophysiologyExplanation: String,
    differentialDiagnosis: [mongoose.Schema.Types.Mixed],
    // Doctor review of explainability (Task 12.3)
    doctorReview: {
      gradCamAccurate: Boolean,
      shapValuesReasonable: Boolean,
      pathophysiologyCorrect: Boolean,
      comments: String,
      reviewedAt: Date
    }
  },
  
  // Performance tracking
  processingTime: Number, // milliseconds
  confidenceScores: mongoose.Schema.Types.Mixed, // { disease: confidence, ... }
  
  // Quality metrics (populated after clinician review)
  qualityMetrics: {
    aiCorrect: Boolean, // Did AI prediction match final diagnosis?
    falsePositive: Boolean,
    falseNegative: Boolean,
    disagreementReason: String
  },
  
  // ========== Advanced Review Fields (Task 12.3) ==========
  // Comorbidities review
  comorbiditiesReview: {
    agreedComorbidities: [String],
    rejectedComorbidities: [String],
    additionalComorbidities: [String],
    comments: String,
    reviewedAt: Date
  },
  
  // Treatment recommendations review
  treatmentReview: {
    agreedRecommendations: [String],
    modifiedRecommendations: [mongoose.Schema.Types.Mixed],
    rejectedRecommendations: [String],
    alternativeTreatments: [String],
    comments: String,
    reviewedAt: Date
  }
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
*/
// End of disabled Mongoose schemas

// ========== File upload middleware ==========
const upload = multer({ storage: multer.memoryStorage() });

// ========== Health Check ==========
app.get('/health', (req, res) => {
  res.json({ 
    status: 'ok', 
    message: 'AI Inference Server Running',
    timestamp: new Date().toISOString()
  });
});

// ========== ALL OTHER ROUTES DISABLED ==========
// Only X-ray detection endpoint is active
// All database-dependent routes are commented out
/*
// ========== Data Normalization Helper ==========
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

// ========== Diagnose endpoint (no auth required) ==========
app.post('/diagnose', upload.single('xray_image'), async (req, res) => {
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
    
    // Save prediction to database (no user association)
    try {
      const prediction = await Prediction.create({
        user: null, // No user authentication
        inputData: { ...payload, xray_path: savedXrayPath },
        results: result,
        status: 'pending_review',
        aiSuggestion: generateAISuggestion(result)
      });
      
      console.log('✓ Prediction saved with ID:', prediction._id);
      
      // Notifications removed - no user system
      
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
// End of disabled routes and helpers

// ========== X-ray Detection Endpoint (ACTIVE) ==========
/**
 * Advanced X-ray lung detection endpoint with full features
 * - Multi-disease detection with bounding boxes
 * - Grad-CAM heatmaps for explainability
 * - Triage classification (Critical/Urgent/Routine/Normal)
 * - Performance metrics
 */
app.post('/api/xray/detect', upload.single('image'), async (req, res) => {
  const startTime = Date.now();
  
  try {
    console.log('→ Advanced X-ray detection request received');
    
    // Validate image file
    if (!req.file) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'MISSING_PARAMETER',
          message: 'Missing required parameter: image',
          details: 'Please upload an X-ray image file (DICOM, PNG, or JPG)',
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Save uploaded image
    const uploadsDir = path.join(__dirname, 'uploads', 'xrays');
    if (!fs.existsSync(uploadsDir)) {
      fs.mkdirSync(uploadsDir, { recursive: true });
    }
    
    const timestamp = Date.now();
    const imagePath = path.join(uploadsDir, `${timestamp}_${req.file.originalname}`);
    fs.writeFileSync(imagePath, req.file.buffer);
    console.log('✓ X-ray image saved:', imagePath);
    
    // Parse request parameters
    const patientId = req.body.patient_id || null;
    const patientAge = req.body.patient_age ? parseInt(req.body.patient_age) : null;
    const patientGender = req.body.patient_gender || null;
    const viewPosition = req.body.view_position || null;
    const confidenceThreshold = req.body.confidence_threshold ? parseFloat(req.body.confidence_threshold) : 0.3;
    const enableHeatmaps = req.body.enable_heatmaps !== 'false'; // Default true
    const enableTriage = req.body.enable_triage !== 'false'; // Default true
    
    // Build payload for Python ML service
    const payload = {
      mode: 'xray_detection',
      image_path: imagePath,
      patient_metadata: {
        patient_id: patientId,
        patient_age: patientAge,
        patient_gender: patientGender,
        view_position: viewPosition
      },
      config: {
        confidence_threshold: confidenceThreshold,
        enable_gradcam: enableHeatmaps,
        enable_triage: enableTriage
      }
    };
    
    console.log('→ Calling Python ML service for X-ray detection...');
    
    // Call Python ML service via CLI wrapper
    let result;
    try {
      // Use spawn to call Python CLI script
      result = await new Promise((resolve, reject) => {
        const script = path.join(__dirname, '../ml_service/xray_detect_cli.py');
        const python = process.env.PYTHON_PATH || 'python';
        const proc = spawn(python, [script], {
          cwd: path.join(__dirname, '..') // Set working directory to project root
        });
        
        let stdout = '';
        let stderr = '';
        
        proc.stdin.write(JSON.stringify(payload));
        proc.stdin.end();
        
        proc.stdout.on('data', chunk => stdout += chunk.toString());
        proc.stderr.on('data', chunk => stderr += chunk.toString());
        
        proc.on('close', code => {
          if (code !== 0) {
            console.error('Python stderr:', stderr);
            reject(new Error(`Python process exited with code ${code}`));
          } else {
            try {
              const parsed = JSON.parse(stdout.trim());
              resolve(parsed);
            } catch (e) {
              console.error('JSON parse error:', e);
              console.error('Python stdout:', stdout);
              reject(new Error('Invalid JSON from Python service'));
            }
          }
        });
        
        proc.on('error', err => {
          console.error('Python spawn error:', err);
          reject(err);
        });
      });
      
      console.log('✓ Python ML service returned results');
    } catch (mlError) {
      console.error('❌ ML Service error:', mlError);
      return res.status(500).json({
        success: false,
        error: {
          code: 'INFERENCE_FAILED',
          message: 'X-ray detection inference failed',
          details: mlError.message,
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Handle ML service errors
    if (result.error) {
      console.error('❌ ML service returned error:', result.error);
      return res.status(500).json({
        success: false,
        error: {
          code: result.error_code || 'INFERENCE_FAILED',
          message: result.error,
          details: result.details || '',
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Extract results
    const imageId = result.image_id || `img_${timestamp}`;
    const detections = result.detections || [];
    const triageLevel = result.triage_level || 'normal';
    const triagePriorityScore = result.triage_priority_score || 0;
    const heatmaps = result.heatmaps || {};
    const annotatedImagePath = result.annotated_image_path || null;
    const findingsSummary = result.findings_summary || {};
    const performance = {
      inference_time_ms: result.inference_time_ms || 0,
      preprocessing_time_ms: result.preprocessing_time_ms || 0,
      postprocessing_time_ms: result.postprocessing_time_ms || 0,
      total_time_ms: result.total_time_ms || (Date.now() - startTime)
    };
    
    console.log(`✓ Detection complete: ${detections.length} findings, triage: ${triageLevel}`);
    
    // Return successful response (no database save)
    res.json({
      success: true,
      image_id: imageId,
      patient_id: patientId,
      timestamp: new Date().toISOString(),
      triage_level: triageLevel,
      triage_priority_score: triagePriorityScore,
      detections: detections,
      findings_summary: findingsSummary,
      heatmaps: heatmaps,
      annotated_image_path: annotatedImagePath,
      performance: performance
    });
    
  } catch (err) {
    console.error('❌ Error /api/xray/detect:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'INTERNAL_ERROR',
        message: 'Internal server error during X-ray detection',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

// ========== ALL OTHER ENDPOINTS DISABLED ==========
/*
// Helper: Generate AI suggestion for X-ray detection results
function generateXrayAISuggestion(detections, triageLevel) {
  if (detections.length === 0) {
    return '✅ No significant findings detected. Continue routine monitoring.';
  }
  
  const criticalDiseases = detections
    .filter(d => d.confidence > 0.7 && ['Pneumothorax', 'Pleural Effusion'].includes(d.disease_name))
    .map(d => `${d.disease_name} (${(d.confidence * 100).toFixed(1)}%)`);
  
  if (criticalDiseases.length > 0) {
    return `🔴 CRITICAL: ${criticalDiseases.join(', ')} detected. Immediate medical attention required.`;
  }
  
  const urgentDiseases = detections
    .filter(d => d.confidence > 0.6 && ['Tuberculosis', 'Mass', 'Pneumonia'].includes(d.disease_name))
    .map(d => `${d.disease_name} (${(d.confidence * 100).toFixed(1)}%)`);
  
  if (urgentDiseases.length > 0) {
    return `🟡 URGENT: ${urgentDiseases.join(', ')} detected. Prompt medical consultation recommended.`;
  }
  
  const routineFindings = detections
    .filter(d => d.confidence > 0.3)
    .map(d => `${d.disease_name} (${(d.confidence * 100).toFixed(1)}%)`);
  
  if (routineFindings.length > 0) {
    return `🟢 ROUTINE: ${routineFindings.join(', ')} detected. Schedule follow-up examination.`;
  }
  
  return '✅ Low-confidence findings. Continue routine monitoring.';
}

// ========== ADVANCED PREDICTION ENDPOINT (Task 12.1) - No auth ==========
/**
 * Advanced multi-modal prediction endpoint
 * Accepts: CXR image, ECG signal, clinical data, lab results
 * Returns: Comprehensive prediction with explainability, comorbidities, urgency
 */
app.post('/api/diagnose/advanced', upload.fields([
  { name: 'xray_image', maxCount: 1 },
  { name: 'ecg_signal', maxCount: 1 }
]), async (req, res) => {
  const startTime = Date.now();
  
  try {
    console.log('→ Advanced diagnosis request received');
    
    // Parse input data
    const clinicalData = req.body.clinical_data ? JSON.parse(req.body.clinical_data) : {};
    const labResults = req.body.lab_results ? JSON.parse(req.body.lab_results) : {};
    const symptoms = req.body.symptoms ? JSON.parse(req.body.symptoms) : [];
    const patientId = req.body.patient_id;
    
    // Handle file uploads
    let savedXrayPath = null;
    let savedEcgPath = null;
    
    if (req.files?.xray_image) {
      const uploadsDir = path.join(__dirname, 'uploads', 'xrays');
      if (!fs.existsSync(uploadsDir)) {
        fs.mkdirSync(uploadsDir, { recursive: true });
      }
      const xrayFile = req.files.xray_image[0];
      savedXrayPath = path.join(uploadsDir, `${Date.now()}_${xrayFile.originalname}`);
      fs.writeFileSync(savedXrayPath, xrayFile.buffer);
      console.log('✓ X-ray image saved:', savedXrayPath);
    }
    
    if (req.files?.ecg_signal) {
      const uploadsDir = path.join(__dirname, 'uploads', 'ecg');
      if (!fs.existsSync(uploadsDir)) {
        fs.mkdirSync(uploadsDir, { recursive: true });
      }
      const ecgFile = req.files.ecg_signal[0];
      savedEcgPath = path.join(uploadsDir, `${Date.now()}_${ecgFile.originalname}`);
      fs.writeFileSync(savedEcgPath, ecgFile.buffer);
      console.log('✓ ECG signal saved:', savedEcgPath);
    }
    
    // Build comprehensive payload for ML service
    const payload = {
      mode: 'advanced',
      xray_path: savedXrayPath,
      ecg_path: savedEcgPath,
      clinical_data: clinicalData,
      lab_results: labResults,
      symptoms: symptoms,
      patient_id: patientId
    };
    
    // Normalize clinical data
    try {
      if (Object.keys(clinicalData).length > 0) {
        const patient = patientId ? await Patient.findById(patientId) : null;
        const normalizedClinical = normalizePayloadForML(clinicalData, patient);
        payload.clinical_data = normalizedClinical;
      }
    } catch (normError) {
      console.error('❌ Normalization error:', normError.message);
      return res.status(400).json({
        error: 'Dữ liệu lâm sàng không hợp lệ',
        details: normError.message
      });
    }
    
    console.log('→ Calling ML service with advanced payload...');
    
    // Call ML service
    let result;
    try {
      result = await runPredict(payload);
      console.log('✓ ML service returned advanced results');
    } catch (mlError) {
      console.error('❌ ML Service error:', mlError);
      return res.status(500).json({
        error: 'Lỗi dịch vụ dự đoán nâng cao',
        details: mlError.message
      });
    }
    
    // Handle ML service errors
    if (result.error) {
      console.error('❌ ML service returned error:', result.error);
      return res.status(500).json({
        error: 'Dự đoán nâng cao thất bại',
        details: result.error
      });
    }
    
    // Calculate processing time
    const processingTime = Date.now() - startTime;
    
    // Extract components from result
    const lungPrediction = result.lung_prediction || {};
    const cardiacPrediction = result.cardiac_prediction || {};
    const fusedPrediction = result.fused_prediction || {};
    const treatmentRecommendations = result.treatment_recommendations || {};
    const explainability = result.explainability || {};
    const modelVersions = result.model_versions || {};
    
    // Save comprehensive prediction to database (no user)
    try {
      const prediction = await Prediction.create({
        user: null, // No user authentication
        patient: patientId || null,
        timestamp: new Date(),
        inputData: {
          xray_path: savedXrayPath,
          ecg_path: savedEcgPath,
          clinical_data: clinicalData,
          lab_results: labResults,
          symptoms: symptoms
        },
        results: {
          lung_prediction: lungPrediction,
          cardiac_prediction: cardiacPrediction,
          fused_prediction: fusedPrediction,
          treatment_recommendations: treatmentRecommendations
        },
        status: 'pending_review',
        aiSuggestion: generateAISuggestion(fusedPrediction),
        
        // QA & Monitoring fields (Task 11.1)
        modelVersions: modelVersions,
        confidenceIntervals: result.confidence_intervals || {},
        explainability: {
          gradCamHeatmaps: explainability.grad_cam_heatmaps || {},
          shapValues: explainability.shap_values || {},
          pathophysiologyExplanation: explainability.pathophysiology_explanation || '',
          differentialDiagnosis: explainability.differential_diagnosis || []
        },
        processingTime: processingTime,
        confidenceScores: result.confidence_scores || {}
      });
      
      console.log('✓ Advanced prediction saved with ID:', prediction._id);
      
      // Notifications removed - no user system
      
      // Return comprehensive response
      res.json({
        predictionId: prediction._id,
        lungPrediction: {
          diseases: lungPrediction.diseases || {},
          heatmaps: lungPrediction.heatmaps || {},
          measurements: lungPrediction.measurements || {}
        },
        cardiacPrediction: {
          ecgDiagnosis: cardiacPrediction.ecg_diagnosis || {},
          riskScores: cardiacPrediction.risk_scores || {},
          shapValues: cardiacPrediction.shap_values || {}
        },
        fusedPrediction: {
          primaryDiagnosis: fusedPrediction.primary_diagnosis || '',
          comorbidities: fusedPrediction.comorbidities || [],
          urgency: fusedPrediction.urgency || 'routine',
          integratedFindings: fusedPrediction.integrated_findings || []
        },
        treatmentRecommendations: {
          medications: treatmentRecommendations.medications || [],
          procedures: treatmentRecommendations.procedures || [],
          followUp: treatmentRecommendations.follow_up || {},
          contraindications: treatmentRecommendations.contraindications || []
        },
        explainability: {
          gradCam: explainability.grad_cam_heatmaps || {},
          shap: explainability.shap_values || {},
          pathophysiology: explainability.pathophysiology_explanation || '',
          differentialDiagnosis: explainability.differential_diagnosis || []
        },
        modelVersions: modelVersions,
        processingTime: processingTime,
        timestamp: prediction.timestamp
      });
      
    } catch (dbErr) {
      console.error('⚠️ Failed to save advanced prediction:', dbErr);
      // Still return results even if DB save fails
      res.json({
        lungPrediction: lungPrediction,
        cardiacPrediction: cardiacPrediction,
        fusedPrediction: fusedPrediction,
        treatmentRecommendations: treatmentRecommendations,
        explainability: explainability,
        modelVersions: modelVersions,
        processingTime: processingTime,
        warning: 'Kết quả đã được tạo nhưng không lưu vào database'
      });
    }
    
  } catch (err) {
    console.error('❌ Error /api/diagnose/advanced:', err);
    res.status(500).json({
      error: 'Lỗi server khi xử lý chẩn đoán nâng cao',
      details: err.message
    });
  }
});

// ========== History endpoint (no auth, optional filtering) ==========
app.get('/history', async (req, res) => {
  const { disease, start_date, end_date, patientId } = req.query;
  let query = {}; // No user filter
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

// ========== Temporal Analysis API (no auth) ==========
app.get('/api/temporal/compare/:patientId', async (req, res) => {
  try {
    const { patientId } = req.params;
    
    // Get all predictions for this patient (no user filter)
    const predictions = await Prediction.find({ 
      patient: patientId
    })
      .sort({ timestamp: 1 })
      .populate('patient', 'name mrn');
    
    if (predictions.length < 2) {
      return res.status(400).json({ 
        error: 'Need at least 2 studies for temporal comparison',
        count: predictions.length
      });
    }
    
    // Prepare studies for temporal analysis
    const studies = predictions.map(pred => ({
      date: pred.timestamp,
      predictions: pred.results.probabilities || pred.results,
      measurements: pred.results.measurements || {},
      image_path: pred.xrayPath || null
    }));
    
    // Call Python ML service for temporal analysis
    const axios = require('axios');
    const ML_SERVICE_URL = process.env.ML_SERVICE_URL || 'http://localhost:5001';
    
    try {
      const response = await axios.post(`${ML_SERVICE_URL}/temporal/analyze`, {
        patient_id: patientId,
        studies: studies
      }, {
        timeout: 30000 // 30 second timeout
      });
      
      res.json({
        patient: predictions[0].patient,
        analysis: response.data
      });
    } catch (mlError) {
      console.error('ML service error:', mlError.message);
      res.status(500).json({ 
        error: 'Temporal analysis service unavailable',
        details: mlError.message
      });
    }
    
  } catch (err) {
    console.error('Temporal analysis error:', err);
    res.status(500).json({ error: 'Cannot perform temporal analysis' });
  }
});

// Get progression trends for a specific disease (no auth)
app.get('/api/temporal/trends/:patientId', async (req, res) => {
  try {
    const { patientId } = req.params;
    const { disease } = req.query;
    
    if (!disease) {
      return res.status(400).json({ 
        error: 'Missing disease parameter',
        details: 'Please specify disease name (e.g., ?disease=cardiomegaly)'
      });
    }
    
    // Get all predictions for this patient (no user filter)
    const predictions = await Prediction.find({ 
      patient: patientId
    })
      .sort({ timestamp: 1 })
      .populate('patient', 'name mrn');
    
    if (predictions.length < 2) {
      return res.status(400).json({ 
        error: 'Need at least 2 studies for trend analysis',
        count: predictions.length
      });
    }
    
    // Extract disease-specific data over time
    const trendData = predictions.map(pred => {
      const probs = pred.results.probabilities || pred.results || {};
      const measurements = pred.results.measurements || {};
      
      return {
        date: pred.timestamp,
        probability: probs[disease] || 0,
        measurements: measurements[disease] || {},
        confidence: pred.confidenceScores?.[disease] || null
      };
    });
    
    // Calculate progression rate
    const firstProb = trendData[0].probability;
    const lastProb = trendData[trendData.length - 1].probability;
    const timeDiff = (new Date(trendData[trendData.length - 1].date) - new Date(trendData[0].date)) / (1000 * 60 * 60 * 24); // days
    const progressionRate = timeDiff > 0 ? (lastProb - firstProb) / timeDiff : 0;
    
    // Determine trend direction
    let trendDirection = 'stable';
    if (progressionRate > 0.5) trendDirection = 'worsening';
    else if (progressionRate < -0.5) trendDirection = 'improving';
    
    res.json({
      patient: predictions[0].patient,
      disease: disease,
      trendData: trendData,
      analysis: {
        firstProbability: firstProb,
        lastProbability: lastProb,
        progressionRate: progressionRate,
        trendDirection: trendDirection,
        totalStudies: predictions.length,
        timeSpan: timeDiff
      }
    });
    
  } catch (err) {
    console.error('Trend analysis error:', err);
    res.status(500).json({ error: 'Cannot perform trend analysis' });
  }
});

// Get comprehensive longitudinal report (no auth)
app.get('/api/temporal/report/:patientId', async (req, res) => {
  try {
    const { patientId } = req.params;
    
    // Get all predictions for this patient (no user filter)
    const predictions = await Prediction.find({ 
      patient: patientId
    })
      .sort({ timestamp: 1 })
      .populate('patient', 'name mrn dob sex')
      .populate('reviewedBy', 'name specialization');
    
    if (predictions.length === 0) {
      return res.status(404).json({ 
        error: 'No predictions found for this patient'
      });
    }
    
    const patient = predictions[0].patient;
    
    // Aggregate all diseases across all studies
    const diseaseHistory = {};
    const measurements = {};
    
    predictions.forEach(pred => {
      const probs = pred.results.probabilities || pred.results || {};
      const meas = pred.results.measurements || {};
      
      Object.entries(probs).forEach(([disease, prob]) => {
        if (!diseaseHistory[disease]) {
          diseaseHistory[disease] = [];
        }
        diseaseHistory[disease].push({
          date: pred.timestamp,
          probability: prob,
          status: pred.status,
          reviewedBy: pred.reviewedBy?.name || null
        });
      });
      
      Object.entries(meas).forEach(([metric, value]) => {
        if (!measurements[metric]) {
          measurements[metric] = [];
        }
        measurements[metric].push({
          date: pred.timestamp,
          value: value
        });
      });
    });
    
    // Identify new findings (diseases that appeared in recent studies)
    const recentStudies = predictions.slice(-3); // Last 3 studies
    const olderStudies = predictions.slice(0, -3);
    
    const newFindings = [];
    if (olderStudies.length > 0) {
      const olderDiseases = new Set();
      olderStudies.forEach(pred => {
        const probs = pred.results.probabilities || pred.results || {};
        Object.keys(probs).forEach(disease => olderDiseases.add(disease));
      });
      
      recentStudies.forEach(pred => {
        const probs = pred.results.probabilities || pred.results || {};
        Object.entries(probs).forEach(([disease, prob]) => {
          if (!olderDiseases.has(disease) && prob > 30) {
            newFindings.push({
              disease: disease,
              firstDetected: pred.timestamp,
              probability: prob
            });
          }
        });
      });
    }
    
    // Generate summary
    const summary = {
      totalStudies: predictions.length,
      firstStudy: predictions[0].timestamp,
      lastStudy: predictions[predictions.length - 1].timestamp,
      timeSpan: (new Date(predictions[predictions.length - 1].timestamp) - new Date(predictions[0].timestamp)) / (1000 * 60 * 60 * 24), // days
      diseasesTracked: Object.keys(diseaseHistory).length,
      newFindings: newFindings.length,
      reviewedStudies: predictions.filter(p => p.status !== 'pending_review').length
    };
    
    res.json({
      patient: {
        id: patient._id,
        name: patient.name,
        mrn: patient.mrn,
        dob: patient.dob,
        sex: patient.sex
      },
      summary: summary,
      diseaseHistory: diseaseHistory,
      measurements: measurements,
      newFindings: newFindings,
      studies: predictions.map(p => ({
        id: p._id,
        date: p.timestamp,
        status: p.status,
        reviewedBy: p.reviewedBy?.name || null,
        aiSuggestion: p.aiSuggestion
      }))
    });
    
  } catch (err) {
    console.error('Longitudinal report error:', err);
    res.status(500).json({ error: 'Cannot generate longitudinal report' });
  }
});

// ========== Patients API (no auth) ==========
app.get('/patients', async (req, res) => {
  try {
    const patients = await Patient.find() // All patients, no user filter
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


// ========== Export Excel (no auth) ==========
app.get('/export_excel', async (req, res) => {
  const { disease, start_date, end_date } = req.query;
  let query = {}; // No user filter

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

// ========== Medical Records APIs (no auth) ==========

// Upload hồ sơ (PDF/JPG/PNG) + OCR preview
app.post('/records/upload', upload.array('files', 10), async (req, res) => {
  try {
    const { mrn, name, sex, dob, note, patientId } = req.body;

    // 1) Tạo / lấy Patient
    let patient;
    if (patientId) {
      patient = await Patient.findById(patientId);
      if (!patient) return res.status(400).json({ error: 'Invalid patientId' });
      // No access control check - anyone can access
    } else {
      patient = await Patient.create({
        mrn: mrn || undefined,
        name: name || 'Chưa đặt tên',
        sex: (sex === 'M' || sex === 'F') ? sex : 'O',
        dob: dob ? new Date(dob) : undefined,
        createdBy: null // No user association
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

// NEW: Parse OCR -> normalized fields cho cả Encounter (no auth)
app.post('/records/parse', async (req, res) => {
  try {
    const { encounterId } = req.body;
    if (!encounterId) return res.status(400).json({ error: 'Missing encounterId' });

    const enc = await Encounter.findById(encounterId).populate('patient');
    if (!enc) return res.status(404).json({ error: 'Encounter not found' });
    // No access control check - anyone can access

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

// NEW: Chẩn đoán từ Encounter.parsedFields + overrides (no auth)
app.post('/records/diagnose', async (req, res) => {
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
    
    // No access control check - anyone can access
    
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
    
    // Save prediction (no user association)
    try {
      const prediction = await Prediction.create({
        user: null, // No user authentication
        patient: enc.patient._id,
        encounter: enc._id,
        inputData: payload,
        results: result,
        status: 'pending_review',
        aiSuggestion: generateAISuggestion(result)
      });
      console.log('✓ Prediction saved from records');
      
      // Notifications removed - no user system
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


// Chi tiết encounter + doc preview (no auth)
app.get('/records/encounter/:id', async (req, res) => {
  try {
    const enc = await Encounter.findById(req.params.id).populate('patient');
    if (!enc) return res.status(404).json({ error: 'Not found' });
    // No access control check - anyone can access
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

// ========== ROLE-BASED ENDPOINTS REMOVED ==========
// All doctor, patient, admin, and notification endpoints have been removed
// since there is no authentication/authorization system anymore

// ========== ANALYTICS API ENDPOINTS (public access) ==========

// ========== ANALYTICS API ENDPOINTS (public access) ==========

// Disease trends over time
app.get('/api/analytics/disease-trends', async (req, res) => {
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
app.get('/api/analytics/risk-distribution', async (req, res) => {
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

// Doctor performance metrics (removed - no auth system)
// app.get('/api/analytics/doctor-performance', ...)

// Patient demographics (removed - no auth system)
// app.get('/api/analytics/patient-demographics', ...)

// Summary analytics for dashboard
app.get('/api/analytics/summary', async (req, res) => {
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

// ========== NOTIFICATION API ENDPOINTS REMOVED ==========
// All notification endpoints have been removed since there is no user system

// ========== Socket.io Connection Management REMOVED ==========
// Socket.io and notification system removed since there is no authentication

// ========== Global Error Handler ==========
app.use((err, req, res, next) => {
  console.error('❌ Unhandled error:', err);
  res.status(500).json({ error: 'Internal server error', message: err.message });
});

// ========== Server Startup ==========
const PORT = process.env.PORT || 5001;
if (process.env.NODE_ENV !== 'test') {
  httpServer.listen(PORT, () => {
    console.log('');
    console.log('🚀 AI Inference Server Started');
    console.log(`   Port: ${PORT}`);
    console.log(`   Mode: AI Only (No Database)`);
    console.log(`   Endpoints:`);
    console.log(`   - GET  /health`);
    console.log(`   - POST /api/xray/detect`);
    console.log('');
  });
}

// Export app for testing
module.exports = app;
