// server_ai_only.js
// Pure AI Inference Server - No MongoDB, No Database, No User Management
// Focus: X-ray detection, Cardiac risk assessment, Multi-modal AI predictions

const express = require('express');
const cors = require('cors');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { createServer } = require('http');
require('dotenv').config();

const app = express();
const httpServer = createServer(app);

// CORS setup - Allow all origins for AI inference
const corsOptions = {
  origin: '*',
  credentials: false
};
app.use(cors(corsOptions));

// Body parsers
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Serve static files (heatmaps, annotated images)
app.use('/uploads', express.static(path.join(__dirname, 'uploads')));

// File upload middleware
const upload = multer({ storage: multer.memoryStorage() });

// ========== Health Check ==========
app.get('/health', (req, res) => {
  res.json({ 
    status: 'ok', 
    message: 'AI Inference Server Running (Pure AI Mode)',
    timestamp: new Date().toISOString(),
    features: [
      'X-ray lung detection',
      'Cardiac risk assessment',
      'Multi-modal predictions'
    ]
  });
});

// ========== Helper Functions ==========

/**
 * Call Python ML service via spawn (local fallback)
 */
function runPredictLocal(payload) {
  return new Promise((resolve, reject) => {
    const script = path.join(__dirname, '../ml_service/predict.py');
    const python = process.env.PYTHON_PATH || 'python';
    const proc = spawn(python, [script], {
      cwd: path.join(__dirname, '..')  // Run from project root
    });
    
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

/**
 * Try ML service (HTTP); fallback to Python local if fails
 */
async function runPredict(payload) {
  const mlBase = process.env.ML_SERVICE_URL;
  const hasFetch = typeof fetch !== 'undefined';

  // Try ML service first if configured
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
  }

  // Fallback to local Python
  return runPredictLocal(payload);
}

/**
 * Generate AI suggestion from prediction results
 */
function generateAISuggestion(result) {
  const probs = result.probabilities || {};
  const highRiskDiseases = Object.entries(probs)
    .filter(([_, prob]) => {
      const probValue = typeof prob === 'number' ? prob : prob?.probability || 0;
      return probValue > 70;
    })
    .map(([disease, prob]) => {
      const probValue = typeof prob === 'number' ? prob : prob.probability;
      return `${disease} (${probValue}%)`;
    });
  
  if (highRiskDiseases.length > 0) {
    return `⚠️ High risk detected: ${highRiskDiseases.join(', ')}. Recommend urgent consultation.`;
  }
  
  const mediumRiskDiseases = Object.entries(probs)
    .filter(([_, prob]) => {
      const probValue = typeof prob === 'number' ? prob : prob?.probability || 0;
      return probValue > 40 && probValue <= 70;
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

// ========== AI INFERENCE ENDPOINTS ==========

/**
 * X-ray Lung Detection Endpoint
 * POST /api/xray/detect
 * 
 * Features:
 * - Multi-disease detection with bounding boxes
 * - Grad-CAM heatmaps for explainability
 * - Triage classification (Critical/Urgent/Routine/Normal)
 * - Performance metrics
 */
app.post('/api/xray/detect', upload.single('image'), async (req, res) => {
  const startTime = Date.now();
  
  try {
    console.log('→ X-ray detection request received');
    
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
    const patientAge = req.body.patient_age ? parseInt(req.body.patient_age) : null;
    const patientGender = req.body.patient_gender || null;
    const viewPosition = req.body.view_position || null;
    const confidenceThreshold = req.body.confidence_threshold ? parseFloat(req.body.confidence_threshold) : 0.3;
    const enableHeatmaps = req.body.enable_heatmaps !== 'false';
    const enableTriage = req.body.enable_triage !== 'false';
    
    // Build payload for Python ML service
    const payload = {
      mode: 'xray_detection',
      image_path: imagePath,
      patient_metadata: {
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
    
    // Call Python ML service
    let result;
    try {
      result = await new Promise((resolve, reject) => {
        const script = path.join(__dirname, '../ml_service/xray_detect_cli.py');
        const python = process.env.PYTHON_PATH || 'python';
        const proc = spawn(python, [script], {
          cwd: path.join(__dirname, '..')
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
              resolve(JSON.parse(stdout.trim()));
            } catch (e) {
              console.error('JSON parse error:', e);
              reject(new Error('Invalid JSON from Python service'));
            }
          }
        });
        
        proc.on('error', err => reject(err));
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
    
    // Return successful response
    res.json({
      success: true,
      image_id: imageId,
      timestamp: new Date().toISOString(),
      triage_level: triageLevel,
      triage_priority_score: triagePriorityScore,
      detections: detections,
      findings_summary: findingsSummary,
      heatmaps: heatmaps,
      annotated_image_path: annotatedImagePath,
      performance: performance,
      ai_suggestion: generateAISuggestion({ probabilities: findingsSummary })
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

/**
 * Cardiac Risk Assessment Endpoint
 * POST /api/cardiac-risk/predict
 * 
 * Features:
 * - Multi-modal input (X-ray, ECG, clinical data)
 * - Risk score (0-100%)
 * - Risk category (Low/Medium/High/Critical)
 * - Explainability (SHAP, Grad-CAM, Attention)
 */
app.post('/api/cardiac-risk/predict', upload.fields([
  { name: 'xray_image', maxCount: 1 },
  { name: 'ecg_signal', maxCount: 1 }
]), async (req, res) => {
  const startTime = Date.now();
  
  try {
    console.log('→ Cardiac risk assessment request received');
    
    // Parse clinical data
    const clinicalData = req.body.clinical_data ? JSON.parse(req.body.clinical_data) : null;
    const options = req.body.options ? JSON.parse(req.body.options) : {};
    
    // Validate at least one modality
    if (!req.files?.xray_image && !req.files?.ecg_signal && !clinicalData) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'MISSING_MODALITY',
          message: 'At least one modality is required',
          details: 'Please provide X-ray image, ECG signal, or clinical data',
          timestamp: new Date().toISOString()
        }
      });
    }
    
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
    
    // Build payload for ML service
    const payload = {
      mode: 'cardiac_risk',
      xray_path: savedXrayPath,
      ecg_path: savedEcgPath,
      clinical_data: clinicalData,
      options: options
    };
    
    console.log('→ Calling ML service for cardiac risk assessment...');
    
    // Call ML service
    let result;
    try {
      result = await runPredict(payload);
      console.log('✓ ML service returned cardiac risk results');
    } catch (mlError) {
      console.error('❌ ML Service error:', mlError);
      return res.status(500).json({
        success: false,
        error: {
          code: 'INFERENCE_FAILED',
          message: 'Cardiac risk assessment failed',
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
          code: 'INFERENCE_FAILED',
          message: result.error,
          details: result.details || '',
          timestamp: new Date().toISOString()
        }
      });
    }
    
    // Return successful response
    // predict.py returns: {probabilities, explanations, treatment_recommendations, personalized_summary}
    // We need to extract cardiac risk from probabilities.heart
    const heartRisk = result.probabilities?.heart || 0;
    const riskCategory = heartRisk > 70 ? 'high' : heartRisk > 40 ? 'medium' : 'low';
    
    res.json({
      success: true,
      timestamp: new Date().toISOString(),
      risk_score: heartRisk,
      risk_category: riskCategory,
      confidence_interval: null,
      modalities_used: savedXrayPath ? ['xray'] : [],
      probabilities: result.probabilities || {},
      explanations: result.explanations || {},
      treatment_recommendations: result.treatment_recommendations || {},
      personalized_summary: result.personalized_summary || '',
      explainability: result.explanations || {},
      performance: {
        total_time_ms: Date.now() - startTime,
        inference_time_ms: result.inference_time_ms || 0
      },
      ai_suggestion: generateAISuggestion(result)
    });
    
  } catch (err) {
    console.error('❌ Error /api/cardiac-risk/predict:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'INTERNAL_ERROR',
        message: 'Internal server error during cardiac risk assessment',
        details: err.message,
        timestamp: new Date().toISOString()
      }
    });
  }
});

/**
 * Basic Diagnosis Endpoint (Legacy compatibility)
 * POST /diagnose
 */
app.post('/diagnose', upload.single('xray_image'), async (req, res) => {
  try {
    let payload = {};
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
      payload.xray_path = savedXrayPath;
    }
    
    // Add clinical data from body
    Object.assign(payload, req.body);
    
    console.log('→ Calling ML service with payload...');
    
    // Call ML service
    let result;
    try {
      result = await runPredict(payload);
      console.log('✓ ML service returned results');
    } catch (mlError) {
      console.error('❌ ML Service error:', mlError);
      return res.status(500).json({
        error: 'Prediction service error',
        details: mlError.message
      });
    }
    
    // Handle ML service errors
    if (result.error) {
      console.error('❌ ML service returned error:', result.error);
      return res.status(500).json({
        error: 'Prediction failed',
        details: result.error
      });
    }
    
    // Return results
    res.json({
      probabilities: result.probabilities || result,
      explanations: result.explanations || {},
      ai_suggestion: generateAISuggestion(result)
    });
    
  } catch (err) {
    console.error('❌ Error /diagnose:', err);
    res.status(500).json({
      error: 'Server error',
      details: err.message
    });
  }
});

// ========== Server Startup ==========
const PORT = process.env.PORT || 5000;
httpServer.listen(PORT, () => {
  console.log('='.repeat(60));
  console.log('🚀 AI Inference Server Started (Pure AI Mode)');
  console.log('='.repeat(60));
  console.log(`📡 Server running on port ${PORT}`);
  console.log(`🏥 Health check: http://localhost:${PORT}/health`);
  console.log('');
  console.log('📋 Available AI Endpoints:');
  console.log(`   • POST /api/xray/detect - X-ray lung detection`);
  console.log(`   • POST /api/cardiac-risk/predict - Cardiac risk assessment`);
  console.log(`   • POST /diagnose - Basic diagnosis (legacy)`);
  console.log('');
  console.log('✨ Features:');
  console.log('   • Multi-disease detection');
  console.log('   • Grad-CAM heatmaps');
  console.log('   • Triage classification');
  console.log('   • Multi-modal predictions');
  console.log('   • Explainability (SHAP, Attention)');
  console.log('');
  console.log('🎯 Pure AI Mode: No database, No user management');
  console.log('='.repeat(60));
});

module.exports = app;
