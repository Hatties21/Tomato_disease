/**
 * Cardiac Risk Assessment API Routes
 * 
 * Provides endpoints for multi-modal cardiac risk assessment using
 * X-ray images, clinical data, and ECG signals.
 */

const express = require('express');
const router = express.Router();
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

// Configure multer for file uploads
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    const uploadDir = path.join(__dirname, '../uploads/cardiac_risk');
    if (!fs.existsSync(uploadDir)) {
      fs.mkdirSync(uploadDir, { recursive: true });
    }
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => {
    const timestamp = Date.now();
    const ext = path.extname(file.originalname);
    cb(null, `${timestamp}_${file.fieldname}${ext}`);
  }
});

const upload = multer({
  storage: storage,
  limits: {
    fileSize: 50 * 1024 * 1024 // 50MB limit
  },
  fileFilter: (req, file, cb) => {
    // Accept images and CSV files
    const allowedTypes = /jpeg|jpg|png|dicom|dcm|csv/;
    const extname = allowedTypes.test(path.extname(file.originalname).toLowerCase());
    const mimetype = allowedTypes.test(file.mimetype) || file.mimetype === 'text/csv';
    
    if (extname && mimetype) {
      return cb(null, true);
    } else {
      cb(new Error('Invalid file type. Only JPEG, PNG, DICOM, and CSV files are allowed.'));
    }
  }
});

/**
 * POST /api/cardiac-risk/predict
 * 
 * Multi-modal cardiac risk prediction endpoint
 * 
 * Accepts:
 * - xray_image: X-ray image file (optional)
 * - ecg_signal: ECG signal CSV file (optional)
 * - clinical_data: JSON string with clinical features (optional)
 * - patient_metadata: JSON string with patient info (optional)
 * - options: JSON string with prediction options (optional)
 * 
 * Returns:
 * - risk_score: 0-100
 * - risk_category: Low/Medium/High/Critical
 * - confidence_interval: [lower, upper]
 * - modalities_used: ['xray', 'tabular', 'ecg']
 * - branch_scores: {xray: X, tabular: Y, ecg: Z}
 * - explanations: {shap, gradcam, attention}
 * 
 * Implements:
 * - Requirement 12.1: Multi-modal prediction API
 * - Requirement 12.2: Multipart form data handling
 * - Requirement 12.3: JSON response structure
 * - Requirement 12.4: Input validation
 */
router.post('/predict', upload.fields([
  { name: 'xray_image', maxCount: 1 },
  { name: 'ecg_signal', maxCount: 1 }
]), async (req, res) => {
  try {
    console.log('📥 Cardiac risk prediction request received');
    
    // Parse JSON fields
    let clinicalData = null;
    let patientMetadata = null;
    let options = {};
    
    if (req.body.clinical_data) {
      try {
        clinicalData = JSON.parse(req.body.clinical_data);
      } catch (e) {
        return res.status(400).json({
          success: false,
          error: 'Invalid clinical_data JSON format'
        });
      }
    }
    
    if (req.body.patient_metadata) {
      try {
        patientMetadata = JSON.parse(req.body.patient_metadata);
      } catch (e) {
        return res.status(400).json({
          success: false,
          error: 'Invalid patient_metadata JSON format'
        });
      }
    }
    
    if (req.body.options) {
      try {
        options = JSON.parse(req.body.options);
      } catch (e) {
        return res.status(400).json({
          success: false,
          error: 'Invalid options JSON format'
        });
      }
    }
    
    // Validate at least one modality present
    const hasXray = req.files && req.files.xray_image;
    const hasECG = req.files && req.files.ecg_signal;
    const hasClinical = clinicalData !== null;
    
    if (!hasXray && !hasECG && !hasClinical) {
      return res.status(400).json({
        success: false,
        error: 'At least one modality (xray_image, ecg_signal, or clinical_data) is required'
      });
    }
    
    // Validate clinical data if provided (only if user wants full clinical prediction)
    if (hasClinical) {
      const requiredFields = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                             'restecg', 'thalach', 'exang', 'oldpeak', 
                             'slope', 'ca', 'thal'];
      const filledFields = requiredFields.filter(field => field in clinicalData && clinicalData[field] !== '');
      
      // Only validate if user started filling clinical data
      if (filledFields.length > 0) {
        const missingFields = requiredFields.filter(field => !(field in clinicalData) || clinicalData[field] === '');
        
        if (missingFields.length > 0) {
          return res.status(400).json({
            success: false,
            error: `Missing required clinical data fields: ${missingFields.join(', ')}`
          });
        }
      
      // Validate ranges (only if fields are filled)
      if (clinicalData.age && (clinicalData.age < 30 || clinicalData.age > 100)) {
        return res.status(400).json({
          success: false,
          error: 'Age must be between 30 and 100'
        });
      }
      
      if (clinicalData.trestbps && (clinicalData.trestbps < 90 || clinicalData.trestbps > 200)) {
        return res.status(400).json({
          success: false,
          error: 'Resting blood pressure must be between 90 and 200'
        });
      }
      }
    }
    
    // Prepare input for Python ML service
    const inputData = {
      xray_path: hasXray ? req.files.xray_image[0].path : null,
      ecg_path: hasECG ? req.files.ecg_signal[0].path : null,
      clinical_data: clinicalData,
      patient_metadata: patientMetadata,
      options: {
        ...options,
        fusion_mode: options.fusion_mode || 'ensemble'  // Default to ensemble
      }
    };
    
    console.log('🔄 Calling Python ML service...');
    console.log('  Modalities:', {
      xray: hasXray,
      ecg: hasECG,
      clinical: hasClinical
    });
    console.log('  Fusion mode:', inputData.options.fusion_mode);
    
    // Call Python ML service
    const result = await callPythonMLService(inputData);
    
    console.log('✅ Prediction successful');
    console.log('  Risk Score:', result.risk_score);
    console.log('  Risk Category:', result.risk_category);
    
    // Clean up uploaded files (optional - keep for debugging)
    // if (hasXray) fs.unlinkSync(req.files.xray_image[0].path);
    // if (hasECG) fs.unlinkSync(req.files.ecg_signal[0].path);
    
    // Return result
    res.json({
      success: true,
      data: result
    });
    
  } catch (error) {
    console.error('❌ Cardiac risk prediction error:', error);
    res.status(500).json({
      success: false,
      error: error.message || 'Internal server error'
    });
  }
});

/**
 * Call Python ML service for cardiac risk prediction
 */
function callPythonMLService(inputData) {
  return new Promise((resolve, reject) => {
    const pythonScript = path.join(__dirname, '../../ml_service/cardiac_risk_cli.py');
    
    // Spawn Python process
    const python = spawn('python', [pythonScript]);
    
    let stdout = '';
    let stderr = '';
    
    // Send input data via stdin
    python.stdin.write(JSON.stringify(inputData));
    python.stdin.end();
    
    // Collect stdout
    python.stdout.on('data', (data) => {
      stdout += data.toString();
    });
    
    // Collect stderr
    python.stderr.on('data', (data) => {
      stderr += data.toString();
    });
    
    // Handle process completion
    python.on('close', (code) => {
      // Always log stderr for debugging
      if (stderr) {
        console.log('Python stderr:', stderr);
      }
      
      if (code !== 0) {
        console.error('Python process failed with code:', code);
        reject(new Error(`Python process exited with code ${code}: ${stderr}`));
        return;
      }
      
      try {
        // Extract only the last line (JSON output) from stdout
        // Python may print log messages before the JSON
        const lines = stdout.trim().split('\n');
        const jsonLine = lines[lines.length - 1];
        const result = JSON.parse(jsonLine);
        resolve(result);
      } catch (e) {
        console.error('Failed to parse Python output:', stdout);
        reject(new Error('Failed to parse ML service response'));
      }
    });
    
    // Handle errors
    python.on('error', (error) => {
      reject(new Error(`Failed to start Python process: ${error.message}`));
    });
  });
}

/**
 * GET /api/cardiac-risk/health
 * 
 * Health check endpoint for ML service
 */
router.get('/health', async (req, res) => {
  try {
    const pythonScript = path.join(__dirname, '../../ml_service/cardiac_risk_cli.py');
    
    const python = spawn('python', [pythonScript, '--health']);
    
    let stdout = '';
    let stderr = '';
    
    python.stdout.on('data', (data) => {
      stdout += data.toString();
    });
    
    python.stderr.on('data', (data) => {
      stderr += data.toString();
    });
    
    python.on('close', (code) => {
      if (code !== 0) {
        return res.status(503).json({
          success: false,
          error: 'ML service is not healthy',
          details: stderr
        });
      }
      
      try {
        const health = JSON.parse(stdout);
        res.json({
          success: true,
          data: health
        });
      } catch (e) {
        res.status(500).json({
          success: false,
          error: 'Failed to parse health check response'
        });
      }
    });
    
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

module.exports = router;
