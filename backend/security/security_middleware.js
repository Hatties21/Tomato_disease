/**
 * Security Middleware Module
 * 
 * Provides security middleware for Express application including:
 * - Data encryption
 * - Patient anonymization
 * - PII redaction
 * - Temporary file cleanup
 * - Audit logging
 */

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

/**
 * Data Encryptor (Node.js implementation)
 */
class DataEncryptor {
  constructor(encryptionKey = null) {
    this.algorithm = 'aes-256-gcm';
    
    // Get encryption key from environment or parameter
    const keyString = encryptionKey || process.env.ENCRYPTION_KEY;
    if (!keyString) {
      throw new Error('Encryption key not provided. Set ENCRYPTION_KEY environment variable.');
    }
    
    // Derive 32-byte key from string
    this.key = crypto.scryptSync(keyString, 'salt', 32);
  }

  encrypt(data) {
    const dataString = typeof data === 'string' ? data : JSON.stringify(data);
    
    // Generate random IV
    const iv = crypto.randomBytes(16);
    
    // Create cipher
    const cipher = crypto.createCipheriv(this.algorithm, this.key, iv);
    
    // Encrypt data
    let encrypted = cipher.update(dataString, 'utf8', 'hex');
    encrypted += cipher.final('hex');
    
    // Get auth tag
    const authTag = cipher.getAuthTag();
    
    // Return IV + authTag + encrypted data
    return {
      iv: iv.toString('hex'),
      authTag: authTag.toString('hex'),
      encrypted: encrypted
    };
  }

  decrypt(encryptedData) {
    const { iv, authTag, encrypted } = encryptedData;
    
    // Create decipher
    const decipher = crypto.createDecipheriv(
      this.algorithm,
      this.key,
      Buffer.from(iv, 'hex')
    );
    
    // Set auth tag
    decipher.setAuthTag(Buffer.from(authTag, 'hex'));
    
    // Decrypt
    let decrypted = decipher.update(encrypted, 'hex', 'utf8');
    decrypted += decipher.final('utf8');
    
    return decrypted;
  }

  encryptFile(filePath, outputPath) {
    const data = fs.readFileSync(filePath, 'utf8');
    const encrypted = this.encrypt(data);
    fs.writeFileSync(outputPath, JSON.stringify(encrypted));
  }

  decryptFile(filePath) {
    const encryptedData = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    return this.decrypt(encryptedData);
  }
}

/**
 * Patient Anonymizer (Node.js implementation)
 */
class PatientAnonymizer {
  constructor(salt = null) {
    this.salt = salt || process.env.ANONYMIZATION_SALT || 'cardiac_risk_default_salt_2024';
  }

  anonymizeId(patientId) {
    if (!patientId) return '';
    
    const hash = crypto
      .createHash('sha256')
      .update(patientId + this.salt)
      .digest('hex');
    
    return `ANON_${hash.substring(0, 16).toUpperCase()}`;
  }

  anonymizeData(data, fieldsToAnonymize = null) {
    const piiFields = fieldsToAnonymize || [
      'patient_id', 'name', 'full_name', 'first_name', 'last_name',
      'email', 'phone', 'address', 'ssn', 'mrn'
    ];
    
    const anonymized = { ...data };
    
    for (const field of piiFields) {
      if (field in anonymized) {
        if (field === 'patient_id' || field === 'mrn') {
          anonymized[field] = this.anonymizeId(String(anonymized[field]));
        } else {
          anonymized[field] = '[REDACTED]';
        }
      }
    }
    
    return anonymized;
  }
}

/**
 * PII Redactor (Node.js implementation)
 */
class PIIRedactor {
  constructor() {
    this.piiPatterns = {
      email: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b/g,
      phone: /\b\d{3}[-.]?\d{3}[-.]?\d{4}\b/g,
      ssn: /\b\d{3}-\d{2}-\d{4}\b/g,
      patientId: /\b[P]\d{5,10}\b/g
    };
    
    this.piiFields = [
      'patient_id', 'name', 'email', 'phone', 'address', 'ssn', 'password'
    ];
  }

  redact(text) {
    if (!text) return text;
    
    let redacted = text;
    
    for (const [name, pattern] of Object.entries(this.piiPatterns)) {
      redacted = redacted.replace(pattern, '[REDACTED]');
    }
    
    return redacted;
  }

  redactObject(obj) {
    if (typeof obj !== 'object' || obj === null) {
      return obj;
    }
    
    const redacted = {};
    
    for (const [key, value] of Object.entries(obj)) {
      if (this.piiFields.includes(key.toLowerCase())) {
        redacted[key] = '[REDACTED]';
      } else if (typeof value === 'string') {
        redacted[key] = this.redact(value);
      } else if (typeof value === 'object') {
        redacted[key] = this.redactObject(value);
      } else {
        redacted[key] = value;
      }
    }
    
    return redacted;
  }
}

/**
 * Temporary File Manager (Node.js implementation)
 */
class TemporaryFileManager {
  constructor(tempDirs = [], maxAgeSeconds = 300) {
    this.tempDirs = tempDirs;
    this.maxAgeSeconds = maxAgeSeconds;
    this.registeredFiles = new Map();
    this.cleanupInterval = null;
  }

  registerFile(filePath) {
    this.registeredFiles.set(filePath, Date.now());
  }

  unregisterFile(filePath) {
    this.registeredFiles.delete(filePath);
  }

  cleanupOldFiles() {
    const now = Date.now();
    let deletedCount = 0;
    
    // Cleanup registered files
    for (const [filePath, timestamp] of this.registeredFiles.entries()) {
      const age = (now - timestamp) / 1000;
      
      if (age > this.maxAgeSeconds) {
        try {
          if (fs.existsSync(filePath)) {
            fs.unlinkSync(filePath);
            console.log(`🗑️  Deleted temporary file: ${filePath}`);
            deletedCount++;
          }
          this.registeredFiles.delete(filePath);
        } catch (err) {
          console.error(`Failed to delete ${filePath}:`, err.message);
        }
      }
    }
    
    // Cleanup temp directories
    for (const tempDir of this.tempDirs) {
      if (fs.existsSync(tempDir)) {
        deletedCount += this.cleanupDirectory(tempDir, now);
      }
    }
    
    return deletedCount;
  }

  cleanupDirectory(directory, currentTime) {
    let deletedCount = 0;
    
    try {
      const files = fs.readdirSync(directory);
      
      for (const file of files) {
        const filePath = path.join(directory, file);
        const stats = fs.statSync(filePath);
        
        if (stats.isFile()) {
          const age = (currentTime - stats.mtimeMs) / 1000;
          
          if (age > this.maxAgeSeconds) {
            try {
              fs.unlinkSync(filePath);
              console.log(`🗑️  Deleted old file: ${filePath}`);
              deletedCount++;
            } catch (err) {
              console.error(`Failed to delete ${filePath}:`, err.message);
            }
          }
        }
      }
    } catch (err) {
      console.error(`Error cleaning directory ${directory}:`, err.message);
    }
    
    return deletedCount;
  }

  startBackgroundCleanup(intervalSeconds = 60) {
    if (this.cleanupInterval) {
      console.warn('Background cleanup already running');
      return;
    }
    
    this.cleanupInterval = setInterval(() => {
      const deleted = this.cleanupOldFiles();
      if (deleted > 0) {
        console.log(`🧹 Background cleanup deleted ${deleted} files`);
      }
    }, intervalSeconds * 1000);
    
    console.log('✅ Started background file cleanup');
  }

  stopBackgroundCleanup() {
    if (this.cleanupInterval) {
      clearInterval(this.cleanupInterval);
      this.cleanupInterval = null;
      console.log('⏹️  Stopped background file cleanup');
    }
  }

  cleanupAll() {
    for (const [filePath] of this.registeredFiles.entries()) {
      try {
        if (fs.existsSync(filePath)) {
          fs.unlinkSync(filePath);
        }
      } catch (err) {
        console.error(`Failed to delete ${filePath}:`, err.message);
      }
    }
    this.registeredFiles.clear();
  }
}

/**
 * Audit Logger (Node.js implementation)
 */
class AuditLogger {
  constructor(logFile = null) {
    this.logFile = logFile || path.join(__dirname, '../../logs/audit.log');
    
    // Ensure log directory exists
    const logDir = path.dirname(this.logFile);
    if (!fs.existsSync(logDir)) {
      fs.mkdirSync(logDir, { recursive: true });
    }
  }

  log(eventType, action, resource, result, options = {}) {
    const entry = {
      timestamp: new Date().toISOString(),
      event_type: eventType,
      action: action,
      resource: resource,
      result: result,
      user_id: options.userId || 'anonymous',
      patient_id: options.patientId || 'N/A',
      ...options.details
    };
    
    if (options.error) {
      entry.error = options.error;
    }
    
    // Append to log file
    fs.appendFileSync(this.logFile, JSON.stringify(entry) + '\n');
  }

  logPredictionRequest(patientId, modalities, fusionMode, result, inferenceTime = null, error = null) {
    this.log('prediction_request', 'predict', 'cardiac_risk_model', result, {
      patientId: patientId,
      details: {
        modalities: modalities,
        fusion_mode: fusionMode,
        inference_time_ms: inferenceTime
      },
      error: error
    });
  }

  logFileUpload(userId, fileName, fileType, fileSize, result, error = null) {
    this.log('file_upload', 'upload', 'file_storage', result, {
      userId: userId,
      details: {
        file_name: fileName,
        file_type: fileType,
        file_size_bytes: fileSize
      },
      error: error
    });
  }

  logDataAccess(userId, patientId, resource, action = 'read', result = 'success') {
    this.log('data_access', action, resource, result, {
      userId: userId,
      patientId: patientId
    });
  }

  logError(action, resource, error, userId = null, stackTrace = null) {
    this.log('error', action, resource, 'failure', {
      userId: userId,
      error: error,
      details: stackTrace ? { stack_trace: stackTrace } : {}
    });
  }
}

module.exports = {
  DataEncryptor,
  PatientAnonymizer,
  PIIRedactor,
  TemporaryFileManager,
  AuditLogger
};
