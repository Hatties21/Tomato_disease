# Backend Security Module

This module implements security features for the Express backend server.

## Features

### 1. HTTPS and TLS Configuration
**Validates: Requirements 19.2**

Configures HTTPS server with TLS 1.2+ for secure data transmission.

```javascript
const { HTTPSConfig, enforceHTTPS, securityHeaders } = require('./security/https_config');

// Initialize HTTPS configuration
const httpsConfig = new HTTPSConfig({
  enableHTTPS: true,
  certPath: './certs/server.crt',
  keyPath: './certs/server.key',
  httpsPort: 443,
  httpPort: 80,
  redirectHTTP: true,
  minVersion: 'TLSv1.2',
  maxVersion: 'TLSv1.3'
});

// Create and start HTTPS server
const server = httpsConfig.startServers(app, (server) => {
  console.log('HTTPS server started');
});
```

### 2. Security Middleware

```javascript
const {
  DataEncryptor,
  PatientAnonymizer,
  PIIRedactor,
  TemporaryFileManager,
  AuditLogger
} = require('./security/security_middleware');

// Initialize security components
const encryptor = new DataEncryptor(process.env.ENCRYPTION_KEY);
const anonymizer = new PatientAnonymizer();
const redactor = new PIIRedactor();
const fileManager = new TemporaryFileManager(
  ['uploads/xrays', 'uploads/ecg'],
  300  // 5 minutes
);
const auditLogger = new AuditLogger();

// Start background file cleanup
fileManager.startBackgroundCleanup(60);  // Every minute
```

### 3. Data Encryption

```javascript
// Encrypt patient data
const patientData = {
  patient_id: 'P12345',
  name: 'John Doe',
  age: 45
};

const encrypted = encryptor.encrypt(patientData);
console.log('Encrypted:', encrypted);

// Decrypt data
const decrypted = encryptor.decrypt(encrypted);
console.log('Decrypted:', decrypted);

// Encrypt file
encryptor.encryptFile('patient_data.json', 'patient_data.enc');

// Decrypt file
const data = encryptor.decryptFile('patient_data.enc');
```

### 4. Patient Anonymization

```javascript
// Anonymize patient ID
const anonId = anonymizer.anonymizeId('P12345');
console.log('Anonymized ID:', anonId);  // ANON_ABC123DEF456

// Anonymize patient data
const patientData = {
  patient_id: 'P12345',
  name: 'John Doe',
  email: 'john@example.com',
  age: 45
};

const anonymized = anonymizer.anonymizeData(patientData);
console.log('Anonymized:', anonymized);
// { patient_id: 'ANON_ABC123DEF456', name: '[REDACTED]', email: '[REDACTED]', age: 45 }
```

### 5. PII Redaction

```javascript
// Redact PII from text
const text = "Patient P12345 with email john.doe@example.com";
const redacted = redactor.redact(text);
console.log('Redacted:', redacted);
// "Patient [REDACTED] with email [REDACTED]"

// Redact PII from object
const data = {
  patient_id: 'P12345',
  email: 'john@example.com',
  age: 45
};

const redactedData = redactor.redactObject(data);
console.log('Redacted data:', redactedData);
// { patient_id: '[REDACTED]', email: '[REDACTED]', age: 45 }
```

### 6. Temporary File Management

```javascript
// Register uploaded file
fileManager.registerFile('/uploads/xrays/temp_xray.png');

// Manually cleanup old files
const deletedCount = fileManager.cleanupOldFiles();
console.log(`Deleted ${deletedCount} files`);

// Cleanup all files
fileManager.cleanupAll();

// Stop background cleanup
fileManager.stopBackgroundCleanup();
```

### 7. Audit Logging

```javascript
// Log prediction request
auditLogger.logPredictionRequest(
  'ANON_ABC123',  // anonymized patient ID
  ['xray', 'tabular', 'ecg'],
  'late_fusion',
  'success',
  1850.5  // inference time
);

// Log file upload
auditLogger.logFileUpload(
  'user123',
  'xray_001.png',
  'image/png',
  2048576,
  'success'
);

// Log data access
auditLogger.logDataAccess(
  'user123',
  'ANON_ABC123',
  'patient_record',
  'read',
  'success'
);

// Log error
auditLogger.logError(
  'predict',
  'ecg_branch',
  'Invalid ECG signal format',
  'user123',
  'Error stack trace...'
);
```

## Generating SSL Certificates

### For Development (Self-Signed)

**Linux/Mac:**
```bash
cd backend/security
chmod +x generate_certs.sh
./generate_certs.sh
```

**Windows:**
```cmd
cd backend\security
generate_certs.bat
```

**Using Node.js:**
```javascript
const { HTTPSConfig } = require('./security/https_config');

// Generate self-signed certificate
HTTPSConfig.generateSelfSignedCert('./certs');
```

### For Production

Obtain certificates from a trusted Certificate Authority (CA):
- Let's Encrypt (free, automated)
- DigiCert
- Comodo
- GoDaddy

Place certificates in `backend/certs/`:
- `server.crt` - Certificate file
- `server.key` - Private key file
- `ca.crt` - CA bundle (optional)

## Environment Variables

```bash
# Encryption
ENCRYPTION_KEY=your-encryption-key

# Anonymization
ANONYMIZATION_SALT=your-salt-string

# SSL/TLS
SSL_CERT_PATH=./certs/server.crt
SSL_KEY_PATH=./certs/server.key
SSL_CA_PATH=./certs/ca.crt

# Ports
HTTPS_PORT=443
HTTP_PORT=80
```

## Integration with Express Server

```javascript
const express = require('express');
const { HTTPSConfig, enforceHTTPS, securityHeaders } = require('./security/https_config');
const {
  DataEncryptor,
  PatientAnonymizer,
  PIIRedactor,
  TemporaryFileManager,
  AuditLogger
} = require('./security/security_middleware');

const app = express();

// Apply security headers
app.use(securityHeaders);

// Enforce HTTPS (redirect HTTP to HTTPS)
if (process.env.NODE_ENV === 'production') {
  app.use(enforceHTTPS);
}

// Initialize security components
const encryptor = new DataEncryptor();
const anonymizer = new PatientAnonymizer();
const redactor = new PIIRedactor();
const fileManager = new TemporaryFileManager(
  ['uploads/xrays', 'uploads/ecg', 'tmp'],
  300  // 5 minutes
);
const auditLogger = new AuditLogger();

// Start background file cleanup
fileManager.startBackgroundCleanup(60);

// Cleanup on exit
process.on('SIGINT', () => {
  fileManager.stopBackgroundCleanup();
  fileManager.cleanupAll();
  process.exit(0);
});

// Example endpoint with security
app.post('/api/cardiac-risk/predict', upload.fields([
  { name: 'xray_image', maxCount: 1 },
  { name: 'ecg_signal', maxCount: 1 }
]), async (req, res) => {
  const startTime = Date.now();
  
  try {
    // Register uploaded files for cleanup
    if (req.files.xray_image) {
      fileManager.registerFile(req.files.xray_image[0].path);
    }
    if (req.files.ecg_signal) {
      fileManager.registerFile(req.files.ecg_signal[0].path);
    }
    
    // Parse clinical data
    const clinicalData = JSON.parse(req.body.clinical_data);
    
    // Anonymize patient ID
    const patientId = req.body.patient_id;
    const anonPatientId = anonymizer.anonymizeId(patientId);
    
    // Call ML service for prediction
    // ... prediction logic ...
    
    // Log prediction request
    const inferenceTime = Date.now() - startTime;
    auditLogger.logPredictionRequest(
      anonPatientId,
      ['xray', 'tabular', 'ecg'],
      'late_fusion',
      'success',
      inferenceTime
    );
    
    // Return result
    res.json({
      success: true,
      patient_id: anonPatientId,
      risk_score: result.risk_score,
      risk_category: result.risk_category
    });
    
  } catch (error) {
    // Log error
    auditLogger.logError(
      'predict',
      'cardiac_risk_api',
      error.message,
      req.user?.id,
      error.stack
    );
    
    res.status(500).json({
      success: false,
      error: redactor.redact(error.message)
    });
  }
});

// Create HTTPS server
const httpsConfig = new HTTPSConfig({
  enableHTTPS: process.env.NODE_ENV === 'production',
  httpsPort: process.env.HTTPS_PORT || 443,
  httpPort: process.env.HTTP_PORT || 80
});

httpsConfig.startServers(app);
```

## Security Best Practices

1. **Always use HTTPS in production** - Set `NODE_ENV=production`
2. **Store encryption keys securely** - Use environment variables or secret managers
3. **Anonymize patient IDs** - Before logging or storing
4. **Redact PII from logs** - Use PIIRedactor for all log messages
5. **Clean up temporary files** - Register all uploads with TemporaryFileManager
6. **Log all security events** - Use AuditLogger for compliance
7. **Use strong TLS configuration** - TLS 1.2+ with secure cipher suites
8. **Rotate encryption keys** - Periodically update encryption keys
9. **Monitor audit logs** - Regularly review for suspicious activity
10. **Keep dependencies updated** - Run `npm audit` regularly

## Testing

Run security tests:

```bash
cd backend
npm test -- tests/security.test.js
```

## Requirements

- Node.js 14+
- OpenSSL (for certificate generation)

## License

Proprietary - Cardiac Risk Assessment System
