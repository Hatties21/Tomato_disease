# Security and Privacy Module

This module implements security and privacy features for the Cardiac Risk Assessment System.

## Features

### 1. Data Encryption (AES-256)
**Validates: Requirements 19.1**

Encrypts patient data at rest using AES-256 (Fernet symmetric encryption).

```python
from security import DataEncryptor

# Initialize with encryption key
encryptor = DataEncryptor(encryption_key='your-key-here')

# Or use environment variable
# export ENCRYPTION_KEY='your-key-here'
encryptor = DataEncryptor()

# Encrypt data
patient_data = {'patient_id': 'P12345', 'name': 'John Doe'}
encrypted = encryptor.encrypt_dict(patient_data)

# Decrypt data
decrypted = encryptor.decrypt_dict(encrypted)

# Save encrypted file
encryptor.save_encrypted(patient_data, 'patient_data.enc')

# Load encrypted file
data = encryptor.load_encrypted('patient_data.enc')
```

### 2. Patient ID Anonymization (SHA-256)
**Validates: Requirements 19.4**

Anonymizes patient identifiers using SHA-256 hashing with salt.

```python
from security import PatientAnonymizer

# Initialize with salt
anonymizer = PatientAnonymizer(salt='your-salt-here')

# Or use environment variable
# export ANONYMIZATION_SALT='your-salt-here'
anonymizer = PatientAnonymizer()

# Anonymize patient ID
anon_id = anonymizer.anonymize_id('P12345')
# Output: 'ANON_ABC123DEF456'

# Anonymize patient data
patient_data = {
    'patient_id': 'P12345',
    'name': 'John Doe',
    'age': 45
}
anonymized = anonymizer.anonymize_dict(patient_data)
# Output: {'patient_id': 'ANON_ABC123DEF456', 'name': '[REDACTED]', 'age': 45}

# Anonymize report
report = {
    'patient_id': 'P12345',
    'risk_score': 65.5,
    'risk_category': 'High'
}
anonymized_report = anonymizer.anonymize_report(report, enable_anonymization=True)
```

### 3. PII Redaction in Logs
**Validates: Requirements 19.3**

Redacts Personally Identifiable Information from log messages.

```python
from security import PIIRedactor

redactor = PIIRedactor()

# Redact text
text = "Patient P12345 with email john.doe@example.com"
redacted = redactor.redact(text)
# Output: "Patient [REDACTED] with email [REDACTED]"

# Redact dictionary
data = {
    'patient_id': 'P12345',
    'email': 'john@example.com',
    'age': 45
}
redacted_data = redactor.redact_dict(data)
# Output: {'patient_id': '[REDACTED]', 'email': '[REDACTED]', 'age': 45}

# Redact log message with context
log_msg = "Processing prediction for patient P12345"
context = {'patient_id': 'P12345', 'email': 'john@example.com'}
redacted_log = redactor.redact_log_message(log_msg, context)
```

### 4. Temporary File Cleanup
**Validates: Requirements 19.5**

Automatically cleans up temporary uploaded files after specified time.

```python
from security import TemporaryFileManager

# Initialize manager
manager = TemporaryFileManager(
    temp_dirs=['uploads/xrays', 'uploads/ecg'],
    max_age_seconds=300,  # 5 minutes
    cleanup_interval_seconds=60  # Check every minute
)

# Register temporary file
manager.register_file('/path/to/uploaded/file.png')

# Start background cleanup
manager.start_background_cleanup()

# Manually cleanup old files
deleted_count = manager.cleanup_old_files()

# Cleanup all files immediately
manager.cleanup_all()

# Stop background cleanup
manager.stop_background_cleanup()
```

### 5. Audit Logging
**Validates: Requirements 19.3, 18.3**

Logs audit events for security and compliance.

```python
from security import AuditLogger

# Initialize audit logger
audit_logger = AuditLogger(log_file='logs/audit.log')

# Log data access
audit_logger.log_data_access(
    user_id='user123',
    patient_id='ANON_ABC123',
    resource='patient_record',
    action='read',
    result='success'
)

# Log prediction request
audit_logger.log_prediction_request(
    patient_id='ANON_ABC123',
    modalities=['xray', 'tabular', 'ecg'],
    fusion_mode='late_fusion',
    result='success',
    inference_time=1850.5
)

# Log file upload
audit_logger.log_file_upload(
    user_id='user123',
    file_name='xray_001.png',
    file_type='image/png',
    file_size=2048576,
    result='success'
)

# Log error with context
audit_logger.log_error(
    action='predict',
    resource='ecg_branch',
    error='Invalid ECG signal format',
    user_id='user123',
    stack_trace='Traceback...'
)

# Get recent audit events
recent_events = audit_logger.get_recent_events(count=100)
```

## Environment Variables

Set these environment variables for security configuration:

```bash
# Encryption key (generate with DataEncryptor.generate_key())
export ENCRYPTION_KEY='your-base64-encoded-fernet-key'

# Anonymization salt
export ANONYMIZATION_SALT='your-secure-salt-string'
```

## Generating Encryption Key

```python
from security import DataEncryptor

# Generate new encryption key
key = DataEncryptor.generate_key()
print(f"ENCRYPTION_KEY={key}")
```

## Integration with Cardiac Risk Pipeline

The security module is integrated into the cardiac risk pipeline:

```python
from pipelines.cardiac_risk_pipeline import CardiacRiskPipeline
from security import (
    DataEncryptor,
    PatientAnonymizer,
    PIIRedactor,
    TemporaryFileManager,
    AuditLogger
)

# Initialize security components
encryptor = DataEncryptor()
anonymizer = PatientAnonymizer()
redactor = PIIRedactor()
file_manager = TemporaryFileManager(temp_dirs=['uploads/xrays', 'uploads/ecg'])
audit_logger = AuditLogger()

# Start background file cleanup
file_manager.start_background_cleanup()

# Initialize pipeline
pipeline = CardiacRiskPipeline()

# Register uploaded files for cleanup
file_manager.register_file(xray_path)
file_manager.register_file(ecg_path)

# Run prediction
result = pipeline.predict(
    xray_input=xray_input,
    tabular_input=tabular_input,
    ecg_input=ecg_input
)

# Anonymize result
anonymized_result = anonymizer.anonymize_report(result.__dict__)

# Log prediction request
audit_logger.log_prediction_request(
    patient_id=anonymizer.anonymize_id(patient_id),
    modalities=['xray', 'tabular', 'ecg'],
    fusion_mode='late_fusion',
    result='success',
    inference_time=result.inference_time
)

# Encrypt and save result
encryptor.save_encrypted(anonymized_result, 'results/encrypted_result.enc')
```

## Security Best Practices

1. **Encryption Keys**: Store encryption keys securely (e.g., AWS Secrets Manager, Azure Key Vault)
2. **Anonymization**: Always anonymize patient IDs in logs and reports
3. **PII Redaction**: Use PIIRedactor for all log messages
4. **File Cleanup**: Register all uploaded files for automatic cleanup
5. **Audit Logging**: Log all data access and prediction requests
6. **HTTPS/TLS**: Use TLS 1.2+ for data in transit (see backend security module)

## Testing

Run security module tests:

```bash
cd ml_service
python -m pytest tests/test_security.py -v
```

## Requirements

- Python 3.8+
- cryptography>=41.0.0
- hashlib (built-in)
- threading (built-in)

Install dependencies:

```bash
pip install cryptography
```

## License

Proprietary - Cardiac Risk Assessment System
