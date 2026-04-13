"""
Example Usage of Security Module

This script demonstrates how to use all security features in the cardiac risk assessment system.
"""

import os
import sys
import time
import tempfile

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from security import (
    DataEncryptor,
    PatientAnonymizer,
    PIIRedactor,
    TemporaryFileManager,
    AuditLogger
)


def example_data_encryption():
    """Example: Data encryption and decryption"""
    print("\n" + "="*60)
    print("1. DATA ENCRYPTION EXAMPLE")
    print("="*60)
    
    # Generate encryption key
    key = DataEncryptor.generate_key()
    print(f"Generated encryption key: {key[:20]}...")
    
    # Initialize encryptor
    encryptor = DataEncryptor(key)
    
    # Encrypt patient data
    patient_data = {
        'patient_id': 'P12345',
        'name': 'John Doe',
        'age': 45,
        'diagnosis': 'Hypertension',
        'risk_score': 65.5
    }
    
    print(f"\nOriginal data: {patient_data}")
    
    # Encrypt
    encrypted = encryptor.encrypt_dict(patient_data)
    print(f"Encrypted: {str(encrypted)[:80]}...")
    
    # Decrypt
    decrypted = encryptor.decrypt_dict(encrypted)
    print(f"Decrypted: {decrypted}")
    
    # Save encrypted file
    temp_file = tempfile.mktemp(suffix='.enc')
    encryptor.save_encrypted(patient_data, temp_file)
    print(f"\nSaved encrypted file: {temp_file}")
    
    # Load encrypted file
    loaded_data = encryptor.load_encrypted(temp_file)
    print(f"Loaded data: {loaded_data}")
    
    # Cleanup
    os.remove(temp_file)
    print("✅ Encryption example completed")


def example_patient_anonymization():
    """Example: Patient ID anonymization"""
    print("\n" + "="*60)
    print("2. PATIENT ANONYMIZATION EXAMPLE")
    print("="*60)
    
    # Initialize anonymizer
    anonymizer = PatientAnonymizer(salt='example_salt_2024')
    
    # Anonymize patient ID
    patient_id = 'P12345'
    anon_id = anonymizer.anonymize_id(patient_id)
    
    print(f"\nOriginal patient ID: {patient_id}")
    print(f"Anonymized ID: {anon_id}")
    
    # Verify consistency
    anon_id_2 = anonymizer.anonymize_id(patient_id)
    print(f"Same ID anonymized again: {anon_id_2}")
    print(f"Consistent: {anon_id == anon_id_2}")
    
    # Anonymize patient data
    patient_data = {
        'patient_id': 'P12345',
        'name': 'John Doe',
        'email': 'john.doe@example.com',
        'phone': '555-123-4567',
        'age': 45,
        'diagnosis': 'Hypertension'
    }
    
    print(f"\nOriginal data: {patient_data}")
    
    anonymized = anonymizer.anonymize_dict(patient_data)
    print(f"Anonymized data: {anonymized}")
    
    # Anonymize report
    report = {
        'patient_id': 'P12345',
        'patient_metadata': {
            'name': 'John Doe',
            'age': 45
        },
        'risk_score': 65.5,
        'risk_category': 'High',
        'modalities_used': ['xray', 'tabular', 'ecg']
    }
    
    print(f"\nOriginal report: {report}")
    
    anonymized_report = anonymizer.anonymize_report(report, enable_anonymization=True)
    print(f"Anonymized report: {anonymized_report}")
    
    print("✅ Anonymization example completed")


def example_pii_redaction():
    """Example: PII redaction in logs"""
    print("\n" + "="*60)
    print("3. PII REDACTION EXAMPLE")
    print("="*60)
    
    # Initialize redactor
    redactor = PIIRedactor()
    
    # Redact text
    text = (
        "Patient P12345 with email john.doe@example.com called from 555-123-4567. "
        "SSN: 123-45-6789. Credit card: 1234-5678-9012-3456."
    )
    
    print(f"\nOriginal text:\n{text}")
    
    redacted_text = redactor.redact(text)
    print(f"\nRedacted text:\n{redacted_text}")
    
    # Redact dictionary
    data = {
        'patient_id': 'P12345',
        'name': 'John Doe',
        'email': 'john.doe@example.com',
        'phone': '555-123-4567',
        'age': 45,
        'diagnosis': 'Hypertension',
        'nested': {
            'ssn': '123-45-6789',
            'address': '123 Main St'
        }
    }
    
    print(f"\nOriginal data: {data}")
    
    redacted_data = redactor.redact_dict(data)
    print(f"Redacted data: {redacted_data}")
    
    # Redact log message with context
    log_msg = "Processing prediction for patient P12345"
    context = {
        'patient_id': 'P12345',
        'email': 'john@example.com',
        'modalities': ['xray', 'ecg']
    }
    
    print(f"\nOriginal log: {log_msg}")
    print(f"Context: {context}")
    
    redacted_log = redactor.redact_log_message(log_msg, context)
    print(f"Redacted log: {redacted_log}")
    
    print("✅ PII redaction example completed")


def example_temporary_file_management():
    """Example: Temporary file cleanup"""
    print("\n" + "="*60)
    print("4. TEMPORARY FILE MANAGEMENT EXAMPLE")
    print("="*60)
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    print(f"\nCreated temp directory: {temp_dir}")
    
    # Initialize manager
    manager = TemporaryFileManager(
        temp_dirs=[temp_dir],
        max_age_seconds=5,  # 5 seconds for demo
        cleanup_interval_seconds=2
    )
    
    # Create test files
    test_files = []
    for i in range(3):
        test_file = os.path.join(temp_dir, f'test_{i}.txt')
        with open(test_file, 'w') as f:
            f.write(f'Test data {i}')
        test_files.append(test_file)
        manager.register_file(test_file)
        print(f"Created and registered: {test_file}")
    
    print(f"\nRegistered files: {manager.get_registered_files_count()}")
    
    # Start background cleanup
    manager.start_background_cleanup()
    print("\n⏳ Waiting 8 seconds for automatic cleanup...")
    time.sleep(8)
    
    # Check files
    print(f"\nFiles after cleanup:")
    for test_file in test_files:
        exists = os.path.exists(test_file)
        print(f"  {test_file}: {'EXISTS' if exists else 'DELETED'}")
    
    print(f"Registered files remaining: {manager.get_registered_files_count()}")
    
    # Stop cleanup
    manager.stop_background_cleanup()
    
    # Cleanup temp dir
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    print("✅ File management example completed")


def example_audit_logging():
    """Example: Audit logging"""
    print("\n" + "="*60)
    print("5. AUDIT LOGGING EXAMPLE")
    print("="*60)
    
    # Create logs directory
    log_dir = tempfile.mkdtemp()
    log_file = os.path.join(log_dir, 'audit.log')
    
    # Initialize audit logger
    audit_logger = AuditLogger(log_file=log_file)
    
    print(f"\nAudit log file: {log_file}")
    
    # Log data access
    audit_logger.log_data_access(
        user_id='user123',
        patient_id='ANON_ABC123DEF456',
        resource='patient_record',
        action='read',
        result='success'
    )
    print("✓ Logged data access event")
    
    # Log prediction request
    audit_logger.log_prediction_request(
        patient_id='ANON_ABC123DEF456',
        modalities=['xray', 'tabular', 'ecg'],
        fusion_mode='late_fusion',
        result='success',
        inference_time=1850.5
    )
    print("✓ Logged prediction request")
    
    # Log file upload
    audit_logger.log_file_upload(
        user_id='user123',
        file_name='xray_001.png',
        file_type='image/png',
        file_size=2048576,
        result='success'
    )
    print("✓ Logged file upload")
    
    # Log authentication
    audit_logger.log_authentication(
        user_id='user123',
        result='success',
        method='token'
    )
    print("✓ Logged authentication")
    
    # Log error
    audit_logger.log_error(
        action='predict',
        resource='ecg_branch',
        error='Invalid ECG signal format',
        user_id='user123',
        stack_trace='Traceback (most recent call last):\n  File "ecg.py", line 42...'
    )
    print("✓ Logged error event")
    
    # Get recent events
    recent_events = audit_logger.get_recent_events(count=10)
    print(f"\n📋 Recent audit events ({len(recent_events)}):")
    
    import json
    for i, event in enumerate(recent_events, 1):
        print(f"\n{i}. {event['event_type']} - {event['action']}")
        print(f"   Timestamp: {event['timestamp']}")
        print(f"   Resource: {event['resource']}")
        print(f"   Result: {event['result']}")
        if 'details' in event:
            print(f"   Details: {event['details']}")
    
    # Cleanup
    import shutil
    shutil.rmtree(log_dir, ignore_errors=True)
    
    print("\n✅ Audit logging example completed")


def example_integrated_workflow():
    """Example: Integrated security workflow"""
    print("\n" + "="*60)
    print("6. INTEGRATED SECURITY WORKFLOW")
    print("="*60)
    
    print("\nSimulating cardiac risk prediction with full security...")
    
    # Initialize all security components
    encryptor = DataEncryptor(DataEncryptor.generate_key())
    anonymizer = PatientAnonymizer()
    redactor = PIIRedactor()
    temp_dir = tempfile.mkdtemp()
    file_manager = TemporaryFileManager(temp_dirs=[temp_dir], max_age_seconds=300)
    audit_logger = AuditLogger(log_file=os.path.join(temp_dir, 'audit.log'))
    
    # Start background cleanup
    file_manager.start_background_cleanup()
    
    # Simulate patient data
    patient_id = 'P12345'
    patient_data = {
        'patient_id': patient_id,
        'name': 'John Doe',
        'age': 45,
        'clinical_data': {
            'systolic_bp': 140,
            'cholesterol': 220,
            'glucose': 110
        }
    }
    
    print(f"\n1. Original patient data: {patient_data}")
    
    # Anonymize patient ID
    anon_patient_id = anonymizer.anonymize_id(patient_id)
    print(f"2. Anonymized patient ID: {anon_patient_id}")
    
    # Create temporary files (simulate uploads)
    xray_file = os.path.join(temp_dir, 'xray.png')
    ecg_file = os.path.join(temp_dir, 'ecg.csv')
    
    with open(xray_file, 'w') as f:
        f.write('fake xray data')
    with open(ecg_file, 'w') as f:
        f.write('fake ecg data')
    
    file_manager.register_file(xray_file)
    file_manager.register_file(ecg_file)
    print(f"3. Registered temporary files: {file_manager.get_registered_files_count()}")
    
    # Log file uploads
    audit_logger.log_file_upload('user123', 'xray.png', 'image/png', 1024, 'success')
    audit_logger.log_file_upload('user123', 'ecg.csv', 'text/csv', 512, 'success')
    
    # Simulate prediction
    prediction_result = {
        'patient_id': patient_id,
        'risk_score': 65.5,
        'risk_category': 'High',
        'modalities_used': ['xray', 'tabular', 'ecg'],
        'inference_time': 1850.5
    }
    
    print(f"4. Prediction result: {prediction_result}")
    
    # Anonymize result
    anonymized_result = anonymizer.anonymize_report(prediction_result)
    print(f"5. Anonymized result: {anonymized_result}")
    
    # Encrypt result
    encrypted_result = encryptor.encrypt_dict(anonymized_result)
    print(f"6. Encrypted result: {str(encrypted_result)[:80]}...")
    
    # Save encrypted result
    result_file = os.path.join(temp_dir, 'result.enc')
    encryptor.save_encrypted(anonymized_result, result_file)
    print(f"7. Saved encrypted result: {result_file}")
    
    # Log prediction request
    audit_logger.log_prediction_request(
        anon_patient_id,
        ['xray', 'tabular', 'ecg'],
        'late_fusion',
        'success',
        1850.5
    )
    print("8. Logged prediction request to audit log")
    
    # Redact log message
    log_msg = f"Prediction completed for patient {patient_id} with email john.doe@example.com"
    redacted_log = redactor.redact(log_msg)
    print(f"9. Redacted log message: {redacted_log}")
    
    # Cleanup
    file_manager.stop_background_cleanup()
    file_manager.cleanup_all()
    
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    print("\n✅ Integrated workflow completed successfully!")
    print("\n📊 Security Summary:")
    print("   ✓ Patient ID anonymized")
    print("   ✓ Data encrypted at rest")
    print("   ✓ PII redacted from logs")
    print("   ✓ Temporary files registered for cleanup")
    print("   ✓ All events logged to audit log")


def main():
    """Run all examples"""
    print("\n" + "="*60)
    print("CARDIAC RISK ASSESSMENT - SECURITY MODULE EXAMPLES")
    print("="*60)
    
    try:
        example_data_encryption()
        example_patient_anonymization()
        example_pii_redaction()
        example_temporary_file_management()
        example_audit_logging()
        example_integrated_workflow()
        
        print("\n" + "="*60)
        print("✅ ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
