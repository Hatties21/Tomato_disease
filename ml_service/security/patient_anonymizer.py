"""
Patient Anonymizer Module

Implements patient ID anonymization using SHA-256 with salt.
Validates: Requirements 19.4
"""

import hashlib
import os
from typing import Dict, Any, Optional


class PatientAnonymizer:
    """
    Anonymizes patient identifiers using SHA-256 hashing with salt.
    
    Features:
    - SHA-256 hashing for patient IDs
    - Configurable salt for security
    - PII removal from reports
    """
    
    # PII fields to anonymize or remove
    PII_FIELDS = [
        'patient_id',
        'name',
        'full_name',
        'first_name',
        'last_name',
        'email',
        'phone',
        'address',
        'ssn',
        'medical_record_number',
        'mrn'
    ]
    
    def __init__(self, salt: str = None):
        """
        Initialize PatientAnonymizer with salt.
        
        Args:
            salt: Salt string for hashing. If None, reads from ANONYMIZATION_SALT
                  environment variable or uses default.
        """
        if salt is None:
            salt = os.environ.get('ANONYMIZATION_SALT', 'cardiac_risk_default_salt_2024')
        
        self.salt = salt.encode()
    
    def anonymize_id(self, patient_id: str) -> str:
        """
        Anonymize patient ID using SHA-256 with salt.
        
        Args:
            patient_id: Original patient ID
            
        Returns:
            Anonymized patient ID (SHA-256 hash)
        """
        if not patient_id:
            return ''
        
        # Combine patient_id with salt and hash
        combined = f"{patient_id}{self.salt.decode()}".encode()
        hashed = hashlib.sha256(combined).hexdigest()
        
        # Return first 16 characters for readability
        return f"ANON_{hashed[:16].upper()}"
    
    def anonymize_dict(self, data: Dict[str, Any], fields_to_anonymize: list = None) -> Dict[str, Any]:
        """
        Anonymize PII fields in dictionary.
        
        Args:
            data: Dictionary containing patient data
            fields_to_anonymize: List of field names to anonymize.
                                If None, uses default PII_FIELDS.
            
        Returns:
            Dictionary with anonymized fields
        """
        if fields_to_anonymize is None:
            fields_to_anonymize = self.PII_FIELDS
        
        anonymized = data.copy()
        
        for field in fields_to_anonymize:
            if field in anonymized:
                if field in ['patient_id', 'mrn', 'medical_record_number']:
                    # Hash IDs
                    anonymized[field] = self.anonymize_id(str(anonymized[field]))
                else:
                    # Remove other PII
                    anonymized[field] = '[REDACTED]'
        
        return anonymized
    
    def anonymize_report(self, report_data: Dict[str, Any], enable_anonymization: bool = True) -> Dict[str, Any]:
        """
        Anonymize patient data in report.
        
        Args:
            report_data: Report dictionary
            enable_anonymization: Whether to enable anonymization
            
        Returns:
            Report with anonymized patient data
        """
        if not enable_anonymization:
            return report_data
        
        anonymized_report = report_data.copy()
        
        # Anonymize patient metadata if present
        if 'patient_metadata' in anonymized_report:
            anonymized_report['patient_metadata'] = self.anonymize_dict(
                anonymized_report['patient_metadata']
            )
        
        # Anonymize patient_id at root level
        if 'patient_id' in anonymized_report:
            anonymized_report['patient_id'] = self.anonymize_id(
                str(anonymized_report['patient_id'])
            )
        
        # Remove any remaining PII fields
        for field in self.PII_FIELDS:
            if field in anonymized_report and field != 'patient_id':
                anonymized_report[field] = '[REDACTED]'
        
        return anonymized_report
    
    def is_anonymized(self, patient_id: str) -> bool:
        """
        Check if patient ID is already anonymized.
        
        Args:
            patient_id: Patient ID to check
            
        Returns:
            True if ID appears to be anonymized
        """
        return patient_id.startswith('ANON_')
    
    def remove_pii(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove all PII fields from data.
        
        Args:
            data: Dictionary containing data
            
        Returns:
            Dictionary with PII fields removed
        """
        cleaned = data.copy()
        
        for field in self.PII_FIELDS:
            if field in cleaned:
                del cleaned[field]
        
        return cleaned


# Example usage
if __name__ == '__main__':
    anonymizer = PatientAnonymizer()
    
    # Anonymize patient ID
    patient_id = 'P12345'
    anon_id = anonymizer.anonymize_id(patient_id)
    print(f"Original ID: {patient_id}")
    print(f"Anonymized ID: {anon_id}")
    
    # Anonymize patient data
    patient_data = {
        'patient_id': 'P12345',
        'name': 'John Doe',
        'email': 'john.doe@example.com',
        'age': 45,
        'diagnosis': 'Hypertension'
    }
    
    anonymized = anonymizer.anonymize_dict(patient_data)
    print(f"\nOriginal data: {patient_data}")
    print(f"Anonymized data: {anonymized}")
    
    # Anonymize report
    report = {
        'patient_id': 'P12345',
        'patient_metadata': {
            'name': 'John Doe',
            'age': 45
        },
        'risk_score': 65.5,
        'risk_category': 'High'
    }
    
    anonymized_report = anonymizer.anonymize_report(report)
    print(f"\nOriginal report: {report}")
    print(f"Anonymized report: {anonymized_report}")
