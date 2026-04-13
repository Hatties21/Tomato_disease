"""
PII Redactor Module

Implements PII redaction in log messages to prevent logging sensitive information.
Validates: Requirements 19.3
"""

import re
from typing import Any, Dict, List


class PIIRedactor:
    """
    Redacts Personally Identifiable Information (PII) from log messages.
    
    Features:
    - Pattern-based PII detection
    - Field-based PII redaction
    - Configurable redaction patterns
    """
    
    # PII field names to redact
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
        'social_security',
        'medical_record_number',
        'mrn',
        'date_of_birth',
        'dob',
        'password',
        'api_key',
        'token',
        'credit_card'
    ]
    
    # Regex patterns for PII detection
    PII_PATTERNS = {
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'credit_card': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
        'patient_id': r'\b[P]\d{5,10}\b',
        'mrn': r'\b[M][R][N]\d{5,10}\b'
    }
    
    def __init__(self, redaction_text: str = '[REDACTED]'):
        """
        Initialize PIIRedactor.
        
        Args:
            redaction_text: Text to replace PII with
        """
        self.redaction_text = redaction_text
        
        # Compile regex patterns
        self.compiled_patterns = {
            name: re.compile(pattern)
            for name, pattern in self.PII_PATTERNS.items()
        }
    
    def redact(self, text: str) -> str:
        """
        Redact PII from text using pattern matching.
        
        Args:
            text: Text to redact PII from
            
        Returns:
            Text with PII redacted
        """
        if not text:
            return text
        
        redacted = text
        
        # Apply each pattern
        for name, pattern in self.compiled_patterns.items():
            redacted = pattern.sub(self.redaction_text, redacted)
        
        return redacted
    
    def redact_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Redact PII fields from dictionary.
        
        Args:
            data: Dictionary to redact PII from
            
        Returns:
            Dictionary with PII fields redacted
        """
        if not isinstance(data, dict):
            return data
        
        redacted = {}
        
        for key, value in data.items():
            # Check if key is a PII field
            if key.lower() in [field.lower() for field in self.PII_FIELDS]:
                redacted[key] = self.redaction_text
            elif isinstance(value, dict):
                # Recursively redact nested dicts
                redacted[key] = self.redact_dict(value)
            elif isinstance(value, list):
                # Redact list items
                redacted[key] = [
                    self.redact_dict(item) if isinstance(item, dict) else item
                    for item in value
                ]
            elif isinstance(value, str):
                # Redact string values
                redacted[key] = self.redact(value)
            else:
                redacted[key] = value
        
        return redacted
    
    def redact_log_message(self, message: str, context: Dict[str, Any] = None) -> str:
        """
        Redact PII from log message and context.
        
        Args:
            message: Log message
            context: Optional context dictionary
            
        Returns:
            Redacted log message
        """
        # Redact message text
        redacted_message = self.redact(message)
        
        # If context provided, redact and append
        if context:
            redacted_context = self.redact_dict(context)
            redacted_message += f" | Context: {redacted_context}"
        
        return redacted_message
    
    def is_pii_field(self, field_name: str) -> bool:
        """
        Check if field name is a known PII field.
        
        Args:
            field_name: Field name to check
            
        Returns:
            True if field is PII
        """
        return field_name.lower() in [field.lower() for field in self.PII_FIELDS]
    
    def add_pii_pattern(self, name: str, pattern: str) -> None:
        """
        Add custom PII pattern.
        
        Args:
            name: Pattern name
            pattern: Regex pattern string
        """
        self.PII_PATTERNS[name] = pattern
        self.compiled_patterns[name] = re.compile(pattern)
    
    def add_pii_field(self, field_name: str) -> None:
        """
        Add custom PII field name.
        
        Args:
            field_name: Field name to add
        """
        if field_name not in self.PII_FIELDS:
            self.PII_FIELDS.append(field_name)


# Example usage
if __name__ == '__main__':
    redactor = PIIRedactor()
    
    # Redact text
    text = "Patient P12345 with email john.doe@example.com called from 555-123-4567"
    redacted_text = redactor.redact(text)
    print(f"Original: {text}")
    print(f"Redacted: {redacted_text}")
    
    # Redact dictionary
    data = {
        'patient_id': 'P12345',
        'name': 'John Doe',
        'email': 'john.doe@example.com',
        'age': 45,
        'diagnosis': 'Hypertension'
    }
    
    redacted_data = redactor.redact_dict(data)
    print(f"\nOriginal data: {data}")
    print(f"Redacted data: {redacted_data}")
    
    # Redact log message
    log_msg = "Processing prediction for patient P12345"
    context = {'patient_id': 'P12345', 'email': 'john@example.com'}
    redacted_log = redactor.redact_log_message(log_msg, context)
    print(f"\nOriginal log: {log_msg} | Context: {context}")
    print(f"Redacted log: {redacted_log}")
