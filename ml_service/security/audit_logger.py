"""
Audit Logger Module

Implements audit logging for data access and security events.
Validates: Requirements 19.3, 18.3
"""

import os
import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional
from pathlib import Path


class AuditLogger:
    """
    Logs audit events for security and compliance.
    
    Features:
    - Separate audit log file
    - Structured logging with JSON format
    - User and resource tracking
    - Action and result logging
    """
    
    # Audit event types
    EVENT_TYPES = {
        'DATA_ACCESS': 'data_access',
        'DATA_MODIFICATION': 'data_modification',
        'PREDICTION_REQUEST': 'prediction_request',
        'AUTHENTICATION': 'authentication',
        'AUTHORIZATION': 'authorization',
        'FILE_UPLOAD': 'file_upload',
        'FILE_DOWNLOAD': 'file_download',
        'ENCRYPTION': 'encryption',
        'DECRYPTION': 'decryption',
        'ERROR': 'error'
    }
    
    def __init__(
        self,
        log_file: str = None,
        log_level: int = logging.INFO,
        enable_console: bool = False
    ):
        """
        Initialize AuditLogger.
        
        Args:
            log_file: Path to audit log file. If None, uses 'logs/audit.log'
            log_level: Logging level
            enable_console: Whether to also log to console
        """
        if log_file is None:
            log_file = os.path.join('logs', 'audit.log')
        
        self.log_file = log_file
        
        # Ensure log directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        # Setup logger
        self.logger = logging.getLogger('audit_logger')
        self.logger.setLevel(log_level)
        
        # Remove existing handlers
        self.logger.handlers = []
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        
        # JSON formatter
        formatter = logging.Formatter(
            '%(message)s'
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        # Console handler (optional)
        if enable_console:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
    
    def log_event(
        self,
        event_type: str,
        action: str,
        resource: str,
        result: str,
        user_id: Optional[str] = None,
        patient_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None
    ) -> None:
        """
        Log an audit event.
        
        Args:
            event_type: Type of event (from EVENT_TYPES)
            action: Action performed
            resource: Resource accessed/modified
            result: Result of action (success/failure)
            user_id: User ID (hashed if needed)
            patient_id: Patient ID (hashed)
            details: Additional details
            error: Error message if applicable
        """
        # Create audit entry
        audit_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'event_type': event_type,
            'action': action,
            'resource': resource,
            'result': result,
            'user_id': user_id or 'anonymous',
            'patient_id': patient_id or 'N/A'
        }
        
        # Add optional fields
        if details:
            audit_entry['details'] = details
        
        if error:
            audit_entry['error'] = error
        
        # Log as JSON
        self.logger.info(json.dumps(audit_entry))
    
    def log_data_access(
        self,
        user_id: str,
        patient_id: str,
        resource: str,
        action: str = 'read',
        result: str = 'success'
    ) -> None:
        """
        Log data access event.
        
        Args:
            user_id: User accessing data
            patient_id: Patient whose data is accessed
            resource: Resource accessed
            action: Action performed
            result: Result of access
        """
        self.log_event(
            event_type=self.EVENT_TYPES['DATA_ACCESS'],
            action=action,
            resource=resource,
            result=result,
            user_id=user_id,
            patient_id=patient_id
        )
    
    def log_prediction_request(
        self,
        patient_id: str,
        modalities: list,
        fusion_mode: str,
        result: str = 'success',
        inference_time: float = None,
        error: str = None
    ) -> None:
        """
        Log prediction request.
        
        Args:
            patient_id: Patient ID (hashed)
            modalities: List of modalities used
            fusion_mode: Fusion mode used
            result: Result of prediction
            inference_time: Inference time in milliseconds
            error: Error message if failed
        """
        details = {
            'modalities': modalities,
            'fusion_mode': fusion_mode
        }
        
        if inference_time is not None:
            details['inference_time_ms'] = inference_time
        
        self.log_event(
            event_type=self.EVENT_TYPES['PREDICTION_REQUEST'],
            action='predict',
            resource='cardiac_risk_model',
            result=result,
            patient_id=patient_id,
            details=details,
            error=error
        )
    
    def log_file_upload(
        self,
        user_id: str,
        file_name: str,
        file_type: str,
        file_size: int,
        result: str = 'success',
        error: str = None
    ) -> None:
        """
        Log file upload event.
        
        Args:
            user_id: User uploading file
            file_name: Name of uploaded file
            file_type: Type of file
            file_size: Size in bytes
            result: Result of upload
            error: Error message if failed
        """
        details = {
            'file_name': file_name,
            'file_type': file_type,
            'file_size_bytes': file_size
        }
        
        self.log_event(
            event_type=self.EVENT_TYPES['FILE_UPLOAD'],
            action='upload',
            resource='file_storage',
            result=result,
            user_id=user_id,
            details=details,
            error=error
        )
    
    def log_authentication(
        self,
        user_id: str,
        result: str,
        method: str = 'token',
        error: str = None
    ) -> None:
        """
        Log authentication event.
        
        Args:
            user_id: User attempting authentication
            result: Result (success/failure)
            method: Authentication method
            error: Error message if failed
        """
        details = {
            'method': method
        }
        
        self.log_event(
            event_type=self.EVENT_TYPES['AUTHENTICATION'],
            action='authenticate',
            resource='auth_service',
            result=result,
            user_id=user_id,
            details=details,
            error=error
        )
    
    def log_error(
        self,
        action: str,
        resource: str,
        error: str,
        user_id: Optional[str] = None,
        stack_trace: Optional[str] = None
    ) -> None:
        """
        Log error event with context.
        
        Args:
            action: Action being performed
            resource: Resource involved
            error: Error message
            user_id: User ID if applicable
            stack_trace: Stack trace if available
        """
        details = {}
        if stack_trace:
            details['stack_trace'] = stack_trace
        
        self.log_event(
            event_type=self.EVENT_TYPES['ERROR'],
            action=action,
            resource=resource,
            result='failure',
            user_id=user_id,
            details=details if details else None,
            error=error
        )
    
    def get_recent_events(self, count: int = 100) -> list:
        """
        Get recent audit events.
        
        Args:
            count: Number of recent events to retrieve
            
        Returns:
            List of audit events
        """
        events = []
        
        try:
            with open(self.log_file, 'r') as f:
                lines = f.readlines()
                
                # Get last N lines
                recent_lines = lines[-count:] if len(lines) > count else lines
                
                for line in recent_lines:
                    try:
                        event = json.loads(line.strip())
                        events.append(event)
                    except json.JSONDecodeError:
                        continue
        
        except FileNotFoundError:
            pass
        
        return events


# Example usage
if __name__ == '__main__':
    # Initialize audit logger
    audit_logger = AuditLogger(
        log_file='logs/audit.log',
        enable_console=True
    )
    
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
    
    # Log error
    audit_logger.log_error(
        action='predict',
        resource='ecg_branch',
        error='Invalid ECG signal format',
        user_id='user123',
        stack_trace='Traceback...'
    )
    
    # Get recent events
    recent = audit_logger.get_recent_events(count=10)
    print(f"\nRecent audit events: {len(recent)}")
    for event in recent:
        print(json.dumps(event, indent=2))
