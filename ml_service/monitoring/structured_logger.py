"""
Structured Logging Module

Implements structured logging with structlog for Python ML service.
Validates: Requirements 18.1, 18.3

Features:
- Structured JSON logging
- Request/response logging
- Performance metrics logging
- Error logging with context
"""

import structlog
import logging
import sys
from datetime import datetime
from typing import Any, Dict, Optional
from pathlib import Path


def setup_structured_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    enable_console: bool = True
) -> structlog.BoundLogger:
    """
    Setup structured logging with structlog.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file (optional)
        enable_console: Whether to log to console
        
    Returns:
        Configured structlog logger
    """
    # Configure standard logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout if enable_console else None,
        level=getattr(logging, log_level.upper())
    )
    
    # Add file handler if specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        logging.root.addHandler(file_handler)
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    
    return structlog.get_logger()


class CardiacRiskLogger:
    """
    Structured logger for cardiac risk assessment service.
    
    Provides methods for logging:
    - Prediction requests
    - Prediction results
    - Errors with context
    - Performance metrics
    """
    
    def __init__(
        self,
        log_level: str = "INFO",
        log_file: Optional[str] = None
    ):
        """
        Initialize cardiac risk logger.
        
        Args:
            log_level: Logging level
            log_file: Path to log file
        """
        self.logger = setup_structured_logging(
            log_level=log_level,
            log_file=log_file or "logs/cardiac_risk.log"
        )
    
    def log_prediction_request(
        self,
        patient_id: str,
        modalities: list,
        fusion_mode: str,
        request_id: Optional[str] = None
    ) -> None:
        """
        Log prediction request.
        
        Args:
            patient_id: Patient ID (hashed)
            modalities: List of modalities used
            fusion_mode: Fusion mode (ensemble/late_fusion)
            request_id: Unique request ID
        """
        self.logger.info(
            "prediction_request",
            event_type="prediction_request",
            patient_id=patient_id,
            modalities=modalities,
            fusion_mode=fusion_mode,
            request_id=request_id,
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_prediction_result(
        self,
        patient_id: str,
        risk_score: float,
        risk_category: str,
        modalities_used: list,
        fusion_method: str,
        inference_time_ms: float,
        request_id: Optional[str] = None
    ) -> None:
        """
        Log prediction result.
        
        Args:
            patient_id: Patient ID (hashed)
            risk_score: Predicted risk score (0-100)
            risk_category: Risk category (Low/Medium/High/Critical)
            modalities_used: List of modalities used
            fusion_method: Fusion method used
            inference_time_ms: Inference time in milliseconds
            request_id: Unique request ID
        """
        self.logger.info(
            "prediction_result",
            event_type="prediction_result",
            patient_id=patient_id,
            risk_score=risk_score,
            risk_category=risk_category,
            modalities_used=modalities_used,
            fusion_method=fusion_method,
            inference_time_ms=inference_time_ms,
            request_id=request_id,
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_error(
        self,
        error_type: str,
        error_message: str,
        context: Optional[Dict[str, Any]] = None,
        stack_trace: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> None:
        """
        Log error with context.
        
        Args:
            error_type: Type of error
            error_message: Error message
            context: Additional context
            stack_trace: Stack trace
            request_id: Unique request ID
        """
        log_data = {
            "event_type": "error",
            "error_type": error_type,
            "error_message": error_message,
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if context:
            log_data["context"] = context
        
        if stack_trace:
            log_data["stack_trace"] = stack_trace
        
        self.logger.error("error_occurred", **log_data)
    
    def log_performance_metrics(
        self,
        metric_name: str,
        metric_value: float,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log performance metrics.
        
        Args:
            metric_name: Name of metric
            metric_value: Value of metric
            context: Additional context
        """
        log_data = {
            "event_type": "performance_metric",
            "metric_name": metric_name,
            "metric_value": metric_value,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if context:
            log_data.update(context)
        
        self.logger.info("performance_metric", **log_data)
    
    def log_model_loading(
        self,
        model_name: str,
        model_path: str,
        success: bool,
        load_time_ms: Optional[float] = None,
        error: Optional[str] = None
    ) -> None:
        """
        Log model loading event.
        
        Args:
            model_name: Name of model
            model_path: Path to model file
            success: Whether loading succeeded
            load_time_ms: Time taken to load
            error: Error message if failed
        """
        log_data = {
            "event_type": "model_loading",
            "model_name": model_name,
            "model_path": model_path,
            "success": success,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if load_time_ms is not None:
            log_data["load_time_ms"] = load_time_ms
        
        if error:
            log_data["error"] = error
        
        if success:
            self.logger.info("model_loaded", **log_data)
        else:
            self.logger.error("model_load_failed", **log_data)
    
    def log_branch_inference(
        self,
        branch_name: str,
        inference_time_ms: float,
        success: bool,
        error: Optional[str] = None
    ) -> None:
        """
        Log branch model inference.
        
        Args:
            branch_name: Name of branch (xray/tabular/ecg)
            inference_time_ms: Inference time in milliseconds
            success: Whether inference succeeded
            error: Error message if failed
        """
        log_data = {
            "event_type": "branch_inference",
            "branch_name": branch_name,
            "inference_time_ms": inference_time_ms,
            "success": success,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if error:
            log_data["error"] = error
        
        if success:
            self.logger.info("branch_inference_complete", **log_data)
        else:
            self.logger.error("branch_inference_failed", **log_data)


# Global logger instance
_global_logger: Optional[CardiacRiskLogger] = None


def get_logger(
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> CardiacRiskLogger:
    """
    Get global logger instance.
    
    Args:
        log_level: Logging level
        log_file: Path to log file
        
    Returns:
        CardiacRiskLogger instance
    """
    global _global_logger
    
    if _global_logger is None:
        _global_logger = CardiacRiskLogger(
            log_level=log_level,
            log_file=log_file
        )
    
    return _global_logger


# Example usage
if __name__ == "__main__":
    # Initialize logger
    logger = get_logger(log_level="INFO", log_file="logs/cardiac_risk.log")
    
    # Log prediction request
    logger.log_prediction_request(
        patient_id="ANON_ABC123",
        modalities=["xray", "tabular", "ecg"],
        fusion_mode="late_fusion",
        request_id="req_001"
    )
    
    # Log prediction result
    logger.log_prediction_result(
        patient_id="ANON_ABC123",
        risk_score=65.5,
        risk_category="High",
        modalities_used=["xray", "tabular", "ecg"],
        fusion_method="late_fusion",
        inference_time_ms=1850.5,
        request_id="req_001"
    )
    
    # Log error
    logger.log_error(
        error_type="ValidationError",
        error_message="Invalid ECG signal format",
        context={"expected_shape": "(12, 5000)", "actual_shape": "(8, 5000)"},
        request_id="req_002"
    )
    
    # Log performance metrics
    logger.log_performance_metrics(
        metric_name="model_auc",
        metric_value=0.92,
        context={"model": "xray_branch", "dataset": "validation"}
    )
    
    print("✅ Structured logging examples completed")
