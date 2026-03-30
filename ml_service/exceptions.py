"""
Custom exception handling for ML Service
Provides detailed error context including file name, line number, and error message
"""
import sys


class MLServiceException(Exception):
    """Base exception for ML service with detailed error context"""
    
    def __init__(self, error_message, error_details: sys):
        """
        Initialize exception with detailed context
        
        Args:
            error_message: The error message or exception object
            error_details: sys module to extract traceback information
        """
        self.error_message = error_message
        _, _, exc_tb = error_details.exc_info()
        
        if exc_tb is not None:
            self.lineno = exc_tb.tb_lineno
            self.file_name = exc_tb.tb_frame.f_code.co_filename
        else:
            self.lineno = 0
            self.file_name = "Unknown"
    
    def __str__(self):
        return f"Error in {self.file_name} line {self.lineno}: {str(self.error_message)}"


class DataIngestionException(MLServiceException):
    """Exception for data ingestion errors"""
    pass


class DataTransformationException(MLServiceException):
    """Exception for data transformation errors"""
    pass


class ModelTrainingException(MLServiceException):
    """Exception for model training errors"""
    pass


class ModelEvaluationException(MLServiceException):
    """Exception for model evaluation errors"""
    pass


class LungPredictionException(MLServiceException):
    """Exception for lung prediction errors"""
    pass


class HeartPredictionException(MLServiceException):
    """Exception for heart prediction errors"""
    pass


class FusionException(MLServiceException):
    """Exception for fusion module errors"""
    pass


class TemporalAnalysisException(MLServiceException):
    """Exception for temporal analysis errors"""
    pass


class ExplainabilityException(MLServiceException):
    """Exception for explainability module errors"""
    pass


# Example usage:
if __name__ == "__main__":
    try:
        # Simulate an error
        raise ValueError("Test error message")
    except Exception as e:
        # Wrap in custom exception
        custom_error = MLServiceException(e, sys)
        print(custom_error)
        # Output: Error in ml_service/exceptions.py line XX: Test error message
