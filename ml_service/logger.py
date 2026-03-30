"""
Enhanced logging system for ML Service
Provides timestamped log files with line numbers and separate logs for training vs prediction
"""
import os
import logging
from datetime import datetime
from pathlib import Path


# Create logs directory
LOG_DIR = Path(__file__).parent.parent / 'logs'
LOG_DIR.mkdir(exist_ok=True)

# Create timestamped log file
LOG_FILE = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
LOG_FILEPATH = LOG_DIR / LOG_FILE

# Configure logging with line numbers
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILEPATH),
        logging.StreamHandler()  # Also print to console
    ]
)

# Create main logger
logger = logging.getLogger(__name__)


def get_logger(name: str, log_type: str = "general") -> logging.Logger:
    """
    Get a logger with specific configuration
    
    Args:
        name: Logger name (usually __name__)
        log_type: Type of log ("training", "prediction", "general")
    
    Returns:
        Configured logger instance
    """
    # Create logger
    custom_logger = logging.getLogger(name)
    custom_logger.setLevel(logging.INFO)
    
    # Create separate log file for specific type
    if log_type != "general":
        log_file = LOG_DIR / f"{log_type}_{datetime.now().strftime('%Y_%m_%d')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Create formatter with line numbers
        formatter = logging.Formatter(
            "[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        
        # Add handler if not already added
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == str(log_file) 
                   for h in custom_logger.handlers):
            custom_logger.addHandler(file_handler)
    
    return custom_logger


# Create specialized loggers
training_logger = get_logger("ml_service.training", "training")
prediction_logger = get_logger("ml_service.prediction", "prediction")


if __name__ == "__main__":
    # Test logging
    logger.info("General log message")
    training_logger.info("Training log message")
    prediction_logger.info("Prediction log message")
    
    print(f"\n✅ Logging system initialized")
    print(f"📁 Log directory: {LOG_DIR}")
    print(f"📄 Main log file: {LOG_FILEPATH}")
    training_log_name = f"training_{datetime.now().strftime('%Y_%m_%d')}.log"
    prediction_log_name = f"prediction_{datetime.now().strftime('%Y_%m_%d')}.log"
    print(f"📄 Training log: {LOG_DIR / training_log_name}")
    print(f"📄 Prediction log: {LOG_DIR / prediction_log_name}")
