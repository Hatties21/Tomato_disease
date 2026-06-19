"""
Configuration for Tomato Disease Detection System

This module contains all configuration parameters for the tomato disease detection system.
"""

import os
from pathlib import Path

# ============================================================================
# Directory Paths
# ============================================================================

# Base directory (ml_service/tomato/)
BASE_DIR = Path(__file__).parent

# Project root directory
PROJECT_ROOT = BASE_DIR.parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "plantvillage"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# Model directories
MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"
YOLO_MODEL_PATH = Path(os.getenv("YOLO_MODEL_PATH", str(MODELS_DIR / "yolo_best.pt")))

# Output directories
OUTPUTS_DIR = BASE_DIR / "outputs"
HEATMAPS_DIR = OUTPUTS_DIR / "heatmaps"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

# Logs directory
LOGS_DIR = BASE_DIR / "logs"

# Recommendations data
RECOMMENDATIONS_FILE = BASE_DIR / "data" / "recommendations.json"

# Create directories if they don't exist
for directory in [DATA_DIR, DATASET_DIR, MODELS_DIR, CHECKPOINTS_DIR, 
                  OUTPUTS_DIR, HEATMAPS_DIR, PREDICTIONS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Disease Classes
# ============================================================================

# Default class order (matches alphabetical ImageFolder order after retrain)
# IMPORTANT: This order MUST match how ImageFolder sorts training folders
# If class_mapping.json exists (saved during training), it will be used instead
DISEASE_CLASSES_DEFAULT = [
    "Bacterial_Spot",
    "Early_Blight",
    "Healthy",
    "Late_Blight",
    "Leaf_Mold",
    "Mosaic_Virus",
    "Septoria_Leaf_Spot",
    "Spider_Mites",
    "Target_Spot",
    "Yellow_Leaf_Curl_Virus"
]

# Fallback order for checkpoints trained from original PlantVillage
# `Tomato___*` folder names. This is tomato-specific checkpoint compatibility.
DISEASE_CLASSES_PLANTVILLAGE_FALLBACK = [
    "Bacterial_Spot",
    "Early_Blight",
    "Late_Blight",
    "Leaf_Mold",
    "Septoria_Leaf_Spot",
    "Spider_Mites",
    "Target_Spot",
    "Yellow_Leaf_Curl_Virus",
    "Mosaic_Virus",
    "Healthy"
]

# Try to load class mapping from training output
CLASS_MAPPING_FILE = MODELS_DIR / "class_mapping.json"

def _load_disease_classes():
    """Load class order from class_mapping.json if available, else use fallback order."""
    import json
    if CLASS_MAPPING_FILE.exists():
        try:
            with open(CLASS_MAPPING_FILE, 'r') as f:
                mapping = json.load(f)
            classes = mapping.get('class_names', DISEASE_CLASSES_DEFAULT)
            print(f"Loaded class order from {CLASS_MAPPING_FILE} ({len(classes)} classes)")
            return classes
        except Exception:
            pass
    print("Using PlantVillage fallback class order (Tomato___* folder naming)")
    return DISEASE_CLASSES_PLANTVILLAGE_FALLBACK

DISEASE_CLASSES = _load_disease_classes()

NUM_CLASSES = len(DISEASE_CLASSES)

# Class to index mapping
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(DISEASE_CLASSES)}
IDX_TO_CLASS = {idx: cls for cls, idx in CLASS_TO_IDX.items()}


# ============================================================================
# Image Validation Parameters
# ============================================================================

# Allowed image formats
ALLOWED_FORMATS = ['.jpg', '.jpeg', '.png']

# File size limits (in bytes)
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Image dimension limits (in pixels)
MIN_IMAGE_WIDTH = 224
MIN_IMAGE_HEIGHT = 224
MAX_IMAGE_WIDTH = 4096
MAX_IMAGE_HEIGHT = 4096


# ============================================================================
# Image Preprocessing Parameters
# ============================================================================

# Input image size for model
IMAGE_SIZE = 224  # 224x224 pixels

# ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Data augmentation parameters (for training)
AUGMENTATION_CONFIG = {
    'random_horizontal_flip': True,
    'random_rotation_degrees': 15,
    'color_jitter': {
        'brightness': 0.2,
        'contrast': 0.2,
        'saturation': 0.2,
        'hue': 0.1
    },
    'random_crop_scale': (0.8, 1.0),
    'random_crop_ratio': (0.9, 1.1)
}


# ============================================================================
# Model Architecture Parameters
# ============================================================================

# Model architecture choice
MODEL_ARCHITECTURE = os.getenv("MODEL_ARCHITECTURE", "densenet121")  # Options: "densenet121", "efficientnet_b0", "resnet50"

# Pretrained weights
USE_PRETRAINED = True

# Feature extraction vs fine-tuning
FREEZE_BACKBONE = False  # Set to True for feature extraction only


# ============================================================================
# Training Parameters
# ============================================================================

# Training hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# Optimizer
OPTIMIZER = "adam"  # Options: "adam", "sgd", "adamw"

# Learning rate scheduler
LR_SCHEDULER = "step"  # Options: "step", "cosine", "plateau"
LR_STEP_SIZE = 10
LR_GAMMA = 0.1

# Early stopping
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.001

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42


# ============================================================================
# Inference Parameters
# ============================================================================

# Confidence threshold for predictions
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))

# YOLOv8 inference parameters
YOLO_CONF_THRESHOLD = float(os.getenv("YOLO_CONF_THRESHOLD", "0.35"))
YOLO_IOU_THRESHOLD = float(os.getenv("YOLO_IOU_THRESHOLD", "0.45"))
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "640"))

# Top-K predictions to return
TOP_K = int(os.getenv("TOP_K", "3"))

# Device configuration
DEVICE = os.getenv("DEVICE", "auto")  # Options: "cuda", "cpu", "auto"


# ============================================================================
# Grad-CAM Parameters
# ============================================================================

# Target layer for Grad-CAM
# For DenseNet121: Using deeper layer for more detailed feature maps
# - denseblock4.denselayer16.conv2: Deepest layer, most semantic but lower resolution
# - denseblock4.denselayer12.conv2: Good balance of semantics and resolution
# - denseblock3.denselayer12.conv2: Higher resolution, good for localization
# For EfficientNet-B0: "features.8"
# For ResNet50: "layer4.2.conv3"
GRADCAM_TARGET_LAYER = {
    "densenet121": "features.denseblock4.denselayer12.conv2",  # Changed from denseblock3 to denseblock4 for better semantics
    "efficientnet_b0": "features.8",
    "resnet50": "layer4.2.conv3"
}

# Heatmap visualization parameters
HEATMAP_COLORMAP = "jet"  # Options: "jet", "viridis", "hot"
HEATMAP_ALPHA = 0.6  # Overlay transparency (0.0 to 1.0) - Increased from 0.5 to 0.6 for better visibility


# ============================================================================
# API Parameters
# ============================================================================

# Flask server configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "7000"))

# Request timeout (in seconds)
REQUEST_TIMEOUT = 10

# Maximum concurrent requests
MAX_CONCURRENT_REQUESTS = 5


# ============================================================================
# Logging Configuration
# ============================================================================

# Log level
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")  # Options: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"

# Log format
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Log file
LOG_FILE = LOGS_DIR / "tomato_detection.log"


# ============================================================================
# Performance Requirements
# ============================================================================

# Target inference time (in seconds)
TARGET_INFERENCE_TIME = 8.0  # <8 seconds on CPU

# Target model accuracy
TARGET_ACCURACY = 0.90  # >=90% on test set


# ============================================================================
# Helper Functions
# ============================================================================

def get_device():
    """
    Get the device for model inference
    
    Returns:
        torch.device: Device object (cuda or cpu)
    """
    import torch
    
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif DEVICE == "cuda":
        if not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
            return torch.device("cpu")
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def get_gradcam_target_layer():
    """
    Get the target layer name for Grad-CAM based on model architecture
    
    Returns:
        str: Target layer name
    """
    return GRADCAM_TARGET_LAYER.get(MODEL_ARCHITECTURE, "features.denseblock4.denselayer16.conv2")


# ============================================================================
# Configuration Summary
# ============================================================================

def print_config():
    """Print configuration summary"""
    print("=" * 80)
    print("Tomato Disease Detection - Configuration Summary")
    print("=" * 80)
    print(f"Model Architecture: {MODEL_ARCHITECTURE}")
    print(f"Number of Classes: {NUM_CLASSES}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Device: {get_device()}")
    print(f"Best Model Path: {BEST_MODEL_PATH}")
    print(f"Recommendations File: {RECOMMENDATIONS_FILE}")
    print("=" * 80)


if __name__ == "__main__":
    print_config()
