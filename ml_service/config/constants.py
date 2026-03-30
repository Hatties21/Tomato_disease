"""
Constants for YOLOv8 Lung Detection Training
"""
from typing import List, Dict

# Disease Classes (14 lung diseases in order)
DISEASE_CLASSES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia"
]

# Class name to ID mapping
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(DISEASE_CLASSES)}

# ID to class name mapping
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(DISEASE_CLASSES)}

# Number of classes
NUM_CLASSES: int = len(DISEASE_CLASSES)

# Critical diseases (require higher recall)
CRITICAL_DISEASES: List[str] = [
    "Pneumothorax",
    "Pleural Effusion"
]

# Image dimensions (ChestX-ray14 standard)
ORIGINAL_IMAGE_SIZE: int = 1024  # ChestX-ray14 images are 1024x1024

# Default training image sizes
DEFAULT_IMG_SIZES: List[int] = [416, 512, 640, 1024]

# Accuracy requirements
MIN_MAP50: float = 0.65
MIN_MAP50_95: float = 0.40
MIN_PRECISION: float = 0.60
MIN_RECALL: float = 0.70
MIN_CRITICAL_RECALL: float = 0.85

# Training modes
TRAINING_MODES: Dict[str, Dict] = {
    "quick": {
        "epochs": 15,
        "subset_ratio": 0.3,
        "batch_size": 32,
        "img_size": 512,
        "description": "Quick training (2-3h GPU, 4-6h CPU)"
    },
    "balanced": {
        "epochs": 20,
        "subset_ratio": 0.5,
        "batch_size": 32,
        "img_size": 512,
        "description": "Balanced training (4-5h GPU, 8-10h CPU)"
    },
    "full": {
        "epochs": 25,
        "subset_ratio": 1.0,
        "batch_size": 32,
        "img_size": 640,
        "description": "Full training (6-8h GPU, 12-16h CPU)"
    }
}

# Default paths
DEFAULT_BBOX_CSV: str = "data/BBox_List_2017.csv"
DEFAULT_IMAGES_DIR: str = "data/images_001"
DEFAULT_OUTPUT_DIR: str = "data/yolo_lung_dataset"
DEFAULT_PROJECT_DIR: str = "ml_service/train_model/yolo_training"
DEFAULT_MODELS_DIR: str = "models"
DEFAULT_LOGS_DIR: str = "logs"

# YOLO format constants
YOLO_TRAIN_DIR: str = "train"
YOLO_VAL_DIR: str = "val"
YOLO_IMAGES_SUBDIR: str = "images"
YOLO_LABELS_SUBDIR: str = "labels"
YOLO_DATA_YAML: str = "data.yaml"

# Checkpoint filenames
CHECKPOINT_BEST: str = "best.pt"
CHECKPOINT_LAST: str = "last.pt"
CHECKPOINT_EPOCH_PREFIX: str = "epoch_"

# Metrics filenames
METRICS_CSV: str = "metrics.csv"
METRICS_JSON: str = "metrics.json"
TRAINING_REPORT: str = "training_report.md"
CONFIG_BACKUP: str = "config.yaml"

# Visualization filenames
RESULTS_PNG: str = "results.png"
CONFUSION_MATRIX_PNG: str = "confusion_matrix.png"
PR_CURVE_PNG: str = "PR_curve.png"
F1_CURVE_PNG: str = "F1_curve.png"
TRAINING_CURVES_PNG: str = "training_curves.png"

# Error messages
ERROR_BBOX_CSV_NOT_FOUND: str = "BBox CSV file not found: {path}"
ERROR_IMAGES_DIR_NOT_FOUND: str = "Images directory not found: {path}"
ERROR_INSUFFICIENT_DISK_SPACE: str = "Insufficient disk space: {available}GB (need {required}GB)"
ERROR_INSUFFICIENT_GPU_MEMORY: str = "Insufficient GPU memory: {available}GB (need {required}GB)"
ERROR_CUDA_NOT_AVAILABLE: str = "CUDA not available but device set to 'cuda'"
ERROR_INVALID_BATCH_SIZE: str = "Batch size must be >= 1"
ERROR_INVALID_IMG_SIZE: str = "Image size must be multiple of 32"
ERROR_INVALID_LEARNING_RATE: str = "Learning rate {lr} outside reasonable range [1e-5, 1e-2]"
ERROR_INVALID_SUBSET_RATIO: str = "Subset ratio must be between 0.1 and 1.0"

# Success messages
SUCCESS_DATASET_PREPARED: str = "✅ Dataset prepared successfully"
SUCCESS_TRAINING_COMPLETE: str = "✅ Training completed successfully"
SUCCESS_MODEL_SAVED: str = "✅ Model saved to: {path}"
SUCCESS_EVALUATION_COMPLETE: str = "✅ Evaluation completed"
SUCCESS_REQUIREMENTS_MET: str = "✅ All accuracy requirements met"

# Warning messages
WARNING_NO_GPU: str = "⚠️ No GPU detected! Training will be VERY slow."
WARNING_LOW_GPU_MEMORY: str = "⚠️ Low GPU memory ({memory}GB), reducing batch size to {batch_size}"
WARNING_REQUIREMENTS_NOT_MET: str = "⚠️ Accuracy requirements not met"
WARNING_EARLY_STOPPING: str = "⚠️ Early stopping triggered at epoch {epoch}"

# Info messages
INFO_TRAINING_START: str = "🚀 Starting training..."
INFO_EPOCH_COMPLETE: str = "Epoch {epoch}/{total_epochs} completed"
INFO_CHECKPOINT_SAVED: str = "💾 Checkpoint saved: {path}"
INFO_BEST_MODEL_UPDATED: str = "⭐ New best model! mAP50: {map50:.4f}"
