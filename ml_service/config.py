# ml_service/config.py
# Configuration file for ML service

import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Model paths
MODELS_DIR = PROJECT_ROOT / 'models'

# Lung X-ray model
LUNG_MODEL_DIR = MODELS_DIR / 'xray'
LUNG_MODEL_PATH = LUNG_MODEL_DIR / 'lung_xray_model.h5'

# Cardiac models
CARDIAC_MODEL_DIR = MODELS_DIR / 'cardiac'
HEART_MODEL_PATH = CARDIAC_MODEL_DIR / 'heart_disease.pkl'
HEART_SCALER_PATH = CARDIAC_MODEL_DIR / 'heart_scaler.pkl'
HEART_FEATURES_PATH = CARDIAC_MODEL_DIR / 'heart_features.pkl'

# Disease models
DISEASE_MODEL_DIR = MODELS_DIR / 'disease'

# Uploads directory
UPLOADS_DIR = PROJECT_ROOT / 'backend' / 'uploads'
XRAY_UPLOADS_DIR = UPLOADS_DIR / 'xrays'
HEATMAP_UPLOADS_DIR = UPLOADS_DIR / 'heatmaps'
ANNOTATED_UPLOADS_DIR = UPLOADS_DIR / 'annotated'

# Logging
LOG_DIR = PROJECT_ROOT / 'logs'
LOG_FILE = LOG_DIR / 'ml_service.log'

# Create directories if they don't exist
for directory in [UPLOADS_DIR, XRAY_UPLOADS_DIR, HEATMAP_UPLOADS_DIR, ANNOTATED_UPLOADS_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
