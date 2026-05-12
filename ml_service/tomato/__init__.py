"""
Tomato Disease Detection Module

This module provides components for detecting and classifying 10 types of tomato diseases
from leaf images using CNN-based deep learning models.

Components:
- Image_Validator: Validates uploaded images (format, size, dimensions)
- Classifier: CNN-based disease classification with confidence scores
- GradCAM_Generator: Generates Grad-CAM heatmaps for explainability
- Recommendation_Engine: Provides treatment recommendations for detected diseases

Supported Disease Classes:
1. Bacterial_Spot
2. Early_Blight
3. Late_Blight
4. Leaf_Mold
5. Septoria_Leaf_Spot
6. Spider_Mites
7. Target_Spot
8. Yellow_Leaf_Curl_Virus
9. Mosaic_Virus
10. Healthy
"""

__version__ = "1.0.0"
__author__ = "ML Service Team"

# Disease class mapping
DISEASE_CLASSES = [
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

# Vietnamese disease names mapping
DISEASE_NAMES_VI = {
    "Bacterial_Spot": "Đốm vi khuẩn",
    "Early_Blight": "Bệnh héo sớm",
    "Late_Blight": "Bệnh héo muộn",
    "Leaf_Mold": "Nấm lá",
    "Septoria_Leaf_Spot": "Đốm lá Septoria",
    "Spider_Mites": "Nhện đỏ",
    "Target_Spot": "Đốm mục tiêu",
    "Yellow_Leaf_Curl_Virus": "Virus xoăn lá vàng",
    "Mosaic_Virus": "Virus khảm lá",
    "Healthy": "Khỏe mạnh"
}

# English disease names mapping
DISEASE_NAMES_EN = {
    "Bacterial_Spot": "Bacterial Spot",
    "Early_Blight": "Early Blight",
    "Late_Blight": "Late Blight",
    "Leaf_Mold": "Leaf Mold",
    "Septoria_Leaf_Spot": "Septoria Leaf Spot",
    "Spider_Mites": "Spider Mites (Two-spotted spider mite)",
    "Target_Spot": "Target Spot",
    "Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Mosaic_Virus": "Tomato Mosaic Virus",
    "Healthy": "Healthy"
}
