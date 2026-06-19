"""
Tomato Disease Detection Module

This module provides components for detecting and classifying 10 tomato leaf
disease classes using CNN-based deep learning models.

Components:
- Image_Validator: validates uploaded images
- Classifier: CNN-based disease classification with confidence scores
- GradCAM_Generator: generates Grad-CAM heatmaps for explainability
- Recommendation_Engine: provides treatment recommendations for detected classes
"""

__version__ = "1.1.0"
__author__ = "ML Service Team"

from config import DISEASE_CLASSES

DISEASE_NAMES_VI = {
    "Bacterial_Spot": "Đốm vi khuẩn",
    "Early_Blight": "Bệnh héo sớm",
    "Healthy": "Khỏe mạnh",
    "Late_Blight": "Bệnh héo muộn",
    "Leaf_Mold": "Nấm lá",
    "Mosaic_Virus": "Virus khảm lá",
    "Septoria_Leaf_Spot": "Đốm lá Septoria",
    "Spider_Mites": "Nhện đỏ",
    "Target_Spot": "Đốm mục tiêu",
    "Yellow_Leaf_Curl_Virus": "Virus xoăn lá vàng",
}

DISEASE_NAMES_EN = {
    "Bacterial_Spot": "Bacterial Spot",
    "Early_Blight": "Early Blight",
    "Healthy": "Healthy",
    "Late_Blight": "Late Blight",
    "Leaf_Mold": "Leaf Mold",
    "Mosaic_Virus": "Tomato Mosaic Virus",
    "Septoria_Leaf_Spot": "Septoria Leaf Spot",
    "Spider_Mites": "Spider Mites (Two-spotted spider mite)",
    "Target_Spot": "Target Spot",
    "Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
}
