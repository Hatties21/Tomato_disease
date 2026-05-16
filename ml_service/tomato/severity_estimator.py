"""
Disease Severity Estimation from Grad-CAM Heatmaps

Estimates the severity of detected disease based on the percentage of
leaf area affected (as indicated by the Grad-CAM heatmap).

Severity Levels:
- Healthy: No significant disease activation
- Mild: < 20% of leaf area affected
- Moderate: 20-50% of leaf area affected  
- Severe: > 50% of leaf area affected

Reference: Aman-Kumar2002/Crop-Disease-Detection (severity.py)
"""

import numpy as np
import cv2
from pathlib import Path


# Severity thresholds (percentage of leaf area with high activation)
SEVERITY_THRESHOLDS = {
    "healthy": 5,      # < 5% activation = healthy
    "mild": 20,        # 5-20% = mild
    "moderate": 50,    # 20-50% = moderate
    # > 50% = severe
}

SEVERITY_LABELS = {
    "healthy": {"vi": "Khỏe mạnh", "en": "Healthy", "level": 0, "color": "#28a745"},
    "mild": {"vi": "Nhẹ", "en": "Mild", "level": 1, "color": "#ffc107"},
    "moderate": {"vi": "Trung bình", "en": "Moderate", "level": 2, "color": "#fd7e14"},
    "severe": {"vi": "Nặng", "en": "Severe", "level": 3, "color": "#dc3545"},
}


def estimate_severity(heatmap, leaf_mask=None, activation_threshold=0.4):
    """
    Estimate disease severity from Grad-CAM heatmap.
    
    Args:
        heatmap: Grad-CAM heatmap (H, W) with values in [0, 1]
        leaf_mask: Optional binary mask (H, W) for leaf region [0, 1]
                   If provided, only considers activation within leaf area.
        activation_threshold: Minimum activation value to count as "affected"
                             (default: 0.4 = top 60% of activations)
    
    Returns:
        dict: {
            "severity": str ("healthy", "mild", "moderate", "severe"),
            "severity_vi": str (Vietnamese label),
            "severity_en": str (English label),
            "severity_level": int (0-3),
            "severity_color": str (hex color for UI),
            "affected_percentage": float (0-100),
            "max_activation": float (0-1),
            "mean_activation": float (0-1),
        }
    """
    if heatmap is None or heatmap.size == 0:
        return _create_result("healthy", 0.0, 0.0, 0.0)
    
    # Ensure heatmap is normalized
    if heatmap.max() > 0:
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    
    # Apply leaf mask if provided
    if leaf_mask is not None:
        # Resize mask to match heatmap
        if leaf_mask.shape != heatmap.shape:
            leaf_mask = cv2.resize(leaf_mask, (heatmap.shape[1], heatmap.shape[0]))
        
        # Only consider pixels within leaf region
        leaf_pixels = leaf_mask > 0.5
        total_leaf_area = leaf_pixels.sum()
        
        if total_leaf_area == 0:
            return _create_result("healthy", 0.0, 0.0, 0.0)
        
        # Count affected pixels within leaf area
        affected_pixels = (heatmap * leaf_mask > activation_threshold) & leaf_pixels
        affected_count = affected_pixels.sum()
        
        affected_percentage = (affected_count / total_leaf_area) * 100
        max_activation = heatmap[leaf_pixels].max() if leaf_pixels.any() else 0.0
        mean_activation = heatmap[leaf_pixels].mean() if leaf_pixels.any() else 0.0
    else:
        # No mask — use entire heatmap
        total_pixels = heatmap.size
        affected_pixels = heatmap > activation_threshold
        affected_count = affected_pixels.sum()
        
        affected_percentage = (affected_count / total_pixels) * 100
        max_activation = float(heatmap.max())
        mean_activation = float(heatmap.mean())
    
    # Determine severity level
    if affected_percentage < SEVERITY_THRESHOLDS["healthy"]:
        severity = "healthy"
    elif affected_percentage < SEVERITY_THRESHOLDS["mild"]:
        severity = "mild"
    elif affected_percentage < SEVERITY_THRESHOLDS["moderate"]:
        severity = "moderate"
    else:
        severity = "severe"
    
    return _create_result(severity, affected_percentage, max_activation, mean_activation)


def _create_result(severity, affected_percentage, max_activation, mean_activation):
    """Create standardized severity result dict"""
    info = SEVERITY_LABELS[severity]
    return {
        "severity": severity,
        "severity_vi": info["vi"],
        "severity_en": info["en"],
        "severity_level": info["level"],
        "severity_color": info["color"],
        "affected_percentage": round(float(affected_percentage), 1),
        "max_activation": round(float(max_activation), 3),
        "mean_activation": round(float(mean_activation), 3),
    }


def estimate_severity_from_image(model, image_path, target_class=None):
    """
    Full pipeline: generate heatmap + leaf mask → estimate severity.
    
    Args:
        model: PyTorch model
        image_path: Path to image
        target_class: Target class index
    
    Returns:
        dict: Severity estimation result (same as estimate_severity)
    """
    from gradcam_generator import GradCAM
    from leaf_masked_gradcam import create_leaf_mask
    from preprocessing import load_and_preprocess_image, get_inference_transforms
    
    # Generate heatmap
    transform = get_inference_transforms()
    image_tensor = load_and_preprocess_image(image_path, transform)
    image_tensor = image_tensor.to(next(model.parameters()).device)
    
    gradcam = GradCAM(model, method='gradcam++')
    heatmap = gradcam.generate(image_tensor, target_class)
    
    # Generate leaf mask
    try:
        leaf_mask = create_leaf_mask(image_path, method='green_detection')
    except Exception:
        leaf_mask = None
    
    # Estimate severity
    return estimate_severity(heatmap, leaf_mask)
