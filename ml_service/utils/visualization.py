"""
Visualization utilities for X-ray detection results

This module provides functions to visualize detection results including:
- Drawing bounding boxes on images
- Adding labels and confidence scores
- Creating annotated images
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path


# Disease colors (BGR format for OpenCV)
DISEASE_COLORS = {
    "Atelectasis": (0, 255, 255),        # Yellow
    "Cardiomegaly": (255, 0, 128),       # Purple
    "Consolidation": (0, 255, 0),        # Green
    "Edema": (255, 128, 0),              # Light Blue
    "Pleural Effusion": (255, 0, 0),     # Blue
    "Effusion": (255, 0, 0),             # Blue (alias)
    "Emphysema": (0, 128, 128),          # Olive
    "Fibrosis": (0, 0, 128),             # Maroon
    "Infiltration": (255, 0, 255),       # Magenta
    "Mass": (128, 0, 128),               # Purple
    "Nodule": (255, 255, 0),             # Cyan
    "Pneumonia": (0, 0, 255),            # Red
    "Pneumothorax": (0, 165, 255),       # Orange
    "Pleural_Thickening": (192, 192, 192), # Silver
    "Pleural Thickening": (192, 192, 192), # Silver (alias)
    "Tuberculosis": (0, 128, 255),       # Dark Orange
    "Hernia": (128, 128, 128),           # Gray
}

DEFAULT_COLOR = (0, 255, 0)  # Green


def draw_bounding_boxes(
    image: np.ndarray,
    detections: List,
    thickness: int = 2,
    font_scale: float = 0.6,
    show_confidence: bool = True
) -> np.ndarray:
    """
    Draw bounding boxes on image with labels
    
    Args:
        image: Input image (grayscale or RGB)
        detections: List of Detection objects with bbox, disease_name, confidence
        thickness: Line thickness for bounding boxes
        font_scale: Font scale for labels
        show_confidence: Whether to show confidence scores
        
    Returns:
        Annotated image with bounding boxes
    """
    # Convert grayscale to RGB if needed
    if len(image.shape) == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        annotated = image.copy()
    
    # Ensure uint8 format
    if annotated.dtype != np.uint8:
        annotated = np.clip(annotated * 255, 0, 255).astype(np.uint8)
    
    for detection in detections:
        # Get bbox coordinates
        if hasattr(detection, 'bbox'):
            bbox = detection.bbox
            disease_name = detection.disease_name
            confidence = detection.confidence
        else:
            # Handle dict format
            bbox = detection.get('bbox', [])
            disease_name = detection.get('disease_name', 'Unknown')
            confidence = detection.get('confidence', 0.0)
        
        if len(bbox) != 4:
            continue
        
        x_min, y_min, x_max, y_max = map(int, bbox)
        
        # Get color for this disease
        color = DISEASE_COLORS.get(disease_name, DEFAULT_COLOR)
        
        # Draw bounding box
        cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), color, thickness)
        
        # Prepare label
        if show_confidence:
            label = f"{disease_name}: {confidence:.2f}"
        else:
            label = disease_name
        
        # Calculate label size
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        # Draw label background
        label_y = max(y_min - 10, label_height + 10)
        cv2.rectangle(
            annotated,
            (x_min, label_y - label_height - baseline - 5),
            (x_min + label_width + 5, label_y + baseline),
            color,
            -1  # Filled
        )
        
        # Draw label text
        cv2.putText(
            annotated,
            label,
            (x_min + 2, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),  # White text
            thickness,
            cv2.LINE_AA
        )
    
    return annotated


def save_annotated_image(
    image: np.ndarray,
    detections: List,
    output_path: str,
    **kwargs
) -> str:
    """
    Draw bounding boxes and save annotated image
    
    Args:
        image: Input image
        detections: List of detections
        output_path: Path to save annotated image
        **kwargs: Additional arguments for draw_bounding_boxes
        
    Returns:
        Path to saved annotated image
    """
    # Draw bounding boxes
    annotated = draw_bounding_boxes(image, detections, **kwargs)
    
    # Ensure output directory exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save image
    cv2.imwrite(str(output_path), annotated)
    
    return str(output_path)


def create_detection_overlay(
    image: np.ndarray,
    detections: List,
    alpha: float = 0.3
) -> np.ndarray:
    """
    Create semi-transparent overlay for detections
    
    Args:
        image: Input image
        detections: List of detections
        alpha: Transparency (0.0 = transparent, 1.0 = opaque)
        
    Returns:
        Image with semi-transparent detection overlays
    """
    # Convert grayscale to RGB if needed
    if len(image.shape) == 2:
        result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        result = image.copy()
    
    # Ensure uint8 format
    if result.dtype != np.uint8:
        result = np.clip(result * 255, 0, 255).astype(np.uint8)
    
    # Create overlay
    overlay = result.copy()
    
    for detection in detections:
        # Get bbox coordinates
        if hasattr(detection, 'bbox'):
            bbox = detection.bbox
            disease_name = detection.disease_name
        else:
            bbox = detection.get('bbox', [])
            disease_name = detection.get('disease_name', 'Unknown')
        
        if len(bbox) != 4:
            continue
        
        x_min, y_min, x_max, y_max = map(int, bbox)
        
        # Get color for this disease
        color = DISEASE_COLORS.get(disease_name, DEFAULT_COLOR)
        
        # Draw filled rectangle on overlay
        cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), color, -1)
    
    # Blend overlay with original image
    result = cv2.addWeighted(overlay, alpha, result, 1 - alpha, 0)
    
    return result
