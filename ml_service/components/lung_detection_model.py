"""
Lung Detection Model

This module implements the detection model for lung disease detection
using YOLOv8 object detection framework.

Key Features:
- YOLOv8-based object detection
- Multi-disease detection with bounding boxes
- Batch inference support
- GPU/CPU support
- Model loading from checkpoint
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
from dataclasses import dataclass, field
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException

# Try to import ultralytics (YOLOv8)
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logging.warning("ultralytics not available - YOLOv8 support disabled")

# Try to import torch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logging.warning("torch not available - GPU support disabled")


# ============================================================================
# Disease Classes
# ============================================================================

DISEASE_CLASSES = [
    "Atelectasis",           # Xẹp phổi
    "Cardiomegaly",          # Tim to
    "Consolidation",         # Đông đặc phổi
    "Edema",                 # Phù phổi
    "Pleural Effusion",      # Tràn dịch màng phổi
    "Emphysema",             # Khí phế thũng
    "Fibrosis",              # Xơ phổi
    "Infiltration",          # Thâm nhiễm
    "Mass",                  # Khối u
    "Nodule",                # Nốt phổi
    "Pneumonia",             # Viêm phổi
    "Pneumothorax",          # Tràn khí màng phổi
    "Pleural Thickening",    # Dày màng phổi
    "Tuberculosis"           # Lao phổi (added for Vietnam context)
]

# Class mappings
CLASS_TO_ID = {name: idx for idx, name in enumerate(DISEASE_CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(DISEASE_CLASSES)}


# ============================================================================
# Detection Dataclass
# ============================================================================

@dataclass
class Detection:
    """
    Detection result for a single disease finding
    
    Attributes:
        disease_name: Name of detected disease
        bbox: Bounding box coordinates (x_min, y_min, x_max, y_max)
        confidence: Confidence score (0.0 to 1.0)
        class_id: Integer class index
    """
    disease_name: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    
    def to_dict(self) -> Dict:
        """
        Convert to dictionary for JSON serialization
        
        Returns:
            Dictionary representation
        """
        return {
            'disease_name': self.disease_name,
            'bbox': list(self.bbox),
            'confidence': float(self.confidence),
            'class_id': int(self.class_id)
        }
    
    def get_area(self) -> int:
        """
        Calculate bounding box area in pixels
        
        Returns:
            Area in pixels
        """
        x_min, y_min, x_max, y_max = self.bbox
        width = x_max - x_min
        height = y_max - y_min
        return width * height
    
    def iou(self, other: 'Detection') -> float:
        """
        Calculate Intersection over Union with another detection
        
        Args:
            other: Another Detection object
            
        Returns:
            IoU score (0.0 to 1.0)
        """
        # Get coordinates
        x1_min, y1_min, x1_max, y1_max = self.bbox
        x2_min, y2_min, x2_max, y2_max = other.bbox
        
        # Calculate intersection
        x_inter_min = max(x1_min, x2_min)
        y_inter_min = max(y1_min, y2_min)
        x_inter_max = min(x1_max, x2_max)
        y_inter_max = min(y1_max, y2_max)
        
        # Check if there's no intersection
        if x_inter_max < x_inter_min or y_inter_max < y_inter_min:
            return 0.0
        
        # Calculate intersection area
        inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)
        
        # Calculate union area
        area1 = self.get_area()
        area2 = other.get_area()
        union_area = area1 + area2 - inter_area
        
        # Calculate IoU
        if union_area == 0:
            return 0.0
        
        iou = inter_area / union_area
        return float(iou)
    
    def __repr__(self) -> str:
        """String representation"""
        return (f"Detection(disease='{self.disease_name}', "
                f"bbox={self.bbox}, conf={self.confidence:.3f})")


# ============================================================================
# Lung Detection Model
# ============================================================================

class LungDetectionModel:
    """
    Lung disease detection model using YOLOv8 or YOLO26
    
    This class wraps YOLO models for detecting and localizing lung diseases
    in chest X-ray images. Supports both YOLOv8 and YOLO26 (YOLO11) architectures.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = 'yolov8',
        device: str = 'cuda',
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        nms_free: bool = False
    ):
        """
        Initialize detection model
        
        Args:
            model_path: Path to trained model weights (.pt file)
                       If None, uses a mock model for testing
            model_type: 'yolov8' or 'yolo26' (YOLO11)
            device: 'cuda' or 'cpu'
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS (ignored if nms_free=True)
            nms_free: Enable NMS-free detection (YOLO26 feature)
            
        Raises:
            MLServiceException: If model loading fails
        """
        self.model_path = model_path
        self.model_type = model_type.lower()
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.nms_free = nms_free
        self.model = None
        self.is_mock = False
        
        # Validate model type
        if self.model_type not in ['yolov8', 'yolo26']:
            logging.warning(f"Unknown model type '{model_type}', defaulting to 'yolov8'")
            self.model_type = 'yolov8'
        
        # Check device availability
        if device == 'cuda' and TORCH_AVAILABLE:
            if not torch.cuda.is_available():
                logging.warning("CUDA not available, falling back to CPU")
                self.device = 'cpu'
        
        # Load model
        self._load_model()
        
        logging.info(f"LungDetectionModel initialized:")
        logging.info(f"  Model type: {self.model_type}")
        logging.info(f"  Model path: {model_path}")
        logging.info(f"  Device: {self.device}")
        logging.info(f"  Confidence threshold: {confidence_threshold}")
        logging.info(f"  IoU threshold: {iou_threshold}")
        logging.info(f"  NMS-free: {self.nms_free}")
        logging.info(f"  Mock mode: {self.is_mock}")
    
    def _load_model(self):
        """
        Load YOLO model from checkpoint
        
        Supports both YOLOv8 and YOLO26 (YOLO11) architectures.
        
        Raises:
            MLServiceException: If model loading fails
        """
        try:
            if self.model_path is None or not Path(self.model_path).exists():
                logging.warning(f"Model file not found: {self.model_path}")
                logging.warning("Using mock model for testing")
                self.is_mock = True
                return
            
            if not YOLO_AVAILABLE:
                logging.warning("YOLOv8/YOLO26 not available, using mock model")
                self.is_mock = True
                return
            
            # Load YOLO model
            logging.info(f"Loading {self.model_type.upper()} model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # Configure NMS-free detection for YOLO26
            if self.model_type == 'yolo26' and self.nms_free:
                logging.info("  Configuring NMS-free detection (YOLO26 feature)")
                self.model.overrides['nms'] = False
            
            # Move to device
            if TORCH_AVAILABLE and self.device == 'cuda':
                self.model.to('cuda')
            
            logging.info("✓ Model loaded successfully")
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def _mock_predict(self, image: np.ndarray) -> List[Detection]:
        """
        Mock prediction for testing (when model is not available)
        
        Args:
            image: Input image
            
        Returns:
            List of mock detections
        """
        # Generate 1-3 random detections
        num_detections = np.random.randint(1, 4)
        detections = []
        
        height, width = image.shape[:2]
        
        for i in range(num_detections):
            # Random disease
            class_id = np.random.randint(0, len(DISEASE_CLASSES))
            disease_name = DISEASE_CLASSES[class_id]
            
            # Random bounding box
            x_min = np.random.randint(0, width // 2)
            y_min = np.random.randint(0, height // 2)
            x_max = np.random.randint(width // 2, width)
            y_max = np.random.randint(height // 2, height)
            
            # Random confidence
            confidence = np.random.uniform(0.3, 0.95)
            
            detection = Detection(
                disease_name=disease_name,
                bbox=(x_min, y_min, x_max, y_max),
                confidence=confidence,
                class_id=class_id
            )
            detections.append(detection)
        
        return detections
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Predict diseases and bounding boxes for a single image
        
        Args:
            image: Preprocessed image (H, W) or (H, W, C)
            
        Returns:
            List of Detection objects with bbox, class, confidence
            
        Raises:
            MLServiceException: If prediction fails
        """
        try:
            # Use mock prediction if model not available
            if self.is_mock:
                return self._mock_predict(image)
            
            # Ensure image is 3-channel for YOLOv8
            if len(image.shape) == 2:
                # Convert grayscale to RGB
                image = np.stack([image, image, image], axis=-1)
            
            # Run YOLOv8 inference
            results = self.model.predict(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            
            # Parse results
            detections = []
            
            if len(results) > 0:
                result = results[0]
                
                # Extract boxes, classes, and confidences
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()  # (x_min, y_min, x_max, y_max)
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for box, conf, cls_id in zip(boxes, confidences, class_ids):
                        # Ensure class_id is valid
                        if 0 <= cls_id < len(DISEASE_CLASSES):
                            disease_name = DISEASE_CLASSES[cls_id]
                        else:
                            disease_name = f"Unknown_{cls_id}"
                        
                        # Create detection
                        detection = Detection(
                            disease_name=disease_name,
                            bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                            confidence=float(conf),
                            class_id=int(cls_id)
                        )
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """
        Batch prediction for multiple images
        
        Args:
            images: List of preprocessed images
            
        Returns:
            List of detection lists (one per image)
            
        Raises:
            MLServiceException: If prediction fails
        """
        try:
            # Use mock prediction if model not available
            if self.is_mock:
                return [self._mock_predict(img) for img in images]
            
            # Process each image
            all_detections = []
            
            for image in images:
                detections = self.predict(image)
                all_detections.append(detections)
            
            return all_detections
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def get_model_info(self) -> Dict:
        """
        Get model information
        
        Returns:
            Dictionary with model metadata
        """
        info = {
            'model_type': self.model_type,
            'model_path': str(self.model_path) if self.model_path else None,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'nms_free': self.nms_free,
            'is_mock': self.is_mock,
            'num_classes': len(DISEASE_CLASSES),
            'disease_classes': DISEASE_CLASSES
        }
        
        if not self.is_mock and self.model is not None:
            try:
                info['model_architecture'] = 'YOLO26' if self.model_type == 'yolo26' else 'YOLOv8'
                info['model_loaded'] = True
            except:
                pass
        
        return info


def main():
    """Test detection model"""
    try:
        print("Testing Lung Detection Model")
        print("=" * 80)
        
        # Initialize model (mock mode since we don't have trained weights yet)
        model = LungDetectionModel(
            model_path=None,  # Will use mock mode
            device='cpu',
            confidence_threshold=0.3
        )
        
        print("\n✓ Model initialized successfully!")
        
        # Get model info
        info = model.get_model_info()
        print("\nModel Info:")
        for key, value in info.items():
            if key == 'disease_classes':
                print(f"  {key}: {len(value)} classes")
            else:
                print(f"  {key}: {value}")
        
        # Test with random image
        print("\nTesting prediction with random image...")
        test_image = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        
        detections = model.predict(test_image)
        
        print(f"\n✓ Prediction successful!")
        print(f"  Found {len(detections)} detections:")
        
        for i, det in enumerate(detections, 1):
            print(f"\n  Detection {i}:")
            print(f"    Disease: {det.disease_name}")
            print(f"    Confidence: {det.confidence:.3f}")
            print(f"    Bbox: {det.bbox}")
            print(f"    Area: {det.get_area()} pixels")
        
        # Test batch prediction
        print("\nTesting batch prediction...")
        batch_images = [test_image, test_image, test_image]
        batch_detections = model.predict_batch(batch_images)
        
        print(f"✓ Batch prediction successful!")
        print(f"  Processed {len(batch_detections)} images")
        print(f"  Total detections: {sum(len(d) for d in batch_detections)}")
        
        # Test Detection methods
        if len(detections) >= 2:
            print("\nTesting Detection methods...")
            det1, det2 = detections[0], detections[1]
            
            print(f"  Detection 1: {det1}")
            print(f"  Detection 2: {det2}")
            print(f"  IoU: {det1.iou(det2):.3f}")
            print(f"  Dict: {det1.to_dict()}")
        
        print("\n" + "=" * 80)
        print("✓ Detection model test successful!")
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
