"""
Pseudo Label Generator for Unlabeled Images
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PseudoLabeler:
    """
    Generate pseudo labels for unlabeled images using a pretrained model
    """
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        """
        Initialize pseudo labeler
        
        Args:
            model_path: Path to pretrained model
            confidence_threshold: Minimum confidence for pseudo labels
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load pretrained model"""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics package not installed")
        
        self.model = YOLO(self.model_path)
        logger.info(f"✓ Pseudo labeling model loaded: {self.model_path}")
    
    def generate_labels(self, image_paths: List[str], output_dir: str) -> Dict[str, Any]:
        """
        Generate pseudo labels for images
        
        Args:
            image_paths: List of image paths to label
            output_dir: Directory to save label files
            
        Returns:
            Statistics about generated labels
        """
        logger.info(f"Generating pseudo labels for {len(image_paths)} images...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        total_labels = 0
        images_with_labels = 0
        
        for i, img_path in enumerate(image_paths):
            if (i + 1) % 1000 == 0:
                logger.info(f"  Processed {i + 1}/{len(image_paths)} images...")
            
            # Run inference
            results = self.model.predict(img_path, conf=self.confidence_threshold, verbose=False)
            
            # Extract predictions
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                
                # Create label file
                img_name = Path(img_path).stem
                label_file = output_path / f"{img_name}.txt"
                
                with open(label_file, 'w') as f:
                    for box in boxes:
                        # Get box data (already in YOLO format from ultralytics)
                        class_id = int(box.cls[0])
                        x_center, y_center, width, height = box.xywhn[0].tolist()
                        confidence = float(box.conf[0])
                        
                        # Only save if confidence >= threshold
                        if confidence >= self.confidence_threshold:
                            f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")
                            total_labels += 1
                
                if total_labels > 0:
                    images_with_labels += 1
        
        logger.info(f"\n✓ Pseudo labeling complete:")
        logger.info(f"  Images processed: {len(image_paths)}")
        logger.info(f"  Images with labels: {images_with_labels}")
        logger.info(f"  Total labels generated: {total_labels}")
        logger.info(f"  Average labels per image: {total_labels / max(images_with_labels, 1):.2f}")
        
        return {
            'total_images': len(image_paths),
            'images_with_labels': images_with_labels,
            'total_labels': total_labels,
            'confidence_threshold': self.confidence_threshold
        }
    
    def generate_labels_from_directory(self, images_dir: str, output_dir: str, 
                                      extensions: List[str] = ['.png', '.jpg', '.jpeg']) -> Dict[str, Any]:
        """
        Generate pseudo labels for all images in a directory
        
        Args:
            images_dir: Directory containing images
            output_dir: Directory to save label files
            extensions: List of image file extensions to process
            
        Returns:
            Statistics about generated labels
        """
        images_path = Path(images_dir)
        
        # Find all images
        image_files = []
        for ext in extensions:
            image_files.extend(list(images_path.glob(f"*{ext}")))
            image_files.extend(list(images_path.glob(f"*{ext.upper()}")))
        
        logger.info(f"Found {len(image_files)} images in {images_dir}")
        
        return self.generate_labels([str(f) for f in image_files], output_dir)
