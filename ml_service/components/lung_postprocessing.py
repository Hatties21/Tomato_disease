"""
Lung Detection Postprocessing Pipeline

This module handles postprocessing of detection results including:
- Non-Maximum Suppression (NMS)
- Confidence threshold filtering
- Coordinate mapping from model size to original size
- Configurable threshold support

Key Features:
- NMS algorithm for duplicate removal
- Confidence filtering
- Coordinate transformation
- Batch processing support
"""

import os
import sys
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException
from components.lung_detection_model import Detection


class PostprocessingPipeline:
    """
    Postprocessing pipeline for detection results
    
    Handles NMS, confidence filtering, and coordinate mapping.
    """
    
    def __init__(
        self,
        confidence_threshold: float = 0.3,
        nms_threshold: float = 0.5,
        max_detections_per_image: int = 50
    ):
        """
        Initialize postprocessing pipeline
        
        Args:
            confidence_threshold: Minimum confidence to keep detection
            nms_threshold: IoU threshold for Non-Maximum Suppression
            max_detections_per_image: Maximum number of detections to keep
        """
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.max_detections_per_image = max_detections_per_image
        
        logging.info(f"Postprocessing pipeline initialized:")
        logging.info(f"  Confidence threshold: {confidence_threshold}")
        logging.info(f"  NMS threshold: {nms_threshold}")
        logging.info(f"  Max detections: {max_detections_per_image}")
    
    def filter_by_confidence(
        self,
        detections: List[Detection],
        threshold: Optional[float] = None
    ) -> List[Detection]:
        """
        Filter detections by confidence threshold
        
        Args:
            detections: List of detections
            threshold: Confidence threshold (uses self.confidence_threshold if None)
            
        Returns:
            Filtered list with low-confidence detections removed
        """
        try:
            if threshold is None:
                threshold = self.confidence_threshold
            
            filtered = [
                det for det in detections
                if det.confidence >= threshold
            ]
            
            logging.debug(f"Confidence filtering: {len(detections)} -> {len(filtered)} detections")
            
            return filtered
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def apply_nms(
        self,
        detections: List[Detection],
        iou_threshold: Optional[float] = None
    ) -> List[Detection]:
        """
        Apply Non-Maximum Suppression to remove duplicate detections
        
        NMS Algorithm:
        1. Sort detections by confidence (descending)
        2. For each detection:
           a. Keep it if it doesn't overlap significantly with higher-confidence detections
           b. Remove it if IoU > threshold with a kept detection of the same class
        3. Return kept detections
        
        Args:
            detections: List of raw detections
            iou_threshold: IoU threshold (uses self.nms_threshold if None)
            
        Returns:
            Filtered list with duplicates removed
        """
        try:
            if iou_threshold is None:
                iou_threshold = self.nms_threshold
            
            if len(detections) == 0:
                return []
            
            # Sort by confidence (descending)
            sorted_detections = sorted(
                detections,
                key=lambda d: d.confidence,
                reverse=True
            )
            
            # Keep track of which detections to keep
            keep = []
            
            # Process each detection
            for i, det in enumerate(sorted_detections):
                # Check if this detection overlaps with any kept detection
                should_keep = True
                
                for kept_det in keep:
                    # Only compare detections of the same class
                    if det.class_id == kept_det.class_id:
                        # Calculate IoU
                        iou = det.iou(kept_det)
                        
                        # If IoU is too high, this is a duplicate
                        if iou > iou_threshold:
                            should_keep = False
                            break
                
                # Keep this detection if it's not a duplicate
                if should_keep:
                    keep.append(det)
            
            logging.debug(f"NMS: {len(detections)} -> {len(keep)} detections")
            
            return keep
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def map_to_original_size(
        self,
        detections: List[Detection],
        original_size: Tuple[int, int],
        model_size: Tuple[int, int]
    ) -> List[Detection]:
        """
        Map bounding box coordinates from model size to original image size
        
        Args:
            detections: List of detections with model-size coordinates
            original_size: Original image (width, height)
            model_size: Model input (width, height)
            
        Returns:
            Detections with coordinates mapped to original size
        """
        try:
            if original_size == model_size:
                # No mapping needed
                return detections
            
            # Calculate scale factors
            scale_x = original_size[0] / model_size[0]
            scale_y = original_size[1] / model_size[1]
            
            # Map each detection
            mapped_detections = []
            
            for det in detections:
                x_min, y_min, x_max, y_max = det.bbox
                
                # Scale coordinates
                new_x_min = int(x_min * scale_x)
                new_y_min = int(y_min * scale_y)
                new_x_max = int(x_max * scale_x)
                new_y_max = int(y_max * scale_y)
                
                # Ensure coordinates are within bounds
                new_x_min = max(0, min(new_x_min, original_size[0]))
                new_y_min = max(0, min(new_y_min, original_size[1]))
                new_x_max = max(0, min(new_x_max, original_size[0]))
                new_y_max = max(0, min(new_y_max, original_size[1]))
                
                # Create new detection with mapped coordinates
                mapped_det = Detection(
                    disease_name=det.disease_name,
                    bbox=(new_x_min, new_y_min, new_x_max, new_y_max),
                    confidence=det.confidence,
                    class_id=det.class_id
                )
                
                mapped_detections.append(mapped_det)
            
            logging.debug(f"Coordinate mapping: {model_size} -> {original_size}")
            
            return mapped_detections
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def limit_detections(
        self,
        detections: List[Detection],
        max_detections: Optional[int] = None
    ) -> List[Detection]:
        """
        Limit number of detections to maximum
        
        Args:
            detections: List of detections
            max_detections: Maximum number to keep (uses self.max_detections_per_image if None)
            
        Returns:
            Limited list of detections (highest confidence first)
        """
        try:
            if max_detections is None:
                max_detections = self.max_detections_per_image
            
            if len(detections) <= max_detections:
                return detections
            
            # Sort by confidence and take top N
            sorted_detections = sorted(
                detections,
                key=lambda d: d.confidence,
                reverse=True
            )
            
            limited = sorted_detections[:max_detections]
            
            logging.debug(f"Limiting detections: {len(detections)} -> {len(limited)}")
            
            return limited
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def postprocess(
        self,
        detections: List[Detection],
        original_size: Optional[Tuple[int, int]] = None,
        model_size: Optional[Tuple[int, int]] = None,
        confidence_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None
    ) -> List[Detection]:
        """
        Complete postprocessing pipeline
        
        Steps:
        1. Filter by confidence
        2. Apply NMS
        3. Map coordinates to original size (if provided)
        4. Limit number of detections
        
        Args:
            detections: Raw detections from model
            original_size: Original image size (width, height)
            model_size: Model input size (width, height)
            confidence_threshold: Override default confidence threshold
            nms_threshold: Override default NMS threshold
            
        Returns:
            Postprocessed detections
        """
        try:
            # Step 1: Filter by confidence
            filtered = self.filter_by_confidence(detections, confidence_threshold)
            
            # Step 2: Apply NMS
            nms_filtered = self.apply_nms(filtered, nms_threshold)
            
            # Step 3: Map coordinates (if sizes provided)
            if original_size is not None and model_size is not None:
                mapped = self.map_to_original_size(nms_filtered, original_size, model_size)
            else:
                mapped = nms_filtered
            
            # Step 4: Limit detections
            limited = self.limit_detections(mapped)
            
            logging.info(f"Postprocessing: {len(detections)} -> {len(limited)} detections")
            
            return limited
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def postprocess_batch(
        self,
        batch_detections: List[List[Detection]],
        original_sizes: Optional[List[Tuple[int, int]]] = None,
        model_size: Optional[Tuple[int, int]] = None
    ) -> List[List[Detection]]:
        """
        Postprocess a batch of detection results
        
        Args:
            batch_detections: List of detection lists
            original_sizes: List of original image sizes
            model_size: Model input size
            
        Returns:
            List of postprocessed detection lists
        """
        try:
            postprocessed_batch = []
            
            for i, detections in enumerate(batch_detections):
                # Get original size for this image
                if original_sizes is not None and i < len(original_sizes):
                    original_size = original_sizes[i]
                else:
                    original_size = None
                
                # Postprocess
                postprocessed = self.postprocess(
                    detections,
                    original_size=original_size,
                    model_size=model_size
                )
                
                postprocessed_batch.append(postprocessed)
            
            return postprocessed_batch
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def get_config(self) -> Dict:
        """
        Get postprocessing configuration
        
        Returns:
            Dictionary with configuration parameters
        """
        return {
            'confidence_threshold': self.confidence_threshold,
            'nms_threshold': self.nms_threshold,
            'max_detections_per_image': self.max_detections_per_image
        }


def main():
    """Test postprocessing pipeline"""
    try:
        print("Testing Postprocessing Pipeline")
        print("=" * 80)
        
        # Import detection model for testing
        from lung_detection_model import LungDetectionModel
        
        # Initialize postprocessing pipeline
        postprocessor = PostprocessingPipeline(
            confidence_threshold=0.3,
            nms_threshold=0.5,
            max_detections_per_image=20
        )
        
        print("\n✓ Postprocessing pipeline initialized")
        print(f"  Config: {postprocessor.get_config()}")
        
        # Create mock detections for testing
        print("\nCreating mock detections...")
        
        # Generate some overlapping detections (for NMS testing)
        mock_detections = [
            Detection("Pneumonia", (100, 100, 200, 200), 0.9, 10),
            Detection("Pneumonia", (105, 105, 205, 205), 0.85, 10),  # Overlaps with first
            Detection("Pneumonia", (110, 110, 210, 210), 0.8, 10),   # Overlaps with first two
            Detection("Mass", (300, 300, 400, 400), 0.7, 8),
            Detection("Nodule", (500, 500, 550, 550), 0.6, 9),
            Detection("Infiltration", (150, 150, 250, 250), 0.25, 7),  # Low confidence
            Detection("Atelectasis", (50, 50, 150, 150), 0.4, 0),
        ]
        
        print(f"  Created {len(mock_detections)} mock detections")
        
        # Test confidence filtering
        print("\nTesting confidence filtering...")
        filtered = postprocessor.filter_by_confidence(mock_detections, threshold=0.3)
        print(f"  Before: {len(mock_detections)} detections")
        print(f"  After: {len(filtered)} detections (threshold=0.3)")
        
        # Test NMS
        print("\nTesting NMS...")
        nms_filtered = postprocessor.apply_nms(filtered, iou_threshold=0.5)
        print(f"  Before: {len(filtered)} detections")
        print(f"  After: {len(nms_filtered)} detections (IoU threshold=0.5)")
        
        for det in nms_filtered:
            print(f"    - {det.disease_name}: {det.confidence:.3f} at {det.bbox}")
        
        # Test coordinate mapping
        print("\nTesting coordinate mapping...")
        model_size = (512, 512)
        original_size = (1024, 1024)
        
        mapped = postprocessor.map_to_original_size(
            nms_filtered,
            original_size=original_size,
            model_size=model_size
        )
        
        print(f"  Mapping from {model_size} to {original_size}")
        print(f"  Example: {nms_filtered[0].bbox} -> {mapped[0].bbox}")
        
        # Test complete postprocessing
        print("\nTesting complete postprocessing...")
        postprocessed = postprocessor.postprocess(
            mock_detections,
            original_size=original_size,
            model_size=model_size
        )
        
        print(f"  Input: {len(mock_detections)} detections")
        print(f"  Output: {len(postprocessed)} detections")
        print(f"\n  Final detections:")
        for i, det in enumerate(postprocessed, 1):
            print(f"    {i}. {det.disease_name}: {det.confidence:.3f} at {det.bbox}")
        
        print("\n" + "=" * 80)
        print("✓ Postprocessing pipeline test successful!")
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
