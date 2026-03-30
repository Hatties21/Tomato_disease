"""
Segmentation Pipeline

This module implements the two-stage segmentation pipeline:
1. YOLO26 detection (bounding boxes)
2. SAM 3 segmentation (pixel-level masks)

Key Features:
- Two-stage detection + segmentation workflow
- Area calculation and severity classification
- Backward compatibility with detection-only mode
- Performance tracking and optimization
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from components.lung_detection_model import LungDetectionModel, Detection
from components.sam3_segmenter import SAM3_Segmenter
from components.area_calculator import Area_Calculator
from components.severity_classifier import Severity_Classifier
from components.segmentation_models import (
    SegmentationResult,
    SegmentationConfig,
    SegmentationError,
    InferenceError
)
from components.lung_preprocessing import PreprocessingPipeline
from logger import logging


# ============================================================================
# Segmentation_Pipeline Class
# ============================================================================

class Segmentation_Pipeline:
    """
    Two-stage pipeline: YOLO26 detection + SAM 3 segmentation
    
    Workflow:
    1. Preprocess X-ray image
    2. YOLO26 detects disease regions (bounding boxes)
    3. SAM 3 refines each bbox into pixel-level mask
    4. Calculate area and classify severity
    5. Return complete SegmentationResult
    """

    
    def __init__(
        self,
        yolo_model_path: Optional[str] = None,
        sam_model_path: Optional[str] = None,
        device: str = 'cuda',
        enable_segmentation: bool = True,
        config: Optional[SegmentationConfig] = None
    ):
        """
        Initialize segmentation pipeline
        
        Args:
            yolo_model_path: Path to YOLO26 weights
            sam_model_path: Path to SAM 3 weights
            device: 'cuda' or 'cpu'
            enable_segmentation: Enable/disable segmentation (backward compatibility)
            config: Pipeline configuration
        """
        self.yolo_model_path = yolo_model_path
        self.sam_model_path = sam_model_path
        self.device = device
        self.enable_segmentation = enable_segmentation
        self.config = config or SegmentationConfig()
        
        # Validate config
        self.config.validate()
        
        # Initialize components
        self._initialize_components()
        
        logging.info(f"Segmentation_Pipeline initialized:")
        logging.info(f"  YOLO model: {yolo_model_path}")
        logging.info(f"  SAM model: {sam_model_path}")
        logging.info(f"  Device: {device}")
        logging.info(f"  Segmentation enabled: {enable_segmentation}")

    
    def _initialize_components(self):
        """Initialize all pipeline components"""
        try:
            # 1. Preprocessor
            self.preprocessor = PreprocessingPipeline(
                target_size=(512, 512),
                apply_clahe=True,
                normalize=True
            )
            
            # 2. YOLO26 Detector
            self.detector = LungDetectionModel(
                model_path=self.yolo_model_path,
                model_type='yolo26',
                device=self.device,
                confidence_threshold=0.25
            )
            
            # 3. SAM 3 Segmenter (only if segmentation enabled)
            if self.enable_segmentation:
                self.segmenter = SAM3_Segmenter(
                    model_path=self.sam_model_path,
                    model_variant=self.config.sam3_model_variant,
                    device=self.config.sam3_device,
                    confidence_threshold=self.config.confidence_threshold
                )
                
                # 4. Area Calculator
                self.area_calculator = Area_Calculator(
                    pixel_spacing_mm=(0.143, 0.143),
                    default_lung_area_cm2=1500.0
                )
                
                # 5. Severity Classifier
                self.severity_classifier = Severity_Classifier(
                    default_thresholds=self.config.severity_thresholds,
                    disease_specific_thresholds=self.config.disease_specific_thresholds
                )
            
            logging.info("✓ All pipeline components initialized")
            
        except Exception as e:
            raise SegmentationError(f"Failed to initialize pipeline: {str(e)}")

    
    def predict_with_segmentation(
        self,
        image_path: str,
        text_prompts: Optional[Dict[str, str]] = None,
        patient_metadata: Optional[Dict] = None
    ) -> SegmentationResult:
        """
        Complete prediction with segmentation
        
        Args:
            image_path: Path to X-ray image
            text_prompts: Optional dict mapping disease names to text prompts
            patient_metadata: Optional patient information
            
        Returns:
            SegmentationResult with detections and masks
        """
        start_time = time.time()
        
        try:
            # Step 1: Preprocess image
            logging.info(f"Processing image: {Path(image_path).stem}")
            preprocessed, metadata = self.preprocessor.preprocess(
                image_path,
                return_metadata=True
            )
            
            # Convert to 3-channel
            if len(preprocessed.shape) == 2:
                preprocessed_3ch = np.stack([preprocessed] * 3, axis=-1)
            else:
                preprocessed_3ch = preprocessed
            
            # Step 2: YOLO26 Detection
            detection_start = time.time()
            detections = self.detector.predict(preprocessed_3ch)
            detection_time_ms = (time.time() - detection_start) * 1000
            
            logging.info(f"  Detection: {len(detections)} findings in {detection_time_ms:.1f}ms")
            
            # If segmentation disabled, return detection-only result
            if not self.enable_segmentation:
                return SegmentationResult(
                    detections=detections,
                    segmentation_masks=[],
                    detection_time_ms=detection_time_ms,
                    segmentation_time_ms=0.0
                )
            
            # Step 3: SAM 3 Segmentation
            segmentation_start = time.time()
            segmentation_masks = []
            
            for detection in detections:
                try:
                    # Get text prompt if provided
                    text_prompt = None
                    if text_prompts and detection.disease_name in text_prompts:
                        text_prompt = text_prompts[detection.disease_name]
                    
                    # Segment from bbox (with optional text prompt)
                    mask = self.segmenter.segment_combined(
                        image=preprocessed_3ch,
                        bbox=detection.bbox,
                        text_prompt=text_prompt,
                        disease_name=detection.disease_name,
                        confidence_threshold=self.config.confidence_threshold
                    )
                    
                    segmentation_masks.append(mask)
                    
                except Exception as e:
                    logging.warning(f"  Segmentation failed for {detection.disease_name}: {e}")
                    # Continue with other detections
            
            segmentation_time_ms = (time.time() - segmentation_start) * 1000
            logging.info(f"  Segmentation: {len(segmentation_masks)} masks in {segmentation_time_ms:.1f}ms")
            
            # Step 4: Calculate areas
            area_result = self.area_calculator.calculate_multi_region_areas(segmentation_masks)
            
            # Step 5: Classify severity
            severity_result = self.severity_classifier.classify_batch(segmentation_masks)
            
            # Build result
            result = SegmentationResult(
                detections=detections,
                segmentation_masks=segmentation_masks,
                total_affected_area_percentage=area_result['total_percentage'],
                severity_scores={
                    cls['disease_name']: cls['severity_score']
                    for cls in severity_result['classifications']
                },
                detection_time_ms=detection_time_ms,
                segmentation_time_ms=segmentation_time_ms
            )
            
            total_time_ms = (time.time() - start_time) * 1000
            logging.info(f"✓ Complete: {total_time_ms:.1f}ms total")
            
            return result
            
        except Exception as e:
            raise InferenceError(f"Prediction failed: {str(e)}")

    
    def predict_batch_with_segmentation(
        self,
        image_paths: List[str],
        text_prompts_list: Optional[List[Dict[str, str]]] = None,
        patient_metadata_list: Optional[List[Dict]] = None
    ) -> List[SegmentationResult]:
        """
        Batch prediction with segmentation
        
        Args:
            image_paths: List of image file paths
            text_prompts_list: Optional list of text prompt dicts
            patient_metadata_list: Optional list of patient metadata
            
        Returns:
            List of SegmentationResult objects
        """
        results = []
        
        logging.info(f"Starting batch segmentation for {len(image_paths)} images")
        
        for i, image_path in enumerate(image_paths):
            try:
                # Get text prompts for this image
                text_prompts = None
                if text_prompts_list and i < len(text_prompts_list):
                    text_prompts = text_prompts_list[i]
                
                # Get metadata for this image
                metadata = None
                if patient_metadata_list and i < len(patient_metadata_list):
                    metadata = patient_metadata_list[i]
                
                # Predict
                result = self.predict_with_segmentation(
                    image_path,
                    text_prompts,
                    metadata
                )
                results.append(result)
                
            except Exception as e:
                logging.error(f"Failed to process {image_path}: {str(e)}")
                # Create error result
                error_result = SegmentationResult(
                    detections=[],
                    segmentation_masks=[]
                )
                results.append(error_result)
        
        logging.info(f"✓ Batch complete: {len(results)}/{len(image_paths)} successful")
        
        return results

    
    def switch_segmentation_mode(self, enabled: bool):
        """
        Enable or disable segmentation
        
        Args:
            enabled: True to enable, False to disable
        """
        self.enable_segmentation = enabled
        logging.info(f"Segmentation mode: {'enabled' if enabled else 'disabled'}")
    
    def get_pipeline_info(self) -> Dict:
        """
        Get pipeline configuration and status
        
        Returns:
            Dictionary with pipeline information
        """
        info = {
            'yolo_model_path': str(self.yolo_model_path) if self.yolo_model_path else None,
            'sam_model_path': str(self.sam_model_path) if self.sam_model_path else None,
            'device': self.device,
            'segmentation_enabled': self.enable_segmentation,
            'sam3_model_variant': self.config.sam3_model_variant,
            'confidence_threshold': self.config.confidence_threshold,
            'detector_info': self.detector.get_model_info() if hasattr(self.detector, 'get_model_info') else {}
        }
        
        if self.enable_segmentation:
            info['segmenter_info'] = self.segmenter.get_model_info() if hasattr(self.segmenter, 'get_model_info') else {}
            info['area_calculator_info'] = self.area_calculator.get_calculator_info() if hasattr(self.area_calculator, 'get_calculator_info') else {}
            info['severity_classifier_info'] = self.severity_classifier.get_classifier_info() if hasattr(self.severity_classifier, 'get_classifier_info') else {}
        
        return info


# ============================================================================
# Utility Functions
# ============================================================================

def create_default_segmentation_pipeline(
    yolo_model_path: Optional[str] = None,
    sam_model_path: Optional[str] = None,
    device: str = 'cpu',
    enable_segmentation: bool = True
) -> Segmentation_Pipeline:
    """
    Create segmentation pipeline with default configuration
    
    Args:
        yolo_model_path: Path to YOLO26 weights
        sam_model_path: Path to SAM 3 weights
        device: 'cuda' or 'cpu'
        enable_segmentation: Enable/disable segmentation
        
    Returns:
        Initialized Segmentation_Pipeline
    """
    # Use default paths if not provided
    if yolo_model_path is None:
        yolo_model_path = 'models/yolo26-phase1-v1.0/training/weights/best.pt'
    
    if sam_model_path is None:
        sam_model_path = 'models/sam3/sam3_vit_h.pth'
    
    # Create default config
    config = SegmentationConfig(
        sam3_model_path=sam_model_path,
        sam3_device=device,
        enable_segmentation=enable_segmentation
    )
    
    return Segmentation_Pipeline(
        yolo_model_path=yolo_model_path,
        sam_model_path=sam_model_path,
        device=device,
        enable_segmentation=enable_segmentation,
        config=config
    )


# ============================================================================
# Example Usage
# ============================================================================

def main():
    """Test Segmentation_Pipeline"""
    try:
        print("Testing Segmentation_Pipeline")
        print("=" * 80)
        
        # Create pipeline
        pipeline = create_default_segmentation_pipeline(
            device='cpu',
            enable_segmentation=True
        )
        
        print("\n✓ Pipeline initialized successfully!")
        
        # Get pipeline info
        info = pipeline.get_pipeline_info()
        print("\nPipeline Info:")
        for key, value in info.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for k, v in value.items():
                    print(f"    {k}: {v}")
            else:
                print(f"  {key}: {value}")
        
        # Test mode switching
        print("\nTesting mode switching...")
        pipeline.switch_segmentation_mode(False)
        print(f"  Segmentation enabled: {pipeline.enable_segmentation}")
        
        pipeline.switch_segmentation_mode(True)
        print(f"  Segmentation enabled: {pipeline.enable_segmentation}")
        
        print("\n" + "=" * 80)
        print("✓ Segmentation_Pipeline test successful!")
        print("\nNote: Full prediction test requires actual X-ray images")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
