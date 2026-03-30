"""
Lung Prediction Pipeline

This module implements the main prediction pipeline that orchestrates all components:
- Preprocessing
- Detection
- Postprocessing
- Grad-CAM generation
- Triage classification

The pipeline provides a complete end-to-end workflow for lung X-ray analysis.
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from components.lung_preprocessing import PreprocessingPipeline
from components.lung_detection_model import LungDetectionModel, Detection
from components.lung_postprocessing import PostprocessingPipeline
from components.triage_classifier import TriageClassifier
from components.model_switcher import ModelSwitcher
from explainability.grad_cam import GradCAM
from logger import logging
from exceptions import MLServiceException


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class PredictionResult:
    """Complete prediction result for one X-ray image"""
    
    # Identifiers
    image_id: str
    patient_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Patient metadata
    patient_age: Optional[int] = None
    patient_gender: Optional[str] = None
    view_position: Optional[str] = None  # PA, AP, Lateral
    
    # Detections
    detections: List[Detection] = field(default_factory=list)
    
    # Triage
    triage_level: str = "normal"
    triage_priority_score: int = 0
    
    # Explainability
    heatmaps: Dict[str, str] = field(default_factory=dict)  # disease_name -> heatmap_path
    annotated_image_path: Optional[str] = None  # Path to image with bounding boxes
    
    # Performance metrics
    inference_time_ms: float = 0.0
    preprocessing_time_ms: float = 0.0
    postprocessing_time_ms: float = 0.0
    total_time_ms: float = 0.0
    
    # Backward compatibility
    max_confidence: float = 0.0
    primary_disease: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        result = asdict(self)
        
        # Convert Detection objects to dicts
        result['detections'] = [d.to_dict() if hasattr(d, 'to_dict') else d for d in self.detections]
        
        return result
    
    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=2)
    
    def get_findings_summary(self) -> Dict[str, int]:
        """Get count of findings per disease type"""
        summary = {}
        for detection in self.detections:
            disease = detection.disease_name
            summary[disease] = summary.get(disease, 0) + 1
        return summary
    
    def get_critical_findings(self) -> List[Detection]:
        """Get only critical-level findings"""
        # Critical diseases: Pneumothorax, Massive Pleural Effusion
        critical_diseases = ["Pneumothorax", "Pleural Effusion"]
        critical = []
        
        for detection in self.detections:
            if detection.disease_name in critical_diseases and detection.confidence > 0.7:
                critical.append(detection)
        
        return critical


# ============================================================================
# Configuration Classes
# ============================================================================

@dataclass
class ModelConfig:
    """Model configuration"""
    model_type: str = "yolo26"  # Changed default to yolo26
    model_path: Optional[str] = None
    input_size: Tuple[int, int] = (512, 512)
    num_classes: int = 14
    device: str = "cpu"
    confidence_threshold: float = 0.01  # Lower default threshold
    iou_threshold: float = 0.45
    nms_free: bool = True  # Enable NMS-free for YOLO26
    enable_model_switching: bool = True  # Enable model switching


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration"""
    target_size: Tuple[int, int] = (512, 512)
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_size: Tuple[int, int] = (8, 8)
    normalize: bool = True
    normalize_mean: float = 0.485
    normalize_std: float = 0.229
    lung_segmentation: bool = False


@dataclass
class PostprocessingConfig:
    """Postprocessing configuration"""
    confidence_threshold: float = 0.3
    nms_threshold: float = 0.5
    max_detections: int = 50


@dataclass
class PipelineConfig:
    """Complete pipeline configuration"""
    model: ModelConfig = field(default_factory=ModelConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    postprocessing: PostprocessingConfig = field(default_factory=PostprocessingConfig)
    enable_gradcam: bool = True
    enable_triage: bool = True
    save_heatmaps: bool = True
    heatmap_dir: str = "backend/uploads/heatmaps"


# ============================================================================
# Main Pipeline Class
# ============================================================================

class LungPredictionPipeline:
    """
    Main prediction pipeline for lung X-ray analysis
    
    Orchestrates all components:
    1. Preprocessing
    2. Detection (YOLOv8 or YOLO26)
    3. Postprocessing
    4. Grad-CAM generation
    5. Triage classification
    
    Supports dynamic model switching between YOLOv8 and YOLO26.
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize prediction pipeline
        
        Args:
            config: Pipeline configuration (uses defaults if None)
        """
        self.config = config or PipelineConfig()
        
        # Initialize model switcher if enabled
        if self.config.model.enable_model_switching:
            self.model_switcher = ModelSwitcher(
                device=self.config.model.device,
                fallback_enabled=True
            )
            self.use_switcher = True
        else:
            self.model_switcher = None
            self.use_switcher = False
        
        # Initialize components
        self._initialize_components()
        
        # Create heatmap directory
        if self.config.save_heatmaps:
            os.makedirs(self.config.heatmap_dir, exist_ok=True)
        
        logging.info("LungPredictionPipeline initialized successfully")
        logging.info(f"  Model: {self.config.model.model_type}")
        logging.info(f"  Device: {self.config.model.device}")
        logging.info(f"  Model switching: {self.use_switcher}")
        logging.info(f"  Grad-CAM: {self.config.enable_gradcam}")
        logging.info(f"  Triage: {self.config.enable_triage}")
    
    def _initialize_components(self):
        """Initialize all pipeline components"""
        try:
            # 1. Preprocessing
            self.preprocessor = PreprocessingPipeline(
                target_size=self.config.preprocessing.target_size,
                apply_clahe=self.config.preprocessing.apply_clahe,
                clahe_clip_limit=self.config.preprocessing.clahe_clip_limit,
                clahe_tile_size=self.config.preprocessing.clahe_tile_size,
                normalize=self.config.preprocessing.normalize,
                normalize_mean=self.config.preprocessing.normalize_mean,
                normalize_std=self.config.preprocessing.normalize_std,
                lung_segmentation=self.config.preprocessing.lung_segmentation
            )
            
            # 2. Detection Model
            if self.use_switcher:
                # Use model switcher
                logging.info("Using ModelSwitcher for model management")
                
                # Switch to configured model type
                model_type = self.config.model.model_type
                if model_type in self.model_switcher.models:
                    self.model_switcher.switch_to(model_type)
                else:
                    # Fallback to first available model
                    available_models = list(self.model_switcher.models.keys())
                    if available_models:
                        logging.warning(f"Model '{model_type}' not found, using '{available_models[0]}'")
                        self.model_switcher.switch_to(available_models[0])
                
                self.detector = self.model_switcher.get_active_model()
            else:
                # Direct model loading (legacy)
                self.detector = LungDetectionModel(
                    model_path=self.config.model.model_path,
                    model_type=self.config.model.model_type,
                    device=self.config.model.device,
                    confidence_threshold=self.config.model.confidence_threshold,
                    iou_threshold=self.config.model.iou_threshold,
                    nms_free=self.config.model.nms_free
                )
            
            # 3. Postprocessing
            self.postprocessor = PostprocessingPipeline(
                confidence_threshold=self.config.postprocessing.confidence_threshold,
                nms_threshold=self.config.postprocessing.nms_threshold,
                max_detections_per_image=self.config.postprocessing.max_detections
            )
            
            # 4. Grad-CAM (optional)
            if self.config.enable_gradcam:
                self.gradcam = GradCAM()
            
            # 5. Triage Classifier (optional)
            if self.config.enable_triage:
                self.triage_classifier = TriageClassifier()
            
            logging.info("✓ All pipeline components initialized")
            
        except Exception as e:
            raise MLServiceException(e, sys)
    
    def predict_complete(
        self,
        image_path: str,
        patient_metadata: Optional[Dict] = None
    ) -> PredictionResult:
        """
        Complete prediction workflow for a single image
        
        Args:
            image_path: Path to X-ray image file
            patient_metadata: Optional patient information
            
        Returns:
            PredictionResult with all findings and visualizations
        """
        start_time = time.time()
        
        try:
            # Extract image ID from path
            image_id = Path(image_path).stem
            
            # Initialize result
            result = PredictionResult(
                image_id=image_id,
                patient_id=patient_metadata.get('patient_id') if patient_metadata else None,
                patient_age=patient_metadata.get('patient_age') if patient_metadata else None,
                patient_gender=patient_metadata.get('patient_gender') if patient_metadata else None,
                view_position=patient_metadata.get('view_position') if patient_metadata else None
            )
            
            # Step 1: Preprocessing
            logging.info(f"Processing image: {image_id}")
            preprocess_start = time.time()
            
            preprocessed, metadata = self.preprocessor.preprocess(
                image_path,
                return_metadata=True
            )
            
            result.preprocessing_time_ms = (time.time() - preprocess_start) * 1000
            logging.info(f"  Preprocessing: {result.preprocessing_time_ms:.1f}ms")
            
            # Step 2: Detection
            inference_start = time.time()
            
            # Convert to 3-channel for detection model
            if len(preprocessed.shape) == 2:
                preprocessed_3ch = np.stack([preprocessed] * 3, axis=-1)
            else:
                preprocessed_3ch = preprocessed
            
            detections = self.detector.predict(preprocessed_3ch)
            
            result.inference_time_ms = (time.time() - inference_start) * 1000
            logging.info(f"  Inference: {result.inference_time_ms:.1f}ms")
            logging.info(f"  Raw detections: {len(detections)}")
            
            # Step 3: Postprocessing
            postprocess_start = time.time()
            
            # Apply NMS
            detections = self.postprocessor.apply_nms(detections)
            
            # Filter by confidence
            detections = self.postprocessor.filter_by_confidence(detections)
            
            # Map coordinates to original size if needed
            if 'image_width' in metadata and 'image_height' in metadata:
                original_size = (metadata['image_width'], metadata['image_height'])
                model_size = self.config.preprocessing.target_size
                detections = self.postprocessor.map_to_original_size(
                    detections,
                    original_size=original_size,
                    model_size=model_size
                )
            
            result.postprocessing_time_ms = (time.time() - postprocess_start) * 1000
            logging.info(f"  Postprocessing: {result.postprocessing_time_ms:.1f}ms")
            logging.info(f"  Final detections: {len(detections)}")
            
            # Store detections
            result.detections = detections
            
            # Step 4: Grad-CAM generation (optional)
            if self.config.enable_gradcam and len(detections) > 0:
                logging.info("  Generating Grad-CAM heatmaps...")
                for detection in detections[:5]:  # Limit to top 5 detections
                    try:
                        heatmap = self.gradcam.compute_heatmap(
                            preprocessed_3ch[np.newaxis, ...],
                            class_idx=detection.class_id
                        )
                        
                        # Save heatmap if enabled
                        if self.config.save_heatmaps:
                            heatmap_filename = self.gradcam.generate_unique_filename(
                                image_id=image_id,
                                disease_name=detection.disease_name,
                                extension='png'  # Already includes .png
                            )
                            heatmap_path = os.path.join(self.config.heatmap_dir, heatmap_filename)
                            
                            # Save as PNG image (not JSON)
                            import cv2
                            # Load original image for overlay
                            original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                            
                            # Create heatmap overlay
                            heatmap_overlay = self.gradcam.overlay_heatmap(
                                original_img,
                                heatmap,
                                alpha=0.4
                            )
                            
                            # Save PNG (heatmap_path already has .png extension)
                            cv2.imwrite(heatmap_path, heatmap_overlay)
                            
                            # Store relative path with forward slashes for web
                            relative_path = f"/uploads/heatmaps/{heatmap_filename}"
                            result.heatmaps[detection.disease_name] = relative_path
                    
                    except Exception as e:
                        logging.warning(f"  Failed to generate heatmap for {detection.disease_name}: {e}")
            
            # Step 5: Triage classification (optional)
            if self.config.enable_triage:
                result.triage_level = self.triage_classifier.classify(detections)
                
                # Get priority score
                if len(detections) > 0:
                    max_priority = 0
                    for detection in detections:
                        priority, _ = self.triage_classifier.get_priority_score(detection)
                        max_priority = max(max_priority, priority)
                    result.triage_priority_score = max_priority
                
                logging.info(f"  Triage: {result.triage_level.upper()} (priority: {result.triage_priority_score})")
            
            # Step 6: Create annotated image with bounding boxes
            if len(detections) > 0:
                try:
                    logging.info("  Creating annotated image with bounding boxes...")
                    from utils.visualization import save_annotated_image
                    import cv2
                    
                    # Load original image
                    original_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                    if original_image is None:
                        raise ValueError(f"Failed to load image: {image_path}")
                    
                    logging.info(f"    Loaded original image: {original_image.shape}")
                    
                    # Create annotated image directory
                    annotated_dir = Path(self.config.heatmap_dir).parent / 'annotated'
                    annotated_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Save annotated image
                    annotated_filename = f"{image_id}_annotated.png"
                    annotated_path = annotated_dir / annotated_filename
                    
                    logging.info(f"    Saving to: {annotated_path}")
                    
                    save_annotated_image(
                        original_image,
                        detections,
                        str(annotated_path),
                        thickness=2,
                        font_scale=0.6
                    )
                    
                    # Store relative path for API response
                    result.annotated_image_path = f"/uploads/annotated/{annotated_filename}"
                    logging.info(f"  Annotated image saved: {annotated_path}")
                    
                except Exception as e:
                    logging.error(f"  Failed to create annotated image: {e}")
                    import traceback
                    logging.error(traceback.format_exc())
            
            # Step 7: Compute backward compatibility fields
            if len(detections) > 0:
                # Find detection with highest confidence
                max_detection = max(detections, key=lambda d: d.confidence)
                result.max_confidence = max_detection.confidence
                result.primary_disease = max_detection.disease_name
            
            # Total time
            result.total_time_ms = (time.time() - start_time) * 1000
            
            logging.info(f"✓ Prediction complete: {result.total_time_ms:.1f}ms total")
            logging.info(f"  Findings: {len(detections)} detections")
            logging.info(f"  Triage: {result.triage_level}")
            
            return result
            
        except Exception as e:
            logging.error(f"Prediction failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def predict_batch(
        self,
        image_paths: List[str],
        patient_metadata_list: Optional[List[Dict]] = None
    ) -> List[PredictionResult]:
        """
        Batch prediction for multiple images
        
        Args:
            image_paths: List of image file paths
            patient_metadata_list: Optional list of patient metadata dicts
            
        Returns:
            List of PredictionResult objects
        """
        results = []
        
        logging.info(f"Starting batch prediction for {len(image_paths)} images")
        
        for i, image_path in enumerate(image_paths):
            try:
                # Get metadata for this image
                metadata = None
                if patient_metadata_list and i < len(patient_metadata_list):
                    metadata = patient_metadata_list[i]
                
                # Predict
                result = self.predict_complete(image_path, metadata)
                results.append(result)
                
            except Exception as e:
                logging.error(f"Failed to process {image_path}: {str(e)}")
                # Create error result
                error_result = PredictionResult(
                    image_id=Path(image_path).stem,
                    detections=[],
                    triage_level="error"
                )
                results.append(error_result)
        
        logging.info(f"✓ Batch prediction complete: {len(results)}/{len(image_paths)} successful")
        
        return results
    
    def get_pipeline_info(self) -> Dict:
        """
        Get pipeline configuration and status information
        
        Returns:
            Dictionary with pipeline information
        """
        info = {
            'model_type': self.config.model.model_type,
            'model_path': self.config.model.model_path,
            'device': self.config.model.device,
            'input_size': self.config.preprocessing.target_size,
            'confidence_threshold': self.config.postprocessing.confidence_threshold,
            'nms_threshold': self.config.postprocessing.nms_threshold,
            'enable_gradcam': self.config.enable_gradcam,
            'enable_triage': self.config.enable_triage,
            'model_switching_enabled': self.use_switcher,
            'is_mock_mode': self.detector.is_mock if hasattr(self.detector, 'is_mock') else False
        }
        
        # Add switcher info if enabled
        if self.use_switcher and self.model_switcher:
            info['active_model'] = self.model_switcher.get_active_model_type()
            info['available_models'] = list(self.model_switcher.models.keys())
        
        return info
    
    def switch_to_yolo26(self) -> bool:
        """
        Switch to YOLO26 model
        
        Returns:
            True if switch successful, False otherwise
        """
        if not self.use_switcher:
            logging.warning("Model switching not enabled")
            return False
        
        try:
            logging.info("Switching to YOLO26...")
            success = self.model_switcher.switch_to('yolo26')
            
            if success:
                self.detector = self.model_switcher.get_active_model()
                logging.info("✓ Switched to YOLO26")
            
            return success
            
        except Exception as e:
            logging.error(f"Failed to switch to YOLO26: {str(e)}")
            return False
    
    def switch_to_yolov8(self) -> bool:
        """
        Switch to YOLOv8 model
        
        Returns:
            True if switch successful, False otherwise
        """
        if not self.use_switcher:
            logging.warning("Model switching not enabled")
            return False
        
        try:
            logging.info("Switching to YOLOv8...")
            success = self.model_switcher.switch_to('yolov8')
            
            if success:
                self.detector = self.model_switcher.get_active_model()
                logging.info("✓ Switched to YOLOv8")
            
            return success
            
        except Exception as e:
            logging.error(f"Failed to switch to YOLOv8: {str(e)}")
            return False
    
    def switch_model(self, model_type: str) -> bool:
        """
        Switch to a specific model type
        
        Args:
            model_type: Model type identifier
            
        Returns:
            True if switch successful, False otherwise
        """
        if not self.use_switcher:
            logging.warning("Model switching not enabled")
            return False
        
        try:
            logging.info(f"Switching to model: {model_type}")
            success = self.model_switcher.switch_to(model_type)
            
            if success:
                self.detector = self.model_switcher.get_active_model()
                logging.info(f"✓ Switched to {model_type}")
            
            return success
            
        except Exception as e:
            logging.error(f"Failed to switch to {model_type}: {str(e)}")
            return False


# ============================================================================
# Utility Functions
# ============================================================================

def create_default_pipeline(model_path: Optional[str] = None, device: str = 'cpu') -> LungPredictionPipeline:
    """
    Create pipeline with default configuration
    
    Args:
        model_path: Path to model weights (defaults to YOLO26 Phase 1 model)
        device: 'cuda' or 'cpu'
        
    Returns:
        Initialized LungPredictionPipeline
    """
    # Load config from YAML file
    import yaml
    config_path = Path(__file__).parent.parent / 'config' / 'lung_detection_config.yaml'
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        # Create config from YAML
        config = PipelineConfig()
        
        # Model config
        if 'model' in yaml_config:
            m = yaml_config['model']
            config.model.model_type = m.get('type', 'yolo26')
            config.model.model_path = model_path or m.get('path')
            config.model.device = device
            config.model.confidence_threshold = m.get('confidence_threshold', 0.01)  # Lower threshold
            config.model.iou_threshold = m.get('iou_threshold', 0.45)
            config.model.nms_free = m.get('nms_free', True)
            config.model.enable_model_switching = True
        
        # Preprocessing config
        if 'preprocessing' in yaml_config:
            p = yaml_config['preprocessing']
            config.preprocessing.target_size = tuple(p.get('target_size', [512, 512]))
            config.preprocessing.apply_clahe = p.get('apply_clahe', False)
            config.preprocessing.clahe_clip_limit = p.get('clahe_clip_limit', 2.0)
            config.preprocessing.clahe_tile_size = tuple(p.get('clahe_tile_size', [8, 8]))
            config.preprocessing.normalize = p.get('normalize', False)
            config.preprocessing.normalize_mean = p.get('normalize_mean', 0.485)
            config.preprocessing.normalize_std = p.get('normalize_std', 0.229)
            config.preprocessing.lung_segmentation = p.get('lung_segmentation', False)
        
        # Postprocessing config
        if 'postprocessing' in yaml_config:
            pp = yaml_config['postprocessing']
            config.postprocessing.confidence_threshold = pp.get('confidence_threshold', 0.1)
            config.postprocessing.nms_threshold = pp.get('nms_threshold', 0.5)
            config.postprocessing.max_detections = pp.get('max_detections', 50)
        
        # Grad-CAM config
        if 'gradcam' in yaml_config:
            config.enable_gradcam = yaml_config['gradcam'].get('enabled', True)
        
        # Triage config
        if 'triage' in yaml_config:
            config.enable_triage = yaml_config['triage'].get('enabled', True)
    else:
        # Fallback to hardcoded defaults
        config = PipelineConfig()
        
        if model_path is None:
            model_path = 'models/yolo26-phase1-v1.0/training/weights/best.pt'
        
        config.model.model_path = model_path
        config.model.model_type = 'yolo26'
        config.model.device = device
        config.model.nms_free = True
        config.model.enable_model_switching = True
    
    return LungPredictionPipeline(config)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Create pipeline
    pipeline = create_default_pipeline()
    
    # Get pipeline info
    info = pipeline.get_pipeline_info()
    print("Pipeline Info:")
    print(json.dumps(info, indent=2))
    
    # Example prediction (would need actual image file)
    # result = pipeline.predict_complete("path/to/xray.png")
    # print(result.to_json())
