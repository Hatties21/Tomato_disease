"""
Model Switcher

This module provides model switching functionality to dynamically switch
between YOLOv8 and YOLO26 models at runtime.

Key Features:
- Dynamic model loading by type
- Model switching without pipeline restart
- Fallback mechanism on errors
- State tracking
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict
from dataclasses import dataclass
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import logging
from exceptions import MLServiceException
from components.lung_detection_model import LungDetectionModel


# ============================================================================
# Model Configuration
# ============================================================================

@dataclass
class ModelInfo:
    """Model information"""
    model_type: str
    model_path: str
    nms_free: bool = False
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'model_type': self.model_type,
            'model_path': self.model_path,
            'nms_free': self.nms_free,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold
        }


# ============================================================================
# Model Switcher Class
# ============================================================================

class ModelSwitcher:
    """
    Model switcher for dynamic model loading and switching
    
    Manages multiple model configurations and allows switching between
    YOLOv8 and YOLO26 models at runtime.
    """
    
    def __init__(
        self,
        device: str = 'cpu',
        fallback_enabled: bool = True
    ):
        """
        Initialize model switcher
        
        Args:
            device: 'cuda' or 'cpu'
            fallback_enabled: Enable fallback to YOLOv8 on YOLO26 errors
        """
        self.device = device
        self.fallback_enabled = fallback_enabled
        
        # Model registry
        self.models: Dict[str, ModelInfo] = {}
        
        # Active model
        self.active_model: Optional[LungDetectionModel] = None
        self.active_model_type: Optional[str] = None
        
        # Register default models
        self._register_default_models()
        
        logging.info("ModelSwitcher initialized")
        logging.info(f"  Device: {device}")
        logging.info(f"  Fallback enabled: {fallback_enabled}")
        logging.info(f"  Registered models: {list(self.models.keys())}")
    
    def _register_default_models(self):
        """Register default model configurations"""
        # Get project root (parent of ml_service)
        project_root = Path(__file__).parent.parent.parent
        
        # YOLOv8 model
        yolov8_path = project_root / 'models' / 'lung_detection_yolov8.pt'
        if yolov8_path.exists():
            self.register_model(
                model_type='yolov8',
                model_path=str(yolov8_path),
                nms_free=False
            )
        
        # YOLO26 Phase 1 model
        yolo26_phase1_path = project_root / 'models' / 'yolo26-phase1-v1.0' / 'training' / 'weights' / 'best.pt'
        if yolo26_phase1_path.exists():
            self.register_model(
                model_type='yolo26',
                model_path=str(yolo26_phase1_path),
                nms_free=True
            )
        
        # YOLO26 Phase 2 model (if available)
        yolo26_phase2_path = project_root / 'models' / 'yolo26-phase2-v1.0' / 'training' / 'weights' / 'best.pt'
        if yolo26_phase2_path.exists():
            self.register_model(
                model_type='yolo26-phase2',
                model_path=str(yolo26_phase2_path),
                nms_free=True
            )
    
    def register_model(
        self,
        model_type: str,
        model_path: str,
        nms_free: bool = False,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ):
        """
        Register a model configuration
        
        Args:
            model_type: Unique identifier for this model
            model_path: Path to model weights
            nms_free: Enable NMS-free detection
            confidence_threshold: Confidence threshold
            iou_threshold: IoU threshold
        """
        model_info = ModelInfo(
            model_type=model_type,
            model_path=model_path,
            nms_free=nms_free,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold
        )
        
        self.models[model_type] = model_info
        logging.info(f"Registered model: {model_type} -> {model_path}")
    
    def load_model(self, model_type: str) -> LungDetectionModel:
        """
        Load a model by type
        
        Args:
            model_type: Model type identifier
            
        Returns:
            Loaded LungDetectionModel instance
            
        Raises:
            MLServiceException: If model loading fails
        """
        try:
            if model_type not in self.models:
                raise ValueError(f"Model type '{model_type}' not registered")
            
            model_info = self.models[model_type]
            
            logging.info(f"Loading model: {model_type}")
            
            # Determine base model type (yolov8 or yolo26)
            base_type = 'yolo26' if 'yolo26' in model_type else 'yolov8'
            
            # Create model instance
            model = LungDetectionModel(
                model_path=model_info.model_path,
                model_type=base_type,
                device=self.device,
                confidence_threshold=model_info.confidence_threshold,
                iou_threshold=model_info.iou_threshold,
                nms_free=model_info.nms_free
            )
            
            logging.info(f"✓ Model loaded: {model_type}")
            
            return model
            
        except Exception as e:
            logging.error(f"Failed to load model '{model_type}': {str(e)}")
            raise MLServiceException(e, sys)
    
    def switch_to(self, model_type: str) -> bool:
        """
        Switch to a different model
        
        Args:
            model_type: Model type to switch to
            
        Returns:
            True if switch successful, False otherwise
        """
        try:
            logging.info(f"Switching to model: {model_type}")
            
            # Load new model
            new_model = self.load_model(model_type)
            
            # Update active model
            self.active_model = new_model
            self.active_model_type = model_type
            
            logging.info(f"✓ Switched to model: {model_type}")
            
            return True
            
        except Exception as e:
            logging.error(f"Model switch failed: {str(e)}")
            
            # Try fallback if enabled
            if self.fallback_enabled and model_type != 'yolov8':
                logging.warning("Attempting fallback to YOLOv8...")
                return self._fallback_to_yolov8()
            
            return False
    
    def _fallback_to_yolov8(self) -> bool:
        """
        Fallback to YOLOv8 model
        
        Returns:
            True if fallback successful, False otherwise
        """
        try:
            if 'yolov8' not in self.models:
                logging.error("YOLOv8 model not registered for fallback")
                return False
            
            logging.info("Falling back to YOLOv8...")
            
            # Load YOLOv8 model
            yolov8_model = self.load_model('yolov8')
            
            # Update active model
            self.active_model = yolov8_model
            self.active_model_type = 'yolov8'
            
            logging.info("✓ Fallback to YOLOv8 successful")
            
            return True
            
        except Exception as e:
            logging.error(f"Fallback failed: {str(e)}")
            return False
    
    def get_active_model(self) -> Optional[LungDetectionModel]:
        """
        Get currently active model
        
        Returns:
            Active LungDetectionModel instance or None
        """
        return self.active_model
    
    def get_active_model_type(self) -> Optional[str]:
        """
        Get currently active model type
        
        Returns:
            Active model type identifier or None
        """
        return self.active_model_type
    
    def get_registered_models(self) -> Dict[str, Dict]:
        """
        Get all registered models
        
        Returns:
            Dictionary of model type -> model info
        """
        return {
            model_type: model_info.to_dict()
            for model_type, model_info in self.models.items()
        }
    
    def get_state(self) -> Dict:
        """
        Get current switcher state
        
        Returns:
            Dictionary with state information
        """
        return {
            'device': self.device,
            'fallback_enabled': self.fallback_enabled,
            'active_model_type': self.active_model_type,
            'registered_models': list(self.models.keys()),
            'model_loaded': self.active_model is not None
        }


# ============================================================================
# Example Usage
# ============================================================================

def main():
    """Test model switcher"""
    try:
        print("Testing Model Switcher")
        print("=" * 80)
        
        # Initialize switcher
        switcher = ModelSwitcher(device='cpu', fallback_enabled=True)
        
        print("\n✓ ModelSwitcher initialized")
        
        # Get state
        state = switcher.get_state()
        print("\nSwitcher State:")
        for key, value in state.items():
            print(f"  {key}: {value}")
        
        # Get registered models
        models = switcher.get_registered_models()
        print("\nRegistered Models:")
        for model_type, info in models.items():
            print(f"\n  {model_type}:")
            for key, value in info.items():
                print(f"    {key}: {value}")
        
        # Try switching to YOLO26
        if 'yolo26' in models:
            print("\nSwitching to YOLO26...")
            success = switcher.switch_to('yolo26')
            
            if success:
                print("✓ Switch successful")
                print(f"  Active model: {switcher.get_active_model_type()}")
            else:
                print("✗ Switch failed")
        
        print("\n" + "=" * 80)
        print("✓ Model switcher test complete!")
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
