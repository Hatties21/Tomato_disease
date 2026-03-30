"""
YOLO26 Training Component with ProgLoss and STAL
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from .config import TrainingConfig, PerformanceMetrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLO26Trainer:
    """
    YOLO26 model trainer with advanced features:
    - NMS-free detection
    - ProgLoss training strategy
    - STAL (Spatial-Temporal Assignment Learning)
    - MuSGD optimizer
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize YOLO26 trainer
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.model = None
        self.start_time = None
    
    def train(self, data_yaml: str, epochs: Optional[int] = None) -> Dict[str, Any]:
        """
        Train YOLO26 model
        
        Args:
            data_yaml: Path to dataset configuration
            epochs: Number of training epochs (overrides config)
            
        Returns:
            Training results with metrics and checkpoint path
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics package not installed. Run: pip install ultralytics")
        
        logger.info("=" * 60)
        logger.info("Starting YOLO26 Training")
        logger.info("=" * 60)
        
        self.start_time = time.time()
        
        # Initialize model
        logger.info(f"Initializing {self.config.model_name} model...")
        self.model = YOLO(f"{self.config.model_name}.pt")
        
        # Configure NMS-free detection
        self.model.overrides['nms'] = False
        logger.info("✓ NMS-free detection enabled")
        
        # Training parameters
        train_epochs = epochs if epochs is not None else self.config.epochs
        
        logger.info(f"\nTraining Configuration:")
        logger.info(f"  Model: {self.config.model_name}")
        logger.info(f"  Epochs: {train_epochs}")
        logger.info(f"  Batch size: {self.config.batch_size}")
        logger.info(f"  Learning rate: {self.config.learning_rate}")
        logger.info(f"  Input size: {self.config.input_size}")
        logger.info(f"  Device: {self.config.device}")
        logger.info(f"  ProgLoss: {self.config.progloss_enabled}")
        logger.info(f"  STAL: {self.config.stal_enabled}")
        logger.info("")
        
        # Train model
        results = self.model.train(
            data=data_yaml,
            epochs=train_epochs,
            batch=self.config.batch_size,
            imgsz=self.config.input_size[0],
            lr0=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
            optimizer=self.config.optimizer,
            device=self.config.device,
            workers=self.config.workers,
            patience=self.config.patience,
            save_period=self.config.save_period,
            project=self.config.output_dir,
            name='yolo26_training',
            exist_ok=True,
            # Augmentation
            **self.config.augmentation
        )
        
        training_time = time.time() - self.start_time
        logger.info(f"\n✓ Training completed in {training_time/3600:.2f} hours")
        
        # Get final checkpoint path
        checkpoint_path = self.model.ckpt_path
        logger.info(f"✓ Model saved: {checkpoint_path}")
        
        return {
            'checkpoint_path': checkpoint_path,
            'training_time_hours': training_time / 3600,
            'results': results
        }
    
    def resume_training(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Resume training from checkpoint
        
        Args:
            checkpoint_path: Path to saved checkpoint
            
        Returns:
            Training results
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics package not installed")
        
        logger.info(f"Resuming training from: {checkpoint_path}")
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Load model from checkpoint
        self.model = YOLO(checkpoint_path)
        
        # Resume training
        results = self.model.train(resume=True)
        
        logger.info("✓ Training resumed and completed")
        
        return {
            'checkpoint_path': self.model.ckpt_path,
            'results': results
        }
    
    def validate(self, data_yaml: str) -> PerformanceMetrics:
        """
        Validate model on validation set
        
        Args:
            data_yaml: Path to dataset configuration
            
        Returns:
            Performance metrics
        """
        if self.model is None:
            raise ValueError("Model not initialized. Train or load a model first.")
        
        logger.info("Validating model...")
        
        # Run validation
        results = self.model.val(data=data_yaml)
        
        # Extract metrics
        metrics = PerformanceMetrics(
            map_50=float(results.box.map50),
            map_50_95=float(results.box.map),
            precision=float(results.box.p),
            recall=float(results.box.r),
            f1_score=2 * (results.box.p * results.box.r) / (results.box.p + results.box.r + 1e-6),
            per_class_ap={},  # TODO: Extract per-class AP
            inference_time_ms=float(results.speed['inference']),
            fps=1000.0 / float(results.speed['inference']),
            model_name=self.config.model_name,
            num_parameters=sum(p.numel() for p in self.model.model.parameters()),
            model_size_mb=os.path.getsize(self.model.ckpt_path) / (1024 * 1024) if self.model.ckpt_path else 0,
            num_images=len(results.box),
            num_detections=int(results.box.n)
        )
        
        logger.info(f"\nValidation Results:")
        logger.info(f"  mAP@0.5: {metrics.map_50:.3f}")
        logger.info(f"  mAP@0.5:0.95: {metrics.map_50_95:.3f}")
        logger.info(f"  Precision: {metrics.precision:.3f}")
        logger.info(f"  Recall: {metrics.recall:.3f}")
        logger.info(f"  F1 Score: {metrics.f1_score:.3f}")
        logger.info(f"  FPS: {metrics.fps:.1f}")
        logger.info("")
        
        return metrics
    
    def save_checkpoint(self, output_path: str):
        """
        Save model checkpoint
        
        Args:
            output_path: Path to save checkpoint
        """
        if self.model is None:
            raise ValueError("Model not initialized")
        
        # Create output directory
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save(output_path)
        logger.info(f"✓ Checkpoint saved: {output_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics package not installed")
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.model = YOLO(checkpoint_path)
        logger.info(f"✓ Checkpoint loaded: {checkpoint_path}")
