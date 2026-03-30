"""
Configuration classes for YOLO26 training
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional, List


@dataclass
class TrainingConfig:
    """Configuration for YOLO26 training"""
    
    # Model configuration
    model_name: str = "yolo26n"
    input_size: Tuple[int, int] = (512, 512)
    num_classes: int = 14
    
    # Training hyperparameters
    batch_size: int = 16
    epochs: int = 100
    learning_rate: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    
    # ProgLoss configuration
    progloss_enabled: bool = True
    progloss_warmup_epochs: int = 3
    progloss_alpha: float = 0.25
    progloss_gamma: float = 2.0
    
    # STAL configuration
    stal_enabled: bool = True
    stal_topk: int = 10
    
    # Optimizer
    optimizer: str = "MuSGD"
    
    # Data augmentation
    augmentation: Dict[str, Any] = field(default_factory=lambda: {
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0
    })
    
    # Paths
    data_yaml: str = ""
    output_dir: str = "runs/train"
    checkpoint_dir: str = "checkpoints"
    
    # Colab specific
    save_period: int = 5  # Save checkpoint every N epochs
    patience: int = 50  # Early stopping patience
    device: str = "cuda"
    workers: int = 8


@dataclass
class DatasetConfig:
    """Configuration for dataset preparation"""
    
    # Dataset type
    dataset_type: str  # 'rsna' or 'chestx'
    
    # Paths
    data_root: str
    images_dir: str
    annotations_file: str  # For RSNA: CSV file, For ChestX: BBox_List_2017.csv
    output_dir: str
    
    # Split ratios
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # ChestX-ray14 specific
    use_pseudo_labels: bool = False
    pseudo_label_model: Optional[str] = None
    pseudo_label_confidence: float = 0.5
    
    # Class mapping
    class_names: List[str] = field(default_factory=lambda: [
        'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
        'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
        'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
        'Pleural_Thickening', 'Hernia'
    ])


@dataclass
class PerformanceMetrics:
    """Performance metrics for model evaluation"""
    
    # Detection metrics
    map_50: float  # mAP@0.5
    map_50_95: float  # mAP@0.5:0.95
    precision: float
    recall: float
    f1_score: float
    
    # Per-class metrics
    per_class_ap: Dict[str, float]
    
    # Speed metrics
    inference_time_ms: float
    fps: float
    
    # Model info
    model_name: str
    num_parameters: int
    model_size_mb: float
    
    # Dataset info
    num_images: int
    num_detections: int


@dataclass
class ModelArtifact:
    """Model artifact with metadata"""
    
    # Model info
    model_name: str
    version: str
    phase: str  # 'phase1' or 'phase2'
    
    # Paths
    pytorch_path: str
    onnx_path: Optional[str] = None
    tensorrt_path: Optional[str] = None
    
    # Training info
    training_config: TrainingConfig = None
    training_metrics: PerformanceMetrics = None
    training_duration_hours: float = 0.0
    
    # Dataset info
    dataset_type: str = ""
    num_training_images: int = 0
    num_validation_images: int = 0
    
    # Metadata
    created_at: str = ""
    trained_by: str = ""
    notes: str = ""
