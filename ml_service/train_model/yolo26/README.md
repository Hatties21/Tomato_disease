# YOLO26 Training Package

Package này chứa các components để training YOLO26 models cho X-ray lung detection.

## Components

### 1. DatasetPreparation
Chuẩn bị và validate datasets (RSNA, ChestX-ray14) sang YOLO format.

```python
from ml_service.train_model.yolo26 import DatasetPreparation
from ml_service.train_model.yolo26.config import DatasetConfig

# Configure dataset
config = DatasetConfig(
    dataset_type='rsna',
    data_root='data/rsna',
    images_dir='data/rsna/images',
    annotations_file='data/rsna/annotations.csv',
    output_dir='data/yolo_lung_dataset'
)

# Prepare dataset
dataset_prep = DatasetPreparation(config)
stats = dataset_prep.validate_dataset()
data_yaml = dataset_prep.prepare_yolo_format('data/yolo_lung_dataset')

print(f"Dataset ready: {data_yaml}")
print(f"Statistics: {stats}")
```

### 2. YOLO26Trainer
Training YOLO26 models với ProgLoss và STAL.

```python
from ml_service.train_model.yolo26 import YOLO26Trainer, TrainingConfig

# Configure training
config = TrainingConfig(
    model_name='yolo11n',  # YOLO26 equivalent
    epochs=100,
    batch_size=16,
    input_size=(512, 512),
    device='cuda',
    progloss_enabled=True,
    stal_enabled=True
)

# Train model
trainer = YOLO26Trainer(config)
results = trainer.train(data_yaml='data/yolo_lung_dataset/data.yaml')

print(f"Training complete: {results['checkpoint_path']}")
print(f"Training time: {results['training_time_hours']:.2f} hours")

# Validate
metrics = trainer.validate(data_yaml='data/yolo_lung_dataset/data.yaml')
print(f"mAP@0.5:0.95: {metrics.map_50_95:.3f}")
```

### 3. ModelExporter
Export models sang multiple formats.

```python
from ml_service.train_model.yolo26 import ModelExporter

# Export model
exporter = ModelExporter('models/yolo26_phase1.pt')

# Export all formats
results = exporter.export_all(
    output_dir='models/yolo26-phase1-v1.0',
    input_size=(512, 512)
)

print("Export results:")
for format_name, result in results.items():
    if result.get('path'):
        print(f"  {format_name}: {result['size_mb']:.2f} MB")
```

### 4. PseudoLabeler
Generate pseudo labels cho unlabeled images.

```python
from ml_service.train_model.yolo26 import PseudoLabeler

# Initialize with pretrained model
labeler = PseudoLabeler(
    model_path='models/yolo26_phase1.pt',
    confidence_threshold=0.5
)

# Generate labels
stats = labeler.generate_labels_from_directory(
    images_dir='data/chestx/images',
    output_dir='data/chestx/pseudo_labels'
)

print(f"Generated {stats['total_labels']} labels for {stats['images_with_labels']} images")
```

## Training Workflows

### Phase 1: RSNA Dataset (6K images)

```python
# 1. Prepare dataset
dataset_config = DatasetConfig(
    dataset_type='rsna',
    data_root='data/rsna',
    images_dir='data/rsna/images',
    annotations_file='data/rsna/annotations.csv',
    output_dir='data/yolo_lung_dataset'
)

dataset_prep = DatasetPreparation(dataset_config)
data_yaml = dataset_prep.prepare_yolo_format('data/yolo_lung_dataset')

# 2. Train model
training_config = TrainingConfig(
    model_name='yolo11n',
    epochs=100,
    batch_size=16,
    device='cuda'
)

trainer = YOLO26Trainer(training_config)
results = trainer.train(data_yaml=data_yaml)

# 3. Validate
metrics = trainer.validate(data_yaml=data_yaml)
print(f"Phase 1 mAP@0.5:0.95: {metrics.map_50_95:.3f}")

# 4. Export
exporter = ModelExporter(results['checkpoint_path'])
exporter.export_all('models/yolo26-phase1-v1.0')
```

### Phase 2: ChestX-ray14 Dataset (112K images)

```python
# 1. Generate pseudo labels
labeler = PseudoLabeler(
    model_path='models/yolo26-phase1-v1.0/best.pt',
    confidence_threshold=0.5
)

labeler.generate_labels_from_directory(
    images_dir='data/chestx/images',
    output_dir='data/chestx/pseudo_labels'
)

# 2. Prepare dataset (combine real + pseudo labels)
dataset_config = DatasetConfig(
    dataset_type='chestx',
    data_root='data/chestx',
    images_dir='data/chestx/images',
    annotations_file='data/chestx/BBox_List_2017.csv',
    output_dir='data/chestx_yolo_dataset',
    use_pseudo_labels=True,
    pseudo_label_model='models/yolo26-phase1-v1.0/best.pt'
)

dataset_prep = DatasetPreparation(dataset_config)
data_yaml = dataset_prep.prepare_yolo_format('data/chestx_yolo_dataset')

# 3. Fine-tune from Phase 1
training_config = TrainingConfig(
    model_name='models/yolo26-phase1-v1.0/best.pt',  # Start from Phase 1
    epochs=50,  # Fewer epochs for fine-tuning
    batch_size=16,
    learning_rate=0.001,  # Lower LR for fine-tuning
    device='cuda'
)

trainer = YOLO26Trainer(training_config)
results = trainer.train(data_yaml=data_yaml)

# 4. Validate
metrics = trainer.validate(data_yaml=data_yaml)
print(f"Phase 2 mAP@0.5:0.95: {metrics.map_50_95:.3f}")

# 5. Export
exporter = ModelExporter(results['checkpoint_path'])
exporter.export_all('models/yolo26-phase2-v1.0')
```

## Configuration

### TrainingConfig

```python
@dataclass
class TrainingConfig:
    # Model
    model_name: str = "yolo11n"  # YOLO26 equivalent
    input_size: Tuple[int, int] = (512, 512)
    num_classes: int = 14
    
    # Training
    batch_size: int = 16
    epochs: int = 100
    learning_rate: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    
    # YOLO26 features
    progloss_enabled: bool = True
    progloss_warmup_epochs: int = 3
    stal_enabled: bool = True
    stal_topk: int = 10
    
    # Optimizer
    optimizer: str = "MuSGD"
    
    # Paths
    output_dir: str = "runs/train"
    checkpoint_dir: str = "checkpoints"
    
    # Colab
    save_period: int = 5
    patience: int = 50
    device: str = "cuda"
    workers: int = 8
```

### DatasetConfig

```python
@dataclass
class DatasetConfig:
    dataset_type: str  # 'rsna' or 'chestx'
    data_root: str
    images_dir: str
    annotations_file: str
    output_dir: str
    
    # Splits
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # ChestX-ray14 specific
    use_pseudo_labels: bool = False
    pseudo_label_model: Optional[str] = None
    pseudo_label_confidence: float = 0.5
    
    # Classes
    class_names: List[str] = [
        'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
        'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
        'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
        'Pleural_Thickening', 'Hernia'
    ]
```

## Google Colab Training

Xem hướng dẫn chi tiết: [YOLO26_COLAB_TRAINING_GUIDE.md](../../../docs/YOLO26_COLAB_TRAINING_GUIDE.md)

**Quick Start:**

1. Upload dataset lên Google Drive
2. Tạo Colab notebook
3. Mount Drive và install dependencies
4. Copy training code từ guide
5. Start training (~2.5-3 hours)
6. Download trained models

## Requirements

```
ultralytics>=8.3.0
torch>=2.0.0
torchvision>=0.15.0
onnx>=1.14.0
onnxruntime>=1.15.0
tensorrt>=8.6.0  # Optional, for TensorRT export
pandas>=2.0.0
pyyaml>=6.0
```

## Performance Targets

### Phase 1 (RSNA 6K images)
- mAP@0.5:0.95: >= 30% (baseline: 24%)
- Training time: ~2.5-3 hours (Colab T4)
- Inference speed: >= 100 FPS

### Phase 2 (ChestX-ray14 112K images)
- mAP@0.5:0.95: >= 40-50%
- Training time: ~3.5-4 hours (Colab T4/A100)
- Inference speed: >= 100 FPS

## Troubleshooting

### GPU Out of Memory
```python
# Reduce batch size
config.batch_size = 8  # Instead of 16
```

### Training Too Slow
```python
# Reduce image size
config.input_size = (416, 416)  # Instead of (512, 512)

# Reduce epochs
config.epochs = 50  # Instead of 100
```

### Colab Disconnect
```python
# Resume from checkpoint
trainer = YOLO26Trainer(config)
results = trainer.resume_training('checkpoints/last.pt')
```

## Next Steps

1. Train Phase 1 model trên Colab
2. Validate performance (target: mAP >= 30%)
3. Generate pseudo labels cho ChestX-ray14
4. Train Phase 2 model (target: mAP >= 40%)
5. Export models to production formats
6. Integrate vào inference pipeline

## Support

- Documentation: `docs/YOLO26_COLAB_TRAINING_GUIDE.md`
- Issues: Check training logs trong output_dir
- GPU: Verify `torch.cuda.is_available()`
