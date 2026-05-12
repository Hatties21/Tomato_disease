# Tomato Disease Detection System

Hệ thống phát hiện và chẩn đoán 10 loại bệnh trên lá cây cà chua sử dụng Deep Learning (CNN).

## Tổng quan

Hệ thống này sử dụng mô hình CNN (DenseNet121 hoặc EfficientNet-B0) với Transfer Learning để phân loại 10 loại bệnh cà chua từ ảnh lá. Hệ thống cung cấp:

- **Phân loại bệnh**: Xác định loại bệnh với độ tin cậy cao (≥90%)
- **Top-3 dự đoán**: Hiển thị 3 khả năng bệnh cao nhất
- **Grad-CAM Heatmaps**: Trực quan hóa vùng lá bị ảnh hưởng
- **Khuyến nghị điều trị**: Cung cấp hướng dẫn xử lý và phòng ngừa

## 10 Loại Bệnh

1. **Bacterial Spot** (Đốm vi khuẩn)
2. **Early Blight** (Bệnh héo sớm)
3. **Late Blight** (Bệnh héo muộn)
4. **Leaf Mold** (Nấm lá)
5. **Septoria Leaf Spot** (Đốm lá Septoria)
6. **Spider Mites** (Nhện đỏ)
7. **Target Spot** (Đốm mục tiêu)
8. **Yellow Leaf Curl Virus** (Virus xoăn lá vàng)
9. **Mosaic Virus** (Virus khảm lá)
10. **Healthy** (Khỏe mạnh)

## Cấu trúc thư mục

```
tomato/
├── __init__.py                 # Module initialization
├── config.py                   # Configuration parameters
├── server.py                   # Flask API server
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── image_validator.py          # Image validation component
├── classifier.py               # CNN classifier component
├── gradcam_generator.py        # Grad-CAM heatmap generator
├── recommendation_engine.py    # Treatment recommendation engine
│
├── data/
│   ├── plantvillage/           # PlantVillage dataset
│   │   ├── train/              # Training set (70%)
│   │   ├── val/                # Validation set (15%)
│   │   └── test/               # Test set (15%)
│   └── recommendations.json    # Treatment recommendations data
│
├── models/
│   ├── best_model.pth          # Best trained model checkpoint
│   └── checkpoints/            # Training checkpoints
│
├── outputs/
│   ├── heatmaps/               # Generated Grad-CAM heatmaps
│   └── predictions/            # Prediction results
│
├── logs/
│   └── tomato_detection.log    # Application logs
│
└── scripts/
    ├── download_dataset.py     # Download PlantVillage dataset
    ├── train_model.py          # Train CNN classifier
    ├── evaluate_model.py       # Evaluate model performance
    └── test_api.py             # Test API endpoints
```

## Cài đặt

### 1. Cài đặt dependencies

```bash
cd ml_service/tomato
pip install -r requirements.txt
```

### 2. Download dataset

```bash
python scripts/download_dataset.py
```

Dataset sẽ được tải về và tổ chức vào thư mục `data/plantvillage/`.

### 3. Train model (tùy chọn)

Nếu bạn muốn train lại model:

```bash
python scripts/train_model.py
```

Model đã train sẵn có thể được tải về từ [link].

## Sử dụng

### Khởi động API Server

```bash
python server.py
```

Server sẽ chạy tại `http://0.0.0.0:7000`

### API Endpoints

#### 1. Health Check

```bash
GET /health
```

**Response:**
```json
{
  "status": "ok",
  "message": "Service is ready",
  "service": "Tomato Disease Detection",
  "num_classes": 10,
  "classes": ["Bacterial_Spot", "Early_Blight", ...]
}
```

#### 2. Classify Image

```bash
POST /api/classify
Content-Type: application/json

{
  "image_path": "/path/to/tomato_leaf.jpg"
}
```

**Response:**
```json
{
  "success": true,
  "disease_class": "Early_Blight",
  "disease_name_vi": "Bệnh héo sớm",
  "disease_name_en": "Early Blight",
  "confidence": 95.67,
  "top3_predictions": [
    {
      "class": "Early_Blight",
      "name_vi": "Bệnh héo sớm",
      "name_en": "Early Blight",
      "confidence": 95.67
    },
    {
      "class": "Late_Blight",
      "name_vi": "Bệnh héo muộn",
      "name_en": "Late Blight",
      "confidence": 3.21
    },
    {
      "class": "Healthy",
      "name_vi": "Khỏe mạnh",
      "name_en": "Healthy",
      "confidence": 0.89
    }
  ],
  "heatmap_path": "/path/to/heatmap.jpg",
  "heatmap_overlay_path": "/path/to/overlay.jpg",
  "recommendation": {
    "nameVi": "Bệnh héo sớm",
    "nameEn": "Early Blight",
    "symptoms": "Đốm nâu đen trên lá, thường bắt đầu từ lá già...",
    "cause": "Nấm Alternaria solani...",
    "treatment": "Loại bỏ lá bị nhiễm, phun thuốc fungicide...",
    "prevention": "Luân canh cây trồng, tưới nước vào buổi sáng..."
  }
}
```

### Test API

```bash
python scripts/test_api.py
```

## Components

### 1. Image Validator

Validates uploaded images:
- Format: JPG, JPEG, PNG only
- Size: Maximum 10 MB
- Dimensions: 224x224 to 4096x4096 pixels
- Corruption: Checks if image can be loaded

### 2. Classifier

CNN-based disease classification:
- Architecture: DenseNet121 or EfficientNet-B0
- Input: 224x224 RGB image
- Output: 10-class probabilities
- Preprocessing: ImageNet normalization

### 3. Grad-CAM Generator

Generates explainability heatmaps:
- Method: Gradient-weighted Class Activation Mapping
- Target layer: Last convolutional layer
- Output: Heatmap + overlay image
- Colormap: Jet (blue to red)

### 4. Recommendation Engine

Provides treatment recommendations:
- Data source: `data/recommendations.json`
- Fields: symptoms, cause, treatment, prevention
- Language: Vietnamese
- Lookup: By disease class

## Configuration

Edit `config.py` to customize:

```python
# Model architecture
MODEL_ARCHITECTURE = "densenet121"  # or "efficientnet_b0"

# Training parameters
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001

# Inference parameters
CONFIDENCE_THRESHOLD = 0.5
TOP_K = 3

# API parameters
API_HOST = "0.0.0.0"
API_PORT = 7000
```

## Performance Requirements

- **Inference time**: <8 seconds on CPU
- **Model accuracy**: ≥90% on test set
- **Image validation**: <100ms
- **Heatmap generation**: <2 seconds

## Dataset

**PlantVillage Dataset**
- Source: [PlantVillage on Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- Total images: ~18,160
- Classes: 10 (9 diseases + 1 healthy)
- Split: 70% train, 15% val, 15% test
- Image size: Variable (resized to 224x224)

## Model Training

### Training Process

1. **Data Preparation**
   - Download PlantVillage dataset
   - Split into train/val/test
   - Apply data augmentation

2. **Model Architecture**
   - Load pretrained DenseNet121 from ImageNet
   - Replace final layer for 10 classes
   - Freeze/unfreeze backbone layers

3. **Training**
   - Loss: Cross-entropy
   - Optimizer: Adam
   - Learning rate: 0.001 with step decay
   - Early stopping: patience=10

4. **Evaluation**
   - Metrics: Accuracy, Precision, Recall, F1-score
   - Confusion matrix
   - Per-class performance

### Training Command

```bash
python scripts/train_model.py \
  --architecture densenet121 \
  --batch-size 32 \
  --epochs 50 \
  --lr 0.001 \
  --device cuda
```

## Testing

### Unit Tests

```bash
pytest tests/unit/
```

### Integration Tests

```bash
pytest tests/integration/
```

### Property-Based Tests

```bash
pytest tests/properties/
```

## Troubleshooting

### Model not loading

```
Error: Failed to load model
```

**Solution**: Ensure `models/best_model.pth` exists. Train model or download pretrained weights.

### CUDA out of memory

```
RuntimeError: CUDA out of memory
```

**Solution**: Reduce batch size in `config.py` or use CPU:

```python
DEVICE = "cpu"
```

### Image validation failed

```
Error: Image validation failed - Invalid format
```

**Solution**: Ensure image is JPG, JPEG, or PNG format and <10 MB.

## References

- [PlantVillage Dataset](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- [DenseNet Paper](https://arxiv.org/abs/1608.06993)
- [Grad-CAM Paper](https://arxiv.org/abs/1610.02391)
- [Transfer Learning Guide](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

## License

MIT License

## Authors

ML Service Team - Nghiên cứu khoa học

## Changelog

### Version 1.0.0 (2026-05-08)
- Initial release
- 10-class tomato disease classification
- Grad-CAM explainability
- Treatment recommendations
- Flask API server
