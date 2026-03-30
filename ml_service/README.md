# ML Service - Disease Prediction Models

Service dự đoán bệnh lâm sàng đa năng sử dụng Machine Learning và Deep Learning.

## 🏥 Các Bệnh Được Hỗ Trợ

| STT | Bệnh | Loại Model | Chuyên khoa |
|-----|------|-----------|-------------|
| 1 | Tiểu đường (Diabetes) | Random Forest | Nội tiết |
| 2 | Tim mạch (Heart Disease) | Random Forest | Tim mạch |
| 3 | Bệnh gan (Liver Disease) | Random Forest | Tiêu hóa |
| 4 | Phổi (Lung - X-ray) | YOLOv8 + CNN | Hô hấp |
| 5 | Suy thận mãn (CKD) | Random Forest | Thận |
| 6 | Tăng huyết áp (Hypertension) | Random Forest | Tim mạch |
| 7 | Đột quỵ (Stroke) | Random Forest | Thần kinh |
| 8 | Thiếu máu (Anemia) | Random Forest | Huyết học |

## 🆕 X-ray Lung Detection - Advanced Features

Hệ thống phát hiện bệnh phổi từ X-quang với các tính năng nâng cao:

- **Object Detection**: Phát hiện 14 loại bệnh phổi với bounding boxes
- **Heatmap Visualization**: Grad-CAM heatmaps cho explainability
- **Triage Classification**: Phân loại mức độ ưu tiên (CRITICAL, URGENT, ROUTINE, NORMAL)
- **Multi-format Export**: Xuất kết quả dạng PNG, PDF, HL7 FHIR
- **Backward Compatible**: Tương thích với endpoint `/diagnose` hiện tại

### Supported Lung Diseases

1. Atelectasis (Xẹp phổi)
2. Cardiomegaly (Phì đại tim)
3. Consolidation (Đông đặc phổi)
4. Edema (Phù phổi)
5. Pleural Effusion (Tràn dịch màng phổi)
6. Emphysema (Khí phế thũng)
7. Fibrosis (Xơ phổi)
8. Infiltration (Thâm nhiễm)
9. Mass (Khối u)
10. Nodule (Nốt)
11. Pneumonia (Viêm phổi)
12. Pneumothorax (Tràn khí màng phổi)
13. Pleural Thickening (Dày màng phổi)
14. Tuberculosis (Lao phổi)

## 📦 Setup

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Cài đặt X-ray detection dependencies (Optional - for advanced lung detection)

```bash
# Windows
ml_service\install_xray_dependencies.bat

# Linux/Mac
pip install ultralytics torch torchvision opencv-python-headless
```

### 3. Train models (BẮT BUỘC - chỉ chạy 1 lần)

```bash
python train_all_models.py
```

Script này sẽ:
- Train tất cả models từ datasets trong `data/`
- Lưu trained models vào thư mục `models/`
- In ra performance metrics của từng model

**Lưu ý:** Quá trình train có thể mất 5-10 phút.

### 4. Train X-ray lung detection model (Optional)

```bash
cd ml_service
python train_model/train_lung_detection.py --epochs 50 --batch-size 16
```

### 5. Test prediction

```bash
python predict.py
```

Hoặc gửi JSON qua stdin:
```bash
echo '{"Age": 45, "Gender": 1, "Glucose": 140, "BMI": 28.5}' | python predict.py
```

## 🔧 Cấu trúc thư mục

```
ml_service/
├── config.py              # Cấu hình paths, hyperparameters
├── train_all_models.py    # Script train tất cả models
├── predict.py             # Prediction engine (CLI hoặc import)
├── preprocessing.py       # Data cleaning & preprocessing
├── models.py              # Model training utilities
├── app.py                 # Flask API server (optional)
├── requirements.txt       # Python dependencies
└── README.md             # File này

../models/                 # Trained models (tự động tạo)
├── diabetes_model.pkl
├── diabetes_scaler.pkl
├── heart_model.pkl
├── ...

../data/                   # Datasets gốc
├── diabetes.csv
├── heart.csv
├── ...
```

## 🚀 Sử dụng

### Option 1: CLI (Command Line)

```bash
# Tạo file JSON chứa thông tin bệnh nhân
echo '{
  "Age": 55,
  "Gender": 1,
  "Glucose": 160,
  "BMI": 32.5,
  "Cholesterol": 240,
  "RestingBP": 140
}' | python predict.py
```

### Option 2: Import as Module

```python
from predict import predict

payload = {
    'Age': 55,
    'Gender': 1,
    'Glucose': 160,
    'BMI': 32.5
}

result = predict(payload)
print(result['probabilities'])
# {'diabetes': 78.5, 'heart': 62.3, ...}
```

### Option 3: Flask API Server

```bash
python app.py
```

Gửi POST request:
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 55, "Gender": 1, "Glucose": 160}'
```

### Option 4: X-ray Lung Detection CLI

```bash
# Detect diseases in X-ray image
python xray_detect_cli.py path/to/xray.png

# With custom configuration
python xray_detect_cli.py path/to/xray.png --config config/lung_detection_config.yaml

# Export results
python xray_detect_cli.py path/to/xray.png --export-pdf --export-fhir
```

## 🔌 API Endpoints

### 1. Legacy Endpoint: `/diagnose` (POST)

Endpoint tương thích ngược với hệ thống cũ, bây giờ có thêm thông tin chi tiết về phổi.

**Request:**
```bash
curl -X POST http://localhost:5001/diagnose \
  -F "xray=@chest_xray.png" \
  -F "Age=55" \
  -F "Gender=1" \
  -F "Glucose=160"
```

**Response:**
```json
{
  "probabilities": {
    "diabetes": 78.5,
    "heart": 62.3,
    "lung": 85.2,
    "liver": 12.4
  },
  "lung_detailed": {
    "findings": [
      {
        "disease": "Pneumonia",
        "confidence": 0.85,
        "bbox": [120, 150, 300, 280],
        "severity": "moderate"
      }
    ],
    "triage_level": "urgent",
    "heatmap_url": "/uploads/heatmaps/12345_heatmap.png"
  }
}
```

### 2. New Endpoint: `/api/xray/detect` (POST)

Endpoint mới với đầy đủ tính năng phát hiện bệnh phổi nâng cao.

**Request:**
```bash
curl -X POST http://localhost:5001/api/xray/detect \
  -F "image=@chest_xray.png" \
  -F "patient_id=P12345" \
  -F "generate_heatmap=true" \
  -F "export_format=pdf"
```

**Response:**
```json
{
  "success": true,
  "patient_id": "P12345",
  "timestamp": "2026-01-29T10:30:00Z",
  "findings": [
    {
      "disease": "Pneumonia",
      "confidence": 0.85,
      "bbox": [120, 150, 300, 280],
      "severity": "moderate",
      "location": "right_lower_lobe"
    },
    {
      "disease": "Pleural Effusion",
      "confidence": 0.72,
      "bbox": [80, 200, 180, 350],
      "severity": "mild",
      "location": "left_costophrenic_angle"
    }
  ],
  "triage": {
    "level": "urgent",
    "priority_score": 70,
    "recommended_action": "Review within 4 hours"
  },
  "heatmaps": {
    "Pneumonia": "/uploads/heatmaps/P12345_pneumonia.png",
    "Pleural Effusion": "/uploads/heatmaps/P12345_effusion.png"
  },
  "exports": {
    "pdf": "/uploads/exports/P12345_report.pdf",
    "fhir": "/uploads/exports/P12345_fhir.json"
  },
  "performance": {
    "total_time_ms": 3245,
    "preprocessing_ms": 450,
    "inference_ms": 2100,
    "postprocessing_ms": 695
  }
}
```

### 3. Queue Status: `/queue/status` (GET)

Kiểm tra trạng thái hàng đợi xử lý.

**Request:**
```bash
curl http://localhost:5000/queue/status
```

**Response:**
```json
{
  "queue_size": 3,
  "processing": true,
  "current_request": "req_12345"
}
```

## ⚙️ Configuration

### Configuration File

Chỉnh sửa `ml_service/config/lung_detection_config.yaml`:

```yaml
# Model settings
model:
  type: yolov8
  path: models/lung_detection_yolov8.pt
  device: cuda  # or cpu
  confidence_threshold: 0.25

# Performance settings
performance:
  enable_cache: true
  cache_size: 100
  batch_size: 8
  num_workers: 4

# Triage rules
triage:
  enabled: true
  rules:
    Pneumothorax:
      priority: 100
      level: critical
```

### Environment Variables

```bash
# Device selection
export DEVICE=cuda  # or cpu

# Model path
export MODEL_PATH=models/lung_detection_yolov8.pt

# Log level
export LOG_LEVEL=INFO
```

## 🎯 Training Procedure

### 1. Prepare Dataset

```bash
# Download ChestX-ray14 dataset
cd scripts
python download_chestxray14.py

# Verify dataset
ls data/images_001/images_*/
```

### 2. Configure Training

Edit `ml_service/config/lung_detection_config.yaml`:

```yaml
training:
  epochs: 50
  batch_size: 16
  learning_rate: 0.001
  checkpoint_frequency: 5
```

### 3. Start Training

```bash
cd ml_service
python train_model/train_lung_detection.py
```

### 4. Monitor Training

```bash
# View logs
tail -f logs/training_$(date +%Y_%m_%d).log

# Check checkpoints
ls models/checkpoints/
```

### 5. Evaluate Model

```bash
python train_model/train_lung_detection.py --evaluate --checkpoint models/lung_detection_yolov8.pt
```

## 📊 Usage Examples

### Example 1: Simple Detection

```python
from pipelines.lung_prediction_pipeline import LungPredictionPipeline

# Initialize pipeline
pipeline = LungPredictionPipeline()

# Predict
result = pipeline.predict_complete('chest_xray.png')

print(f"Found {len(result.findings)} findings")
print(f"Triage level: {result.triage_level}")
```

### Example 2: Batch Processing

```python
from pipelines.lung_prediction_pipeline import LungPredictionPipeline

pipeline = LungPredictionPipeline()

# Process multiple images
image_paths = ['xray1.png', 'xray2.png', 'xray3.png']
results = pipeline.predict_batch(image_paths)

for result in results:
    print(f"Image: {result.image_path}")
    print(f"Findings: {len(result.findings)}")
```

### Example 3: Export Results

```python
from components.export_utils import ExportUtils

exporter = ExportUtils()

# Export as PDF
pdf_path = exporter.export_pdf(result, patient_id='P12345')

# Export as FHIR
fhir_path = exporter.export_fhir(result, patient_id='P12345')

print(f"PDF: {pdf_path}")
print(f"FHIR: {fhir_path}")
```

### Example 4: Performance Profiling

```python
from performance_profiler import profile_pipeline

# Profile pipeline
stats = profile_pipeline(pipeline, 'test_xray.png', iterations=10)

# Print recommendations
print_optimization_recommendations(stats)
```

## 📊 Thêm Bệnh Mới

### Bước 1: Chuẩn bị dataset

- Đặt file CSV vào thư mục `data/`
- Format: Mỗi hàng là 1 bệnh nhân, cột cuối là label (0/1)

### Bước 2: Cập nhật config.py

```python
# Thêm vào DATASET PATHS
NEW_DISEASE_CSV = DATA_DIR / 'new_disease.csv'

# Thêm vào TRAINED MODELS PATHS
NEW_DISEASE_MODEL = MODELS_DIR / 'new_disease_model.pkl'
NEW_DISEASE_SCALER = MODELS_DIR / 'new_disease_scaler.pkl'
NEW_DISEASE_FEATURES = MODELS_DIR / 'new_disease_features.pkl'

# Thêm vào DISEASE_INFO
DISEASE_INFO['new_disease'] = {
    'name_vi': 'Tên bệnh tiếng Việt',
    'name_en': 'Disease Name',
    'model_type': 'tabular',
    'priority': 2,
    'specialty': 'Chuyên khoa'
}
```

### Bước 3: Cập nhật preprocessing.py

Thêm xử lý đặc biệt cho dataset mới (nếu cần):

```python
def load_and_clean(path):
    df = pd.read_csv(path)
    
    # ... existing code ...
    
    elif 'new_disease_label' in df.columns:
        # Xử lý đặc biệt cho bệnh mới
        df = df.dropna(subset=['important_column'])
        df['label'] = df['new_disease_label'].map({...})
        return df
```

### Bước 4: Cập nhật train_all_models.py

Thêm vào hàm `main()`:

```python
# 9. New Disease
results['new_disease'] = train_disease_model(
    'New Disease Name',
    NEW_DISEASE_CSV,
    'label_column_name',
    NEW_DISEASE_MODEL,
    NEW_DISEASE_SCALER,
    NEW_DISEASE_FEATURES
)
```

### Bước 5: Cập nhật predict.py

Thêm logic prediction trong hàm `predict()`:

```python
# ========== NEW DISEASE ==========
if 'new_disease' in MODELS:
    try:
        keys = MODELS['new_disease']['features']
        input_data = {}
        for k in keys:
            input_data[k] = float(payload.get(k, np.nan))
        
        df = pd.DataFrame([input_data])
        X = MODELS['new_disease']['scaler'].transform(df)
        prob = MODELS['new_disease']['model'].predict_proba(X)[0][1] * 100
        results['new_disease'] = round(prob, 2)
        logger.info(f"New Disease prediction: {prob:.2f}%")
    except Exception as e:
        logger.error(f"New Disease prediction error: {str(e)}")
        results['new_disease'] = None
```

### Bước 6: Train lại tất cả models

```bash
python train_all_models.py
```

### Bước 7: Test

```bash
echo '{"feature1": 100, "feature2": 50, ...}' | python predict.py
```

## 🔍 Troubleshooting

### Lỗi: "No pretrained models found"

**Nguyên nhân:** Chưa chạy `train_all_models.py`

**Giải pháp:**
```bash
python train_all_models.py
```

### Lỗi: "Module not found"

**Nguyên nhân:** Thiếu dependencies

**Giải pháp:**
```bash
pip install -r requirements.txt
```

### Lỗi: "File not found: xxx.csv"

**Nguyên nhân:** Dataset không tồn tại

**Giải pháp:** Kiểm tra thư mục `data/` có đầy đủ datasets không.

### Performance chậm

**Nguyên nhân:** Train mỗi lần chạy (code cũ)

**Giải pháp:** Đã fix - models được load từ disk.

## 📝 Logs

Logs được lưu tại: `../logs/ml_service.log`

```bash
# Xem logs realtime
tail -f ../logs/ml_service.log
```

## 🧪 Testing

```bash
# Test từng model
python -c "from predict import predict; print(predict({'Age': 50, 'Gender': 1}))"

# Test với nhiều bệnh nhân
python test_predictions.py  # (tự tạo script này)
```

## 📚 Tài liệu tham khảo

- Scikit-learn: https://scikit-learn.org/
- TensorFlow: https://www.tensorflow.org/
- Pandas: https://pandas.pydata.org/

## ✅ Checklist Setup

- [ ] Đã cài đặt Python 3.8+
- [ ] Đã cài đặt dependencies (`pip install -r requirements.txt`)
- [ ] Đã có datasets trong `data/`
- [ ] Đã chạy `python train_all_models.py`
- [ ] Thư mục `models/` chứa các file `.pkl`
- [ ] Test prediction thành công
- [ ] (Optional) Đã cài đặt X-ray detection dependencies
- [ ] (Optional) Đã train lung detection model
- [ ] (Optional) Đã test X-ray detection endpoint

## 🧪 Testing

### Run All Tests

```bash
cd ml_service
pytest tests/ -v
```

### Run Property-Based Tests

```bash
# Run all property tests
pytest tests/properties/ -v

# Run specific property test
pytest tests/properties/test_preprocessing.py -v
```

### Run Integration Tests

```bash
pytest tests/integration/ -v
```

### Test Coverage

```bash
pytest --cov=. --cov-report=html tests/
```

## 📈 Performance Benchmarks

| Operation | GPU (RTX 3060) | CPU (i7-10700) |
|-----------|----------------|----------------|
| Preprocessing | 200-300 ms | 400-600 ms |
| YOLOv8 Inference | 1500-2000 ms | 8000-12000 ms |
| Postprocessing | 50-100 ms | 100-200 ms |
| Grad-CAM | 300-500 ms | 1000-1500 ms |
| **Total** | **2-3 seconds** | **10-14 seconds** |

## 📞 Hỗ trợ

Nếu gặp vấn đề, kiểm tra:
1. Logs tại `../logs/ml_service.log`
2. Dataset format có đúng không
3. Dependencies đã cài đầy đủ chưa
4. GPU drivers (nếu sử dụng CUDA)
5. Model files tồn tại trong `models/`

## 📚 Additional Documentation

- [API Documentation](../docs/API_DOCUMENTATION.md)
- [ML Models Documentation](../docs/ML_MODELS_DOCUMENTATION.md)
- [Lung Detection Deployment Guide](../docs/LUNG_DETECTION_DEPLOYMENT.md)
- [CNN Architecture Details](../docs/CNN_ARCHITECTURE_DETAILED.md)
- [Developer Documentation](../docs/DEVELOPER_DOCUMENTATION.md)
