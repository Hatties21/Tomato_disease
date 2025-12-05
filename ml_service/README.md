# ML Service - Disease Prediction Models

Service dự đoán bệnh lâm sàng đa năng sử dụng Machine Learning và Deep Learning.

## 🏥 Các Bệnh Được Hỗ Trợ

| STT | Bệnh | Loại Model | Chuyên khoa |
|-----|------|-----------|-------------|
| 1 | Tiểu đường (Diabetes) | Random Forest | Nội tiết |
| 2 | Tim mạch (Heart Disease) | Random Forest | Tim mạch |
| 3 | Bệnh gan (Liver Disease) | Random Forest | Tiêu hóa |
| 4 | Phổi (Lung - X-ray) | CNN (TensorFlow) | Hô hấp |
| 5 | Suy thận mãn (CKD) | Random Forest | Thận |
| 6 | Tăng huyết áp (Hypertension) | Random Forest | Tim mạch |
| 7 | Đột quỵ (Stroke) | Random Forest | Thần kinh |
| 8 | Thiếu máu (Anemia) | Random Forest | Huyết học |

## 📦 Setup

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Train models (BẮT BUỘC - chỉ chạy 1 lần)

```bash
python train_all_models.py
```

Script này sẽ:
- Train tất cả models từ datasets trong `data/`
- Lưu trained models vào thư mục `models/`
- In ra performance metrics của từng model

**Lưu ý:** Quá trình train có thể mất 5-10 phút.

### 3. Test prediction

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

## 📞 Hỗ trợ

Nếu gặp vấn đề, kiểm tra:
1. Logs tại `../logs/ml_service.log`
2. Dataset format có đúng không
3. Dependencies đã cài đầy đủ chưa
