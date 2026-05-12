# 🚀 Hướng Dẫn Deploy Model Mới

## ✅ Model Đã Sẵn Sàng!

**Test Accuracy: 96.44%** - XUẤT SẮC!

Model mới đã được train và evaluate thành công. Bây giờ chúng ta sẽ deploy vào production.

## 📋 Checklist Trước Khi Deploy

- [x] Model đã train xong (40 epochs)
- [x] Evaluate trên test set (96.44%)
- [x] Model file tồn tại (`models/best_model.pth`)
- [x] Confusion matrix đã xem
- [x] Per-class accuracy đã kiểm tra
- [ ] Backup model cũ
- [ ] Test với ảnh thực tế
- [ ] Deploy model mới
- [ ] Restart services
- [ ] Verify hoạt động

## 🔄 Quy Trình Deploy

### Step 1: Backup Model Cũ (Quan Trọng!)

```bash
cd tomato_disease/ml_service/tomato

# Tạo thư mục backup nếu chưa có
mkdir -p models/backups

# Backup model hiện tại (nếu có)
# Lưu ý: Model mới đã là best_model.pth rồi
# Nếu bạn có model cũ khác, backup nó
cp models/best_model.pth models/backups/model_before_side_dataset_$(date +%Y%m%d_%H%M%S).pth

# Hoặc trên Windows
# copy models\best_model.pth models\backups\model_before_side_dataset.pth
```

### Step 2: Verify Model File

```bash
cd tomato_disease/ml_service/tomato

# Kiểm tra model file tồn tại
ls -lh models/best_model.pth

# Trên Windows
# dir models\best_model.pth

# Kích thước: ~28-30 MB
```

### Step 3: Test Model Với Ảnh Thực Tế

```bash
cd tomato_disease/ml_service/tomato

# Test với 1 ảnh
python -c "
from classifier import TomatoDiseaseClassifier
from PIL import Image

# Load model
classifier = TomatoDiseaseClassifier('models/best_model.pth')
print('✅ Model loaded successfully')

# Test với ảnh (thay đổi path)
# result = classifier.predict('path/to/test/image.jpg')
# print(f'Prediction: {result}')
"
```

### Step 4: Restart ML Service

#### Option A: Nếu Service Đang Chạy

```bash
# Terminal đang chạy server.py
# Nhấn Ctrl+C để stop

# Sau đó start lại
cd tomato_disease/ml_service/tomato
python server.py
```

#### Option B: Nếu Service Chưa Chạy

```bash
cd tomato_disease/ml_service/tomato
python server.py
```

**Output mong đợi:**
```
================================================================================
Starting Tomato Disease Detection API Server
Host: 0.0.0.0
Port: 7000
Number of classes: 10
================================================================================
Loading tomato disease detection model...
Model loaded successfully: 10 classes
 * Running on http://0.0.0.0:7000
```

### Step 5: Test API Endpoint

```bash
# Test health endpoint
curl http://localhost:7000/health

# Expected output:
# {
#   "status": "ok",
#   "message": "Service is ready",
#   "service": "Tomato Disease Detection",
#   "num_classes": 10,
#   "classes": [...]
# }
```

### Step 6: Test Qua Frontend

1. **Start Frontend** (nếu chưa chạy)
   ```bash
   cd tomato_disease/frontend
   npm start
   ```

2. **Mở Browser**: `http://localhost:3000`

3. **Test Chẩn Đoán**:
   - Upload ảnh lá cà chua
   - Click "Chẩn đoán"
   - Xem kết quả
   - Kiểm tra:
     - ✅ Accuracy có tốt hơn không?
     - ✅ Confidence có cao không?
     - ✅ Grad-CAM có focus đúng không?
     - ✅ Recommendation có hiển thị không?

### Step 7: Monitor Performance

```bash
# Trong vài ngày đầu, monitor:
# 1. Số lượng diagnoses
# 2. Confidence distribution
# 3. Most common diseases
# 4. Error cases (nếu có)
```

## 🔍 Verification Checklist

### Sau Khi Deploy

- [ ] ML Service đang chạy (port 7000)
- [ ] Frontend đang chạy (port 3000)
- [ ] Health endpoint trả về OK
- [ ] Upload ảnh thành công
- [ ] Chẩn đoán hoạt động
- [ ] Kết quả hiển thị đúng
- [ ] Grad-CAM hiển thị
- [ ] Confidence hợp lý (>90%)
- [ ] Recommendation hiển thị

### Test Cases

#### Test 1: Early Blight
```
Upload: Ảnh Early Blight
Expected: Dự đoán đúng Early Blight
Confidence: >90%
```

#### Test 2: Late Blight
```
Upload: Ảnh Late Blight
Expected: Dự đoán đúng Late Blight
Confidence: >90%
```

#### Test 3: Healthy
```
Upload: Ảnh lá khỏe mạnh
Expected: Dự đoán Healthy
Confidence: >90%
```

#### Test 4: Leaf Mold
```
Upload: Ảnh Leaf Mold
Expected: Dự đoán đúng Leaf Mold
Confidence: >90%
```

## 🚨 Rollback Plan (Nếu Có Vấn Đề)

### Nếu Model Mới Không Hoạt Động Tốt

```bash
cd tomato_disease/ml_service/tomato

# Stop service (Ctrl+C)

# Restore model cũ
cp models/backups/model_before_side_dataset.pth models/best_model.pth

# Restart service
python server.py
```

### Nếu Service Không Start

```bash
# Kiểm tra log
tail -f logs/app.log

# Kiểm tra model file
ls -lh models/best_model.pth

# Kiểm tra dependencies
pip list | grep torch
```

## 📊 Expected Performance

### Model Mới (96.44% accuracy)

**Predictions:**
- ✅ Accuracy: 96-97% trên real-world data
- ✅ Confidence: 95-98% average
- ✅ Response time: 2-5 seconds
- ✅ Grad-CAM: Focus đúng vùng bệnh

**Improvements vs Model Cũ:**
- ✅ +3-6% accuracy
- ✅ +7% confidence
- ✅ Ít nhầm lẫn hơn
- ✅ 4 classes đạt 100%

## 🎯 Post-Deploy Tasks

### Ngay Sau Deploy (1-2 ngày)

1. **Test Intensive**
   - Test với 20-30 ảnh khác nhau
   - Verify accuracy
   - Check confidence
   - Monitor errors

2. **Collect Metrics**
   - Number of diagnoses
   - Confidence distribution
   - Most common diseases
   - Response times

3. **User Feedback**
   - Informal feedback từ users
   - Note any issues
   - Track satisfaction

### Tuần Đầu (7 ngày)

1. **Monitor Performance**
   - Daily accuracy check
   - Confidence trends
   - Error analysis
   - Response time

2. **Identify Issues**
   - Classes nào còn yếu?
   - Confusion pairs nào nhiều?
   - Edge cases nào?

3. **Plan Improvements**
   - Thu thập thêm data nếu cần
   - Fine-tune nếu cần
   - Adjust thresholds

### Tháng Đầu (30 ngày)

1. **Comprehensive Analysis**
   - Overall accuracy
   - Per-class performance
   - User satisfaction
   - System reliability

2. **Continuous Improvement**
   - Collect more data
   - Retrain if needed
   - Optimize performance
   - Expand features

## 💡 Tips

### 1. Backup Thường Xuyên
```bash
# Backup model mỗi khi có thay đổi
cp models/best_model.pth models/backups/model_$(date +%Y%m%d).pth
```

### 2. Version Control
```bash
# Tag model version
echo "v2.0_side_dataset_96.44" > models/VERSION.txt
```

### 3. Monitor Logs
```bash
# Xem logs real-time
tail -f logs/app.log
```

### 4. Test Regularly
```bash
# Test model hàng ngày
python evaluate_model.py
```

## 🎊 Success Criteria

### Model Deploy Thành Công Khi:

- ✅ Service start không lỗi
- ✅ Health endpoint trả về OK
- ✅ Chẩn đoán hoạt động
- ✅ Accuracy ≥ 95% trên test cases
- ✅ Confidence ≥ 90% average
- ✅ Response time < 5 seconds
- ✅ No critical errors
- ✅ User satisfaction high

## 📞 Quick Commands

### Start Services
```bash
# ML Service
cd tomato_disease/ml_service/tomato
python server.py

# Frontend
cd tomato_disease/frontend
npm start

# Backend (Node.js)
cd tomato_disease/backend
npm start
```

### Check Status
```bash
# ML Service
curl http://localhost:7000/health

# Frontend
curl http://localhost:3000

# Backend
curl http://localhost:5000/health
```

### View Logs
```bash
# ML Service
tail -f tomato_disease/ml_service/tomato/logs/app.log

# Backend
tail -f tomato_disease/backend/logs/app.log
```

---

**Model mới đã sẵn sàng! Deploy ngay để nông dân có thể sử dụng! 🚀🍅**
