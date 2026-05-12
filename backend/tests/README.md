# Backend Testing Guide

Hướng dẫn test backend API cho hệ thống chẩn đoán bệnh cà chua.

---

## 🚀 Quick Start

### Prerequisites

1. **Backend server** đang chạy trên port 5000
2. **ML service** đang chạy trên port 7000
3. **MongoDB Atlas** đã được kết nối

### Start Services

```bash
# Terminal 1: Start Backend
cd backend
node server.js

# Terminal 2: Start ML Service
cd ml_service/tomato
python server.py
```

---

## 🧪 Running Tests

### 1. Test Diagnose Endpoint

Test endpoint chẩn đoán bệnh từ ảnh:

```bash
cd backend
node test_diagnose.js
```

**Expected Output**:
```
✅ TEST PASSED

📊 Results:
   Disease: Đốm mục tiêu (Target Spot)
   Confidence: 100%
   Diagnosis ID: 6a0133f54a07c53400f7b4dd
   Processing Time: 280ms
```

### 2. Test All Endpoints

Test tất cả các endpoints:

```bash
cd backend
node test_all_endpoints.js
```

**Expected Output**:
```
✅ Health endpoint: Working
✅ Recommendations endpoint: Working
✅ Specific recommendation: Working
✅ Statistics endpoint: Working
✅ History endpoint: Working
✅ Diagnosis detail endpoint: Working
✅ Metrics endpoint: Working

🎉 All endpoints tested successfully!
```

### 3. Manual Testing with curl

```bash
# Health check
curl http://localhost:5000/health

# Get all recommendations
curl http://localhost:5000/api/tomato/recommendations

# Get specific recommendation
curl http://localhost:5000/api/tomato/recommendations/Early_Blight

# Get statistics
curl http://localhost:5000/api/tomato/statistics

# Get user history
curl http://localhost:5000/api/tomato/history/test_user

# Get Prometheus metrics
curl http://localhost:5000/metrics
```

---

## 📋 Test Endpoints

### GET /health

Health check endpoint.

**Response**:
```json
{
  "status": "ok",
  "service": "tomato-disease-backend",
  "database": "connected",
  "uptime": 123.45,
  "features": [...]
}
```

### GET /api/tomato/recommendations

Lấy tất cả khuyến nghị điều trị.

**Response**:
```json
{
  "success": true,
  "data": [
    {
      "diseaseClass": "Early_Blight",
      "nameVi": "Bệnh héo sớm",
      "nameEn": "Early Blight",
      "symptoms": "...",
      "cause": "...",
      "treatment": "...",
      "prevention": "..."
    },
    ...
  ]
}
```

### GET /api/tomato/recommendations/:diseaseClass

Lấy khuyến nghị cho một loại bệnh cụ thể.

**Example**: `/api/tomato/recommendations/Early_Blight`

**Response**:
```json
{
  "success": true,
  "data": {
    "diseaseClass": "Early_Blight",
    "nameVi": "Bệnh héo sớm",
    ...
  }
}
```

### POST /api/tomato/diagnose

Chẩn đoán bệnh từ ảnh lá cà chua.

**Request** (multipart/form-data):
- `image`: File ảnh (JPG, PNG)
- `userId`: ID người dùng (optional, default: "anonymous")

**Response**:
```json
{
  "success": true,
  "diagnosisId": "6a0133f54a07c53400f7b4dd",
  "timestamp": "2026-05-11T01:42:13.401Z",
  "diagnosis": {
    "diseaseClass": "Target_Spot",
    "diseaseNameVi": "Đốm mục tiêu",
    "diseaseNameEn": "Target Spot",
    "confidence": 100,
    "top3Predictions": [...]
  },
  "heatmap": "/uploads/tomato_heatmaps/...",
  "recommendation": {...},
  "performance": {
    "processing_time_s": 0.16,
    "total_time_ms": 280
  }
}
```

### GET /api/tomato/history/:userId

Lấy lịch sử chẩn đoán của người dùng.

**Query Parameters**:
- `page`: Trang (default: 1)
- `limit`: Số lượng mỗi trang (default: 10)
- `diseaseClass`: Lọc theo loại bệnh (optional)

**Example**: `/api/tomato/history/test_user?page=1&limit=10`

**Response**:
```json
{
  "success": true,
  "data": [...],
  "pagination": {
    "page": 1,
    "limit": 10,
    "total": 5,
    "pages": 1
  }
}
```

### GET /api/tomato/statistics

Lấy thống kê chẩn đoán.

**Query Parameters**:
- `userId`: Lọc theo người dùng (optional)

**Response**:
```json
{
  "success": true,
  "data": {
    "total": 10,
    "byDisease": [
      {
        "_id": "Target_Spot",
        "count": 5,
        "avgConfidence": 95.5
      },
      ...
    ]
  }
}
```

### GET /api/tomato/diagnosis/:diagnosisId

Lấy chi tiết một chẩn đoán.

**Example**: `/api/tomato/diagnosis/6a0133f54a07c53400f7b4dd`

**Response**:
```json
{
  "success": true,
  "data": {
    "_id": "6a0133f54a07c53400f7b4dd",
    "userId": "test_user",
    "diseaseClass": "Target_Spot",
    "diseaseNameVi": "Đốm mục tiêu",
    "confidence": 100,
    ...
  }
}
```

### GET /metrics

Prometheus metrics endpoint.

**Response**: Plain text Prometheus format

```
# HELP api_requests_total Total number of API requests
# TYPE api_requests_total counter
api_requests_total{method="POST",route="/api/tomato/diagnose",status_code="200"} 1

# HELP api_request_duration_seconds API request duration in seconds
# TYPE api_request_duration_seconds histogram
...
```

---

## 🐛 Troubleshooting

### Test Failed: Connection Refused

**Problem**: Backend server không chạy

**Solution**:
```bash
cd backend
node server.js
```

### Test Failed: ML Service Error

**Problem**: ML service không chạy hoặc không response

**Solution**:
```bash
cd ml_service/tomato
python server.py
```

### Test Failed: Database Error

**Problem**: MongoDB Atlas không kết nối được

**Solution**:
1. Kiểm tra `.env` file có đúng connection string
2. Kiểm tra network connection
3. Kiểm tra MongoDB Atlas dashboard

### Image Validation Failed

**Problem**: Test image không hợp lệ

**Solution**:
```bash
# Tạo lại test image
python create_test_image.py
```

---

## 📊 Performance Benchmarks

### Expected Response Times

| Endpoint | Expected Time | Acceptable Range |
|----------|---------------|------------------|
| `/health` | <10ms | <50ms |
| `/api/tomato/recommendations` | <50ms | <200ms |
| `/api/tomato/diagnose` | ~300ms | <1000ms |
| `/api/tomato/history/:userId` | <100ms | <500ms |
| `/api/tomato/statistics` | <100ms | <500ms |

### ML Service Performance

- **Image Validation**: <50ms
- **Classification**: ~700ms (CPU), ~200ms (GPU)
- **Recommendation Lookup**: <10ms
- **Total ML Processing**: ~800ms (CPU), ~300ms (GPU)

---

## 📝 Test Coverage

### Endpoints Tested

- [x] Health check
- [x] Get all recommendations
- [x] Get specific recommendation
- [x] Diagnose from image
- [x] Get user history
- [x] Get statistics
- [x] Get diagnosis detail
- [x] Prometheus metrics

### Integration Tests

- [x] Backend ↔ MongoDB Atlas
- [x] Backend ↔ ML Service
- [x] Image upload and save
- [x] Database CRUD operations
- [x] Error handling
- [x] Logging
- [x] Metrics collection

---

## 🔄 Continuous Testing

### Automated Testing (Future)

```bash
# Run all tests
npm test

# Run specific test suite
npm test -- --grep "diagnose"

# Run with coverage
npm run test:coverage
```

### CI/CD Integration (Future)

```yaml
# .github/workflows/test.yml
name: Backend Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Setup Node.js
        uses: actions/setup-node@v2
      - name: Install dependencies
        run: npm install
      - name: Run tests
        run: npm test
```

---

## 📚 Additional Resources

- [Backend API Documentation](../README.md)
- [MongoDB Atlas Setup](../MONGODB_ATLAS_SETUP.md)
- [Task 12 Complete Documentation](../TASK12_COMPLETE.md)
- [Project Summary](../../TASK12_SUMMARY.md)

---

**Last Updated**: 2026-05-11  
**Status**: All tests passing ✅
