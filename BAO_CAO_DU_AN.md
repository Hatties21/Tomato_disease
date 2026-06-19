# BÁO CÁO CHI TIẾT DỰ ÁN
# HỆ THỐNG PHÁT HIỆN BỆNH CÂY CÀ CHUA SỬ DỤNG DEEP LEARNING VÀ EXPLAINABLE AI

---

## MỤC LỤC

1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Công nghệ sử dụng](#3-công-nghệ-sử-dụng)
4. [Module ML Service (Python)](#4-module-ml-service-python)
5. [Module Backend (Node.js)](#5-module-backend-nodejs)
6. [Module Frontend (React.js)](#6-module-frontend-reactjs)
7. [Hệ thống Monitoring](#7-hệ-thống-monitoring)
8. [Kết quả huấn luyện mô hình](#8-kết-quả-huấn-luyện-mô-hình)
9. [Luồng xử lý chính](#9-luồng-xử-lý-chính)
10. [Các tính năng nâng cao](#10-các-tính-năng-nâng-cao)
11. [Triển khai (Deployment)](#11-triển-khai-deployment)
12. [Đánh giá tổng thể và hạn chế](#12-đánh-giá-tổng-thể-và-hạn-chế)

---

## 1. TỔNG QUAN DỰ ÁN

### 1.1 Mục tiêu
Xây dựng hệ thống web cho phép người dùng (nông dân, kỹ sư nông nghiệp) tải lên ảnh lá cà chua và nhận chẩn đoán tự động về bệnh, kèm theo:
- Kết quả phân loại bệnh với độ tin cậy (confidence)
- Bản đồ nhiệt Grad-CAM giải thích vùng lá mà AI tập trung phân tích
- Khuyến nghị điều trị chi tiết bằng tiếng Việt

### 1.2 Phạm vi
Hệ thống hỗ trợ phát hiện **10 loại bệnh** trên cây cà chua:

| STT | Tên bệnh (EN) | Tên bệnh (VI) |
|-----|----------------|----------------|
| 1 | Bacterial Spot | Đốm vi khuẩn |
| 2 | Early Blight | Bệnh héo sớm |
| 3 | Late Blight | Bệnh héo muộn |
| 4 | Leaf Mold | Nấm lá |
| 5 | Septoria Leaf Spot | Đốm lá Septoria |
| 6 | Spider Mites | Nhện đỏ |
| 7 | Target Spot | Đốm mục tiêu |
| 8 | Yellow Leaf Curl Virus | Virus xoăn lá vàng |
| 9 | Mosaic Virus | Virus khảm lá |
| 10 | Healthy | Khỏe mạnh |

### 1.3 Phiên bản và trạng thái
- **Phiên bản**: 1.0.0
- **Trạng thái**: Production Ready
- **Giấy phép**: MIT

---

## 2. KIẾN TRÚC HỆ THỐNG

### 2.1 Tổng quan kiến trúc

Hệ thống sử dụng kiến trúc **Microservices 3 tầng (3-tier)**:

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│    FRONTEND      │     │     BACKEND      │     │   ML SERVICE     │
│   (React.js)     │◄───►│  (Node.js +      │◄───►│  (Flask +        │
│                  │HTTP │   Express.js)    │HTTP │   PyTorch)       │
│   Port: 3000     │     │   Port: 5000     │     │   Port: 7000     │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                                │                         │
                                ▼                         ▼
                         ┌──────────────┐          ┌──────────────┐
                         │  MongoDB     │          │  SQLite      │
                         │  Atlas       │          │  (Feedback)  │
                         └──────────────┘          └──────────────┘

                         ┌──────────────────────────────────┐
                         │       MONITORING STACK            │
                         │  Prometheus + Grafana + Alertmanager │
                         └──────────────────────────────────┘
```

### 2.2 Giao tiếp giữa các module

| Kết nối | Giao thức | Mô tả |
|---------|-----------|-------|
| Frontend → Backend | HTTP REST (Axios) | Upload ảnh, lấy kết quả, lịch sử |
| Backend → ML Service | HTTP REST (Axios) | Gửi đường dẫn ảnh, nhận kết quả phân loại |
| Backend → MongoDB Atlas | Mongoose ODM | Lưu trữ chẩn đoán, khuyến nghị |
| ML Service → SQLite | sqlite3 | Lưu trữ feedback người dùng |
| Prometheus → Backend/ML | HTTP Scrape | Thu thập metrics |

---

## 3. CÔNG NGHỆ SỬ DỤNG

### 3.1 Frontend
| Công nghệ | Phiên bản | Mục đích |
|-----------|-----------|----------|
| React.js | 19.1.0 | Framework giao diện |
| React Router DOM | 7.6.3 | Điều hướng trang |
| Axios | 1.10.0 | HTTP client |
| Chart.js + react-chartjs-2 | 4.5.0 / 5.3.0 | Biểu đồ thống kê |
| Bootstrap | 5.3.7 | CSS framework |
| CSS3 thuần | - | Styling tùy chỉnh |

### 3.2 Backend
| Công nghệ | Phiên bản | Mục đích |
|-----------|-----------|----------|
| Node.js | 20+ | Runtime |
| Express.js | 5.1.0 | Web framework |
| Mongoose | 9.6.2 | MongoDB ODM |
| Multer | 2.0.1 | Upload file |
| Winston | 3.11.0 | Logging |
| prom-client | 15.1.0 | Prometheus metrics |
| Jest + Supertest | 30.2 / 7.2 | Testing |

### 3.3 ML Service
| Công nghệ | Phiên bản | Mục đích |
|-----------|-----------|----------|
| Python | 3.14 | Ngôn ngữ chính |
| Flask + Flask-CORS | 3.0+ | REST API server |
| PyTorch | 2.0+ | Deep Learning framework |
| TorchVision | 0.15+ | Model pretrained, transforms |
| OpenCV (cv2) | 4.8+ | Xử lý ảnh, Grad-CAM |
| Pillow (PIL) | 10.0+ | Đọc/ghi ảnh |
| NumPy | 1.24+ | Tính toán ma trận |
| scikit-learn | 1.3+ | Đánh giá mô hình |

### 3.4 Cơ sở dữ liệu
| Loại | Công nghệ | Mục đích |
|------|-----------|----------|
| Chính | MongoDB Atlas (Cloud) | Lưu chẩn đoán, khuyến nghị |
| Phụ | SQLite | Lưu feedback người dùng |

### 3.5 Monitoring
| Công nghệ | Mục đích |
|-----------|----------|
| Prometheus | Thu thập và lưu trữ metrics |
| Grafana | Dashboard trực quan |
| Alertmanager | Cảnh báo khi có sự cố |

---

## 4. MODULE ML SERVICE (Python)

### 4.1 Cấu trúc thư mục

```
ml_service/tomato/
├── server.py                    # Flask API server (port 7000)
├── config.py                    # Toàn bộ cấu hình hệ thống
├── __init__.py                  # Mapping tên bệnh VI/EN
├── classifier.py                # TomatoDiseaseClassifier (DenseNet121)
├── preprocessing.py             # Pipeline xử lý ảnh
├── image_validator.py           # Xác thực ảnh đầu vào
├── gradcam_generator.py         # Grad-CAM heatmap generator
├── improved_gradcam.py          # Grad-CAM cải tiến (disease-focused)
├── leaf_masked_gradcam.py       # Grad-CAM có mask lá (loại bỏ nền)
├── leaf_segmentation.py         # Tách lá khỏi nền (HSV thresholding)
├── recommendation_engine.py     # Khuyến nghị điều trị (JSON-based)
├── llm_recommendation_engine.py # Khuyến nghị động (LLM: GPT-4/Gemini)
├── ood_detector.py              # Phát hiện ảnh ngoài phân phối (OOD)
├── image_quality_checker.py     # Kiểm tra chất lượng ảnh
├── feedback_system.py           # Hệ thống feedback & active learning
├── feedback_validator.py        # Xác thực feedback chống gian lận
├── symptom_analyzer.py          # Phân tích triệu chứng từ ảnh
├── hierarchical_classifier.py   # Phân loại phân cấp
├── hybrid_diagnosis.py          # Chẩn đoán kết hợp nhiều nguồn
├── model_transparency_report.py # Báo cáo minh bạch mô hình
├── train_local.py               # Script train trên máy cục bộ
├── colab_training_script.py     # Script train trên Google Colab
├── evaluate_model.py            # Đánh giá mô hình
├── data/                        # Dữ liệu (dataset, recommendations.json)
├── models/                      # Checkpoint mô hình (best_model.pth)
├── outputs/                     # Heatmap, predictions
├── logs/                        # Log files
└── tests/                       # Unit tests
```

### 4.2 Mô hình Deep Learning

#### Kiến trúc: DenseNet121

- **Base model**: DenseNet121 pretrained trên ImageNet
- **Kỹ thuật**: Transfer Learning (Fine-tuning toàn bộ backbone)
- **Lớp phân loại**: Thay thế lớp `classifier` gốc bằng `nn.Linear(in_features, 10)`
- **Hỗ trợ thêm**: MobileNetV3 (Small/Large), EfficientNet-B0, ResNet50 (có thể chuyển đổi qua config)

#### Tiền xử lý ảnh (Preprocessing Pipeline)

```
Ảnh gốc → Resize(256) → CenterCrop(224) → ToTensor → Normalize(ImageNet_mean, ImageNet_std)
         → Tensor shape: (1, 3, 224, 224)
```

**Data Augmentation (chỉ khi training)**:
- RandomResizedCrop (scale 0.8-1.0)
- RandomHorizontalFlip (p=0.5)
- RandomRotation (±15°)
- ColorJitter (brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
- Normalize theo ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

#### Cấu hình huấn luyện (Training Hyperparameters)

| Tham số | Giá trị |
|---------|---------|
| Batch size | 32 |
| Epochs | 50 (early stopping patience=10) |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Weight decay | 1e-4 |
| LR Scheduler | StepLR (step=10, gamma=0.1) |
| Dataset split | 70% train / 15% val / 15% test |
| Random seed | 42 |

### 4.3 Classifier (`classifier.py`)

Class `TomatoDiseaseClassifier` cung cấp:

- **`predict(image_path)`**: Dự đoán 1 class duy nhất với confidence
- **`predict_top_k(image_path, k=3)`**: Dự đoán top-K kèm:
  - OOD detection (phát hiện ảnh ngoài phân phối)
  - Image quality check (kiểm tra chất lượng ảnh)
  - Confidence calibration (hiệu chỉnh độ tin cậy)
  - Cap tối đa 92% confidence (không bao giờ cho 100%)
- **`predict_batch(image_paths)`**: Dự đoán hàng loạt
- **Singleton pattern**: `get_classifier()` để tái sử dụng instance

#### Confidence Calibration (Hiệu chỉnh độ tin cậy)

```
calibrated_confidence = raw_confidence × ood_adjustment × quality_adjustment
```

| Trường hợp OOD | ood_adjustment |
|-----------------|----------------|
| REJECT | 0.3 |
| WARNING | 0.6 |
| MEDIUM confidence | 0.85 |
| ACCEPT | 1.0 |

`quality_adjustment` = quality_score (từ 0.0 đến 1.0)

### 4.4 Grad-CAM Generator (`gradcam_generator.py`)

#### Thuật toán Grad-CAM cải tiến

1. **Forward pass** qua mô hình, hook lưu activations tại target layer
2. **Backward pass** cho class dự đoán, hook lưu gradients
3. **Hybrid weighting**: Kết hợp Global Average Pooling (70%) + Global Max Pooling (30%)
4. **ReLU**: Chỉ giữ đóng góp dương
5. **Non-linear enhancement**: `cam = cam^1.5` (tăng tương phản vùng quan trọng)
6. **Gaussian blur**: Giảm nhiễu, tạo vùng trơn hơn
7. **Multi-level thresholding**:
   - Loại bỏ 40% activation yếu nhất
   - Áp dụng sigmoid transformation: `1/(1 + exp(-10×(x-0.5)))`
   - Tạo ranh giới rõ ràng giữa vùng quan trọng và không quan trọng

**Target layer**: `features.denseblock4.denselayer12.conv2` (DenseNet121)

#### Các biến thể Grad-CAM

| File | Mô tả | Ưu tiên |
|------|--------|---------|
| `leaf_masked_gradcam.py` | Grad-CAM có mask lá (loại bỏ background) | Cao nhất |
| `improved_gradcam.py` | Grad-CAM disease-focused | Trung bình |
| `gradcam_generator.py` | Grad-CAM standard | Fallback |

Server sử dụng cơ chế **fallback cascade**: leaf-masked → improved → standard

### 4.5 Image Validator (`image_validator.py`)

Kiểm tra ảnh đầu vào qua 6 bước:

| Bước | Kiểm tra | Giới hạn |
|------|----------|----------|
| 1 | File tồn tại | - |
| 2 | Định dạng | .jpg, .jpeg, .png |
| 3 | Kích thước file | ≤ 10 MB |
| 4 | Ảnh không bị hỏng | PIL verify() |
| 5 | Kích thước ảnh | 224×224 → 4096×4096 |
| 6 | Chế độ màu | RGB, RGBA, L, P |

### 4.6 OOD Detector (`ood_detector.py`)

Phát hiện ảnh ngoài phân phối (Out-of-Distribution) bằng 3 phương pháp:

1. **Maximum Softmax Probability (MSP)**: Nếu max probability thấp → khả năng OOD
2. **Entropy-based detection**: Shannon entropy cao → phân phối dàn trải → OOD
3. **Prediction consistency check**: Kiểm tra tính nhất quán của dự đoán

**Ngưỡng (strict mode)**:
- MSP threshold: 0.585 (= 0.65 × 0.9)
- Entropy threshold: 0.5525 (= 0.65 × 0.85)

**Kết quả**: Trả về action `ACCEPT` / `WARNING` / `REJECT` kèm `ood_score`

### 4.7 Image Quality Checker (`image_quality_checker.py`)

Kiểm tra chất lượng ảnh trước khi phân loại:

| Tiêu chí | Phương pháp | Ngưỡng (strict mode) |
|----------|-------------|----------------------|
| Blur (mờ) | Laplacian variance | > 120 |
| Brightness (sáng/tối) | Mean brightness | 50 – 210 |
| Contrast (tương phản) | Standard deviation | > 33 |
| Color distribution | Phân tích phổ màu | - |

**Kết quả**: quality_score (0.0-1.0) + action `ACCEPT`/`WARNING`/`REJECT`

### 4.8 Recommendation Engine (`recommendation_engine.py`)

- Tải khuyến nghị từ file JSON (`data/recommendations.json`)
- Mỗi bệnh có: `nameVi`, `nameEn`, `symptoms`, `cause`, `treatment`, `prevention`
- Singleton pattern: `get_recommendation_engine()`
- Validation: Kiểm tra đầy đủ 10 classes, đầy đủ 6 trường bắt buộc

### 4.9 LLM Recommendation Engine (`llm_recommendation_engine.py`)

- Tích hợp LLM (OpenAI GPT-4, Anthropic Claude, Google Gemini)
- Phân tích hình ảnh thực tế để đưa khuyến nghị cá nhân hóa
- Xem xét mức độ nghiêm trọng dựa trên ảnh
- **Mặc định tắt** (bật qua env `USE_LLM_RECOMMENDATIONS=true`)
- Fallback sang recommendation engine tĩnh nếu LLM lỗi

### 4.10 Feedback System (`feedback_system.py`)

Hệ thống Active Learning cho phép:

- Người dùng báo cáo dự đoán sai (correct_class)
- Lưu vào SQLite database
- Tự động trigger retrain khi đạt ngưỡng (50+ feedback samples)
- Có `feedback_validator.py` chống gian lận
- API endpoints: `POST /api/feedback`, `GET /api/feedback/stats`

### 4.11 Flask Server (`server.py`)

**Endpoints**:

| Method | Path | Mô tả |
|--------|------|--------|
| GET | `/` | Thông tin service |
| GET | `/health` | Health check (trả về status, num_classes) |
| POST | `/api/classify` | Phân loại bệnh từ ảnh |
| POST | `/api/feedback` | Gửi feedback sai kết quả |
| GET | `/api/feedback/stats` | Thống kê feedback |

**Đặc điểm**:
- Lazy loading model (load khi request đầu tiên)
- CORS cho localhost:3000, 3001, 5000
- Logging ra file + console
- Graceful error handling với mã lỗi HTTP phù hợp

---

## 5. MODULE BACKEND (Node.js)

### 5.1 Cấu trúc thư mục

```
backend/
├── server.js                    # Express server chính (port 5000)
├── config/
│   └── database.js              # Kết nối MongoDB Atlas
├── routes/
│   └── tomato.js                # API routes cho chẩn đoán cà chua
├── models/
│   ├── TomatoDiagnosis.js       # Schema lưu kết quả chẩn đoán
│   └── TomatoRecommendation.js  # Schema lưu khuyến nghị
├── logging/
│   └── winston_logger.js        # Winston logging config
├── monitoring/
│   └── prometheus_metrics.js    # Prometheus metrics
├── security/                    # Middleware bảo mật
├── scripts/
│   └── seedRecommendations.js   # Seed dữ liệu khuyến nghị
├── tests/                       # Jest test suites
└── uploads/                     # Thư mục lưu ảnh upload
```

### 5.2 API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|--------|
| GET | `/health` | Health check + DB status |
| GET | `/metrics` | Prometheus metrics |
| POST | `/api/tomato/diagnose` | **Chẩn đoán bệnh** (upload ảnh multipart/form-data) |
| GET | `/api/tomato/history/:userId` | Lịch sử chẩn đoán (có phân trang, lọc) |
| GET | `/api/tomato/diagnosis/:diagnosisId` | Chi tiết 1 chẩn đoán |
| GET | `/api/tomato/statistics` | Thống kê (theo user hoặc toàn bộ) |
| GET | `/api/tomato/recommendations` | Danh sách tất cả khuyến nghị |
| GET | `/api/tomato/recommendations/:diseaseClass` | Khuyến nghị cho 1 loại bệnh |

### 5.3 MongoDB Schema

#### TomatoDiagnosis

| Trường | Kiểu | Mô tả |
|--------|------|--------|
| userId | String | ID người dùng (default: 'anonymous') |
| diseaseClass | String (enum 10 classes) | Loại bệnh được phát hiện |
| diseaseNameVi / diseaseNameEn | String | Tên bệnh tiếng Việt/Anh |
| confidence | Number (0-100) | Độ tin cậy đã hiệu chỉnh |
| rawConfidence | Number (0-100) | Độ tin cậy gốc |
| isReliable | Boolean | Kết quả có đáng tin không |
| warnings | Array of Objects | Cảnh báo (level, type, message, details, suggestion) |
| oodDetection | Object | Kết quả OOD (isOod, confidenceLevel, oodScore, action) |
| qualityCheck | Object | Kết quả quality (overallQuality, qualityScore, action) |
| calibration | Object | Thông tin calibration |
| top3Predictions | Array | Top 3 dự đoán |
| originalImagePath | String | Đường dẫn ảnh gốc |
| heatmapImagePath | String | Đường dẫn heatmap |
| overlayImagePath | String | Đường dẫn overlay |
| recommendation | Object | Khuyến nghị điều trị |
| reviewStatus | String (enum) | pending/approved/rejected/needs_review |
| processingTime | Number | Thời gian xử lý (ms) |

**Indexes**: `{userId, timestamp}`, `{diseaseClass, timestamp}`, `{reviewStatus, timestamp}`

**Static methods**:
- `getUserHistory(userId, options)`: Lịch sử + phân trang
- `getStatistics(userId)`: Thống kê bệnh theo aggregate

#### TomatoRecommendation

| Trường | Kiểu | Mô tả |
|--------|------|--------|
| diseaseClass | String (unique) | Loại bệnh |
| nameVi / nameEn | String | Tên tiếng Việt/Anh |
| symptoms | String | Triệu chứng |
| cause | String | Nguyên nhân |
| treatment | String | Cách điều trị |
| prevention | String | Phòng ngừa |
| references | Array | Tài liệu tham khảo |
| version | Number | Phiên bản |

### 5.4 Middleware và Bảo mật

- **CORS**: Chỉ cho phép frontend (localhost:3000)
- **Body parser**: JSON limit 50MB
- **File upload**: Multer (memory storage) → validate → save to disk
- **Request logging**: Middleware ghi log mọi request (method, path, status, duration)
- **Error handling**: 404 handler + Global error handler
- **Graceful shutdown**: Đóng kết nối MongoDB khi SIGTERM/SIGINT

---

## 6. MODULE FRONTEND (React.js)

### 6.1 Cấu trúc thư mục

```
frontend/src/
├── App.js                       # Router chính
├── contexts/
│   └── DiagnosisContext.js       # React Context cho state chẩn đoán
├── pages/
│   ├── TomatoDiagnose.jsx/.css   # Trang upload + chẩn đoán
│   ├── TomatoHistory.jsx/.css    # Trang lịch sử chẩn đoán
│   ├── TomatoResult.jsx/.css     # Trang chi tiết kết quả
│   └── TomatoVisualization.jsx/.css # Trang visualization/demo
├── components/
│   ├── Header.js                 # Navigation header
│   ├── ExplainabilityDisplay.jsx # Hiển thị Grad-CAM + giải thích
│   ├── FeedbackModal.jsx         # Modal báo cáo sai kết quả
│   ├── FindingsList.jsx          # Danh sách phát hiện
│   ├── HeatmapRenderer.jsx      # Render heatmap overlay
│   └── XrayViewer.jsx           # Viewer ảnh (legacy component)
├── services/                     # API service layer
├── styles/                       # CSS modules
└── utils/                        # Utility functions
```

### 6.2 Các trang chính

#### TomatoDiagnose (Trang chẩn đoán)
- Upload ảnh lá cà chua (drag & drop hoặc chọn file)
- Validate phía client: chỉ JPG/PNG, tối đa 10MB
- Gọi API `POST /api/tomato/diagnose` với FormData
- Hiển thị cảnh báo nếu ảnh có vấn đề (OOD, chất lượng kém)
- Chuyển hướng đến trang kết quả sau khi chẩn đoán

#### TomatoHistory (Trang lịch sử)
- Danh sách tất cả chẩn đoán của user
- Lọc theo loại bệnh
- Phân trang (pagination)
- Click để xem chi tiết từng chẩn đoán

#### TomatoResult (Trang kết quả chi tiết)
- Hiển thị ảnh gốc, heatmap, overlay
- Thông tin bệnh (tên VI/EN), confidence
- Top 3 dự đoán
- Khuyến nghị điều trị (symptoms, cause, treatment, prevention)
- Mã màu theo confidence: xanh (≥90%), vàng (≥70%), đỏ (<70%)

#### TomatoVisualization (Trang trực quan)
- Demo visualization các tính năng
- Biểu đồ thống kê

### 6.3 State Management

Sử dụng **React Context API** (`DiagnosisContext`):
- `selectedFile`, `preview`: File và preview ảnh đã chọn
- `results`: Kết quả chẩn đoán
- `loading`, `error`: Trạng thái loading/lỗi
- `clearDiagnosis()`: Reset state

### 6.4 Routing

| Path | Component | Mô tả |
|------|-----------|--------|
| `/` | TomatoDiagnose | Trang chính |
| `/tomato-diagnose` | TomatoDiagnose | Chẩn đoán |
| `/tomato-history` | TomatoHistory | Lịch sử |
| `/tomato-result/:id` | TomatoResult | Chi tiết kết quả |
| `/visualization` | TomatoVisualization | Trực quan |
| `*` | Redirect → `/` | Trang không tồn tại |

---

## 7. HỆ THỐNG MONITORING

### 7.1 Thành phần

| Thành phần | Port | Mô tả |
|-----------|------|--------|
| Prometheus | 9091 | Thu thập metrics mỗi 15s |
| Grafana | 3001 | Dashboard trực quan |
| Alertmanager | 9093 | Quản lý cảnh báo |

### 7.2 Metrics được thu thập

**Backend (prom-client)**:
- Số lượng API requests (method, path, status, duration)
- Số lượng ML service calls (endpoint, success/fail, duration)

**ML Service**: Logging ra file + console

### 7.3 Triển khai

Toàn bộ monitoring stack được triển khai qua Docker Compose (file riêng tại `monitoring/docker-compose.yml`).

---

## 8. KẾT QUẢ HUẤN LUYỆN MÔ HÌNH

### 8.1 Thông tin dataset

| Thông tin | Giá trị |
|-----------|---------|
| Nguồn | PlantVillage Dataset (Kaggle) + Side Dataset |
| Tổng số ảnh | 3,218 ảnh |
| Train set | 2,249 ảnh (70%) |
| Validation set | 479 ảnh (15%) |
| Test set | 450 ảnh (15%) |
| Số lớp | 10 |

### 8.2 Kết quả đánh giá

| Metric | Giá trị |
|--------|---------|
| **Test Accuracy** | **96.44%** (434/450) |
| Average Confidence | 97.60% |
| Confidence khi đúng | 98.14% |
| Confidence khi sai | 82.95% |

### 8.3 Accuracy theo từng lớp

| Lớp bệnh | Accuracy | Đúng/Tổng |
|-----------|----------|-----------|
| Septoria Leaf Spot | **100.00%** | 30/30 |
| Spider Mites | **100.00%** | 35/35 |
| Target Spot | **100.00%** | 27/27 |
| Tomato Mosaic Virus | **100.00%** | 32/32 |
| Bacterial Spot | 96.67% | 29/30 |
| Late Blight | 96.88% | 31/32 |
| Yellow Leaf Curl Virus | 96.30% | 26/27 |
| Leaf Mold | 95.41% | 104/109 |
| Early Blight | 94.05% | 79/84 |
| Healthy | 93.18% | 41/44 |

### 8.4 Phân bố Confidence

| Khoảng | Số lượng | Tỷ lệ |
|--------|----------|--------|
| 90-100% | 419 | 93.11% |
| 80-90% | 9 | 2.00% |
| 70-80% | 10 | 2.22% |
| 60-70% | 4 | 0.89% |
| 50-60% | 6 | 1.33% |
| 0-50% | 1 | 0.22% |

### 8.5 Cặp nhầm lẫn phổ biến

1. Early Blight → Leaf Mold: 5 lần
2. Leaf Mold → Early Blight: 3 lần
3. Healthy → Leaf Mold: 2 lần

**Nhận xét**: Nhầm lẫn chủ yếu giữa Early Blight và Leaf Mold (cả hai có triệu chứng đốm nâu trên lá tương tự nhau).

### 8.6 Cập nhật mô hình YOLOv8 v1 cho demo phát hiện bệnh

Để phục vụ demo theo hướng phát hiện vùng lá/bệnh bằng bounding box, hệ thống đã tích hợp thêm checkpoint YOLOv8 v1 từ `runs/tomato_disease_v1/weights/best.pt` vào ML Service. Model được dùng tại runtime là:

- `ml_service/tomato/models/yolo_best.pt`
- Kiến trúc: YOLOv8n
- Kích thước ảnh: 640
- Confidence threshold mặc định: 0.35
- IoU threshold mặc định: 0.45
- Output giải thích trực quan: bounding box overlay thay cho Grad-CAM

| Model | Tập đánh giá | Precision | Recall | mAP50 | mAP50-95 | Ghi chú |
|-------|--------------|-----------|--------|-------|----------|---------|
| DenseNet121 classification | Test cũ | - | - | - | - | Accuracy 96.44%, dùng Grad-CAM |
| YOLOv8n v1 detection | Validation best epoch | 0.7831 | 0.7814 | 0.8407 | 0.6602 | Best checkpoint tại epoch khoảng 30 |
| YOLOv8n v1 detection | Test | 0.7330 | 0.7679 | 0.7871 | 0.6041 | Dùng cho demo bbox thực tế |

Các artifact dùng trong báo cáo:

| Nội dung | Đường dẫn |
|----------|-----------|
| Biểu đồ training YOLOv8 | `runs/tomato_disease_v1/results.png` |
| Confusion matrix YOLOv8 | `runs/tomato_disease_v1/confusion_matrix.png` |
| Confusion matrix normalized | `runs/tomato_disease_v1/confusion_matrix_normalized.png` |
| Dataset audit report | `runs/dataset_audit/tomato_yolo_cleaned/audit_report.md` |
| Ảnh overlay test end-to-end | `tomato_disease/backend/uploads/tomato_heatmaps/1779818096783_yolo_overlay.jpg` |

Nhận xét từ confusion matrix YOLOv8 v1: model còn nhầm đáng kể giữa `background` và các class lá/bệnh. Các lỗi nổi bật gồm background bị dự đoán thành `Healthy` 441 lần, `Target_Spot` 178 lần, `Yellow_Leaf_Curl_Virus` 170 lần, `Leaf_Mold` 137 lần; ngoài ra `Healthy` bị bỏ sót thành background 227 lần. Vì vậy v1 phù hợp làm demo prototype với ảnh lá rõ ràng, nhưng chưa nên coi là model production.

Kết quả kiểm thử tích hợp thực tế: backend upload ảnh test, gọi ML Service YOLOv8 và nhận kết quả `Yellow_Leaf_Curl_Virus` với confidence 94.83%, thời gian backend ghi nhận khoảng 884 ms, có sinh bbox overlay.

### 8.7 Kiểm tra chất lượng dataset YOLO

Dataset YOLO đã được kiểm tra bằng script `audit_yolo_dataset.py`. Kết quả tổng quan:

| Chỉ số | Giá trị |
|--------|---------|
| Tổng số ảnh | 33,949 |
| Tổng số object | 52,079 |
| Ảnh không có object / label rỗng | 993 |
| File label thiếu | 0 |
| File label thừa | 0 |
| Class id ngoài phạm vi | 0 |

Phân phối object theo class cho thấy dataset không lỗi mapping class, nhưng có mất cân bằng rõ: `Yellow_Leaf_Curl_Virus` 12,218 object và `Healthy` 10,943 object cao hơn nhiều so với `Mosaic_Virus` 2,170, `Late_Blight` 2,946 và `Early_Blight` 2,950. Audit cũng phát hiện nhiều ảnh label rỗng nhưng tên file gợi ý là ảnh bệnh/lá thật, đặc biệt các nhóm `Early_Blight`, `Late_Blight` và `Dropped_or_unknown_leaf_blight`. Đây là nguyên nhân có khả năng cao làm YOLO học sai ranh giới background và tạo nhiều false positive/false negative với `background`.

---

## 9. LUỒNG XỬ LÝ CHÍNH

### 9.1 Luồng chẩn đoán bệnh (Diagnose Flow)

```
[Người dùng upload ảnh qua Frontend]
        │
        ▼
[Frontend] ──POST /api/tomato/diagnose (multipart/form-data)──►
        │
        ▼
[Backend - routes/tomato.js]
  1. Validate file (type, size) via Multer
  2. Lưu ảnh vào disk (uploads/tomato_images/)
  3. Gọi ML Service: POST http://localhost:7000/api/classify
        │
        ▼
[ML Service - server.py]
  Step 1: validate_image_strict(image_path)
  Step 1.5: (Optional) leaf_segmentation - crop lá
  Step 2: classifier.predict_top_k(image_path, k=3)
      ├── OOD detection (detect_ood)
      ├── Image quality check (check_image_quality)
      └── Confidence calibration
  Step 3: generate_leaf_masked_gradcam() → heatmap + overlay
      └── Fallback: improved_gradcam → standard gradcam
  Step 4: get_recommendation(predicted_class)
      └── Optional: LLM dynamic recommendation
  Return JSON response
        │
        ▼
[Backend nhận kết quả]
  1. Copy heatmap/overlay vào uploads/tomato_heatmaps/
  2. Lưu TomatoDiagnosis vào MongoDB
  3. Trả response JSON cho Frontend
        │
        ▼
[Frontend hiển thị kết quả]
  - Ảnh gốc + Heatmap overlay
  - Tên bệnh (VI/EN) + Confidence
  - Top 3 predictions
  - Cảnh báo (nếu có)
  - Khuyến nghị điều trị
```

### 9.2 Thời gian xử lý

| Bước | Thời gian trung bình |
|------|---------------------|
| Inference (CPU) | ~1.2 giây |
| Tổng (bao gồm preprocessing) | ~2.5 giây |
| Mục tiêu tối đa | < 8 giây |

---

## 10. CÁC TÍNH NĂNG NÂNG CAO

### 10.1 Explainable AI (XAI)

- **Grad-CAM heatmap**: Hiển thị vùng lá mà mô hình tập trung phân tích
- **3 cấp độ Grad-CAM**: Standard → Improved → Leaf-masked (ưu tiên cao nhất)
- **Multi-level thresholding**: Loại bỏ nhiễu, tạo ranh giới rõ ràng
- **Hybrid weighting**: 70% average pooling + 30% max pooling

### 10.2 Reliability & Safety

- **OOD Detection**: Phát hiện ảnh không phải lá cà chua hoặc bệnh ngoài 10 classes
- **Image Quality Check**: Phát hiện ảnh mờ, quá sáng/tối, thiếu tương phản
- **Confidence Calibration**: Không bao giờ cho 100% confidence, điều chỉnh dựa trên OOD + quality
- **Warning System**: Cảnh báo 4 mức CRITICAL/HIGH/MEDIUM/LOW
- **Reliability Flag**: `is_reliable = true/false` giúp frontend quyết định hiển thị

### 10.3 Active Learning (Feedback System)

- Người dùng báo cáo dự đoán sai qua API feedback
- Lưu trữ feedback với validation chống gian lận
- Tự động trigger retrain khi đạt ngưỡng 50+ samples
- Theo dõi user reputation score

### 10.4 LLM Integration (Tùy chọn)

- Hỗ trợ OpenAI GPT-4, Anthropic Claude, Google Gemini
- Phân tích ảnh thực tế để đưa khuyến nghị cá nhân hóa
- Xem xét mức độ nghiêm trọng, confidence, warnings
- Fallback sang engine tĩnh nếu LLM không khả dụng

### 10.5 Leaf Segmentation (Tùy chọn)

- Tách lá khỏi nền bằng HSV color thresholding
- Morphological operations (open, close) để làm sạch mask
- Cải thiện Grad-CAM bằng cách loại bỏ background focus
- Bật/tắt qua env `USE_LEAF_SEGMENTATION=true`

---

## 11. TRIỂN KHAI (DEPLOYMENT)

### 11.1 Docker Compose

File `docker-compose.yml` định nghĩa:

| Service | Container | Port |
|---------|-----------|------|
| Redis | cardiac-redis | 6379 |
| ML Service | cardiac-ml-service | 8000 |
| Backend | cardiac-backend | 5000 |
| Prometheus | cardiac-prometheus | 9091 |
| Grafana | cardiac-grafana | 3001 |
| Alertmanager | cardiac-alertmanager | 9093 |

**Lưu ý**: Docker compose hiện đang cấu hình cho tên "cardiac" (legacy) nhưng nội dung phục vụ hệ thống tomato disease.

### 11.2 Triển khai thủ công

```bash
# 1. ML Service (Port 7000)
cd ml_service/tomato && python server.py

# 2. Backend (Port 5000)
cd backend && npm start

# 3. Frontend (Port 3000)
cd frontend && npm start
```

### 11.3 Các tùy chọn cloud

| Module | Nền tảng đề xuất |
|--------|-----------------|
| Frontend | Vercel, Netlify, AWS S3 |
| Backend | Heroku, AWS EC2, DigitalOcean |
| ML Service | AWS EC2, Google Cloud Run |
| Database | MongoDB Atlas (đã cloud sẵn) |

---

## 12. ĐÁNH GIÁ TỔNG THỂ VÀ HẠN CHẾ

### 12.1 Điểm mạnh

| # | Điểm mạnh | Chi tiết |
|---|-----------|----------|
| 1 | **Accuracy cao** | 96.44% test accuracy, 4 classes đạt 100% |
| 2 | **Kiến trúc rõ ràng** | Microservices 3 tầng, tách biệt rõ ràng |
| 3 | **Explainable AI** | Grad-CAM 3 cấp độ, giải thích trực quan |
| 4 | **Reliability system** | OOD detection + quality check + calibration |
| 5 | **Đa ngôn ngữ** | Hỗ trợ tiếng Việt toàn bộ giao diện và khuyến nghị |
| 6 | **Monitoring** | Prometheus + Grafana + Alertmanager |
| 7 | **Active Learning** | Feedback system + auto retrain |
| 8 | **Modular & extensible** | Dễ thêm model mới, LLM integration sẵn |
| 9 | **Graceful degradation** | Hệ thống vẫn hoạt động khi DB/heatmap/LLM lỗi |
| 10 | **Docker support** | Triển khai dễ dàng bằng Docker Compose |

### 12.2 Hạn chế và cải tiến tiềm năng

| # | Hạn chế | Đề xuất cải tiến |
|---|---------|-----------------|
| 1 | Dataset nhỏ (3,218 ảnh) | Thu thập thêm ảnh thực tế từ nông dân |
| 2 | Nhầm lẫn Early Blight ↔ Leaf Mold | Thu thập thêm data phân biệt, ensemble model |
| 3 | Chỉ chạy trên CPU tại production | Hỗ trợ GPU inference (CUDA) |
| 4 | Chưa có authentication | Thêm JWT/OAuth2 cho user management |
| 5 | Docker compose có tên legacy "cardiac" | Cần refactor tên container/network |
| 6 | Frontend chưa có unit tests tự động | Thêm React Testing Library tests |
| 7 | Chưa có CI/CD pipeline | Thiết lập GitHub Actions/GitLab CI |
| 8 | Single-model architecture | Xem xét ensemble hoặc Vision Transformer (ViT) |
| 9 | Chưa có mobile app | Phát triển React Native hoặc Flutter app |
| 10 | LLM recommendation chưa mặc định bật | Tích hợp sâu hơn khi API key sẵn sàng |

### 12.3 Kết luận

Dự án "Tomato Disease Detection" là một hệ thống hoàn chỉnh, đầy đủ chức năng từ huấn luyện mô hình (DenseNet121, 96.44% accuracy), suy luận (inference < 3s), giải thích (Grad-CAM), đến triển khai (Docker, 3-tier architecture). Hệ thống có nhiều tính năng nâng cao như OOD detection, confidence calibration, active learning, và LLM integration, cho thấy sự đầu tư kỹ lưỡng vào chất lượng và độ tin cậy của hệ thống AI trong thực tế.

---

**Ngày tạo báo cáo**: 13/05/2026
**Người tạo**: Cascade AI Assistant
**Phiên bản báo cáo**: 1.0
