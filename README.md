# 🏥 Hệ thống Hỗ trợ Chẩn đoán & Quản lý Bệnh án

> **Ứng dụng web full-stack** kết hợp AI/ML để hỗ trợ chẩn đoán bệnh, quản lý hồ sơ bệnh án điện tử, và theo dõi sức khỏe theo thời gian thực.

[![Node.js](https://img.shields.io/badge/Node.js-18+-green.svg)](https://nodejs.org/)
[![React](https://img.shields.io/badge/React-19.1-blue.svg)](https://reactjs.org/)
[![Python](https://img.shields.io/badge/Python-3.9+-yellow.svg)](https://python.org/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Latest-green.svg)](https://mongodb.com/)

---

## 📋 Mục lục

- [Tổng quan](#-tổng-quan)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Công nghệ sử dụng](#-công-nghệ-sử-dụng)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Yêu cầu hệ thống](#-yêu-cầu-hệ-thống)
- [Cài đặt](#-cài-đặt)
- [Cấu hình](#-cấu-hình)
- [Chạy ứng dụng](#-chạy-ứng-dụng)
- [Tính năng chính](#-tính-năng-chính)
- [API Documentation](#-api-documentation)
- [ML Models](#-ml-models)
- [Triển khai Production](#-triển-khai-production)
- [Troubleshooting](#-troubleshooting)

---

## 🎯 Tổng quan

Hệ thống được xây dựng để:

- **Bệnh nhân**: Tự đánh giá sức khỏe, nhận kết quả chẩn đoán AI, quản lý lịch sử khám bệnh
- **Bác sĩ**: Review và xác nhận kết quả AI, quản lý bệnh nhân, tư vấn trực tuyến
- **Admin**: Quản lý người dùng, thống kê hệ thống, giám sát hoạt động

### Điểm nổi bật:

✅ **15+ mô hình ML** cho các bệnh khác nhau (tim mạch, tiểu đường, gan, thận, tâm thần...)  
✅ **Advanced Cardiopulmonary Diagnosis** - Chẩn đoán tim phổi tiên tiến với multi-modal AI  
✅ **Explainable AI** - Grad-CAM heatmaps, SHAP values, pathophysiology explanations  
✅ **Clinical Risk Scores** - Framingham, TIMI, GRACE, CHA2DS2-VASc  
✅ **Temporal Analysis** - Theo dõi tiến triển bệnh qua thời gian  
✅ **Comorbidity Detection** - Phát hiện bệnh đồng mắc dựa trên sinh lý bệnh  
✅ **OCR thông minh** - Tự động trích xuất dữ liệu từ hồ sơ bệnh án PDF/ảnh  
✅ **Real-time notifications** - Thông báo tức thời qua Socket.io  
✅ **Modern UI** - Giao diện đẹp với Glassmorphism, animations, dark mode ready  
✅ **Export Excel** - Xuất báo cáo chi tiết  
✅ **Multi-role system** - Phân quyền rõ ràng (Patient/Doctor/Admin)

---

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                          │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  React Frontend (Port 3000)                          │   │
│  │  - React Router, Axios, Chart.js                     │   │
│  │  - Socket.io Client (Real-time)                      │   │
│  │  - Modern UI Components                              │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↕ HTTP/WebSocket
┌─────────────────────────────────────────────────────────────┐
│                      APPLICATION LAYER                       │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Node.js Backend (Port 5000)                         │   │
│  │  - Express 5 + Session Auth                          │   │
│  │  - Socket.io Server                                  │   │
│  │  - File Upload (Multer)                              │   │
│  │  - Excel Export (ExcelJS)                            │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                    ↕ HTTP/Spawn              ↕ MongoDB
┌──────────────────────────┐    ┌────────────────────────────┐
│   ML SERVICE LAYER       │    │     DATABASE LAYER         │
│  ┌────────────────────┐  │    │  ┌──────────────────────┐ │
│  │ Python ML Service  │  │    │  │  MongoDB             │ │
│  │ (Port 7000)        │  │    │  │  - Users             │ │
│  │ - Flask API        │  │    │  │  - Predictions       │ │
│  │ - 15+ ML Models    │  │    │  │  - Consultations     │ │
│  │ - OCR Engine       │  │    │  │  - Notifications     │ │
│  │ - Field Parser     │  │    │  │  - Documents         │ │
│  └────────────────────┘  │    │  └──────────────────────┘ │
└──────────────────────────┘    └────────────────────────────┘
```

### Luồng dữ liệu:

1. **User Input** → Frontend gửi request
2. **Backend** → Xác thực, xử lý logic
3. **ML Service** → Dự đoán bệnh (HTTP hoặc Spawn)
4. **Database** → Lưu trữ kết quả
5. **Socket.io** → Push notification real-time
6. **Frontend** → Hiển thị kết quả

---

## 💻 Công nghệ sử dụng

### Frontend
| Công nghệ | Version | Mục đích |
|-----------|---------|----------|
| React | 19.1 | UI Framework |
| React Router | 7.6 | Routing |
| Axios | 1.10 | HTTP Client |
| Chart.js | 4.5 | Biểu đồ |
| Socket.io Client | 4.8 | Real-time |
| Bootstrap | 5.3 | CSS Framework |

### Backend
| Công nghệ | Version | Mục đích |
|-----------|---------|----------|
| Node.js | 18+ | Runtime |
| Express | 5.1 | Web Framework |
| MongoDB | Latest | Database |
| Mongoose | 8.16 | ODM |
| Socket.io | 4.8 | WebSocket |
| Multer | 2.0 | File Upload |
| ExcelJS | 4.4 | Excel Export |
| Bcrypt | 6.0 | Password Hash |

### ML Service
| Công nghệ | Version | Mục đích |
|-----------|---------|----------|
| Python | 3.9+ | Runtime |
| Flask | Latest | API Server |
| Scikit-learn | Latest | ML Models |
| TensorFlow | Latest | Deep Learning |
| Pandas | Latest | Data Processing |
| NumPy | Latest | Numerical Computing |
| Pytesseract | Latest | OCR |
| PDF2Image | Latest | PDF Processing |

---

## 📁 Cấu trúc thư mục

```
Do_An_Tot_Nghiep/
│
├── frontend/                    # React Frontend
│   ├── public/                  # Static files
│   ├── src/
│   │   ├── components/          # Reusable components
│   │   │   └── Header.js        # Navigation header
│   │   ├── pages/               # Page components
│   │   │   ├── Login.js         # Đăng nhập
│   │   │   ├── Register.js      # Đăng ký
│   │   │   ├── Dashboard.js     # Trang chủ bệnh nhân
│   │   │   ├── Result.js        # Kết quả chẩn đoán
│   │   │   ├── History.js       # Lịch sử
│   │   │   ├── Profile.js       # Thông tin cá nhân
│   │   │   ├── ChangePassword.js # Đổi mật khẩu
│   │   │   ├── Records.js       # Upload hồ sơ
│   │   │   ├── PatientMyPredictions.js # Chẩn đoán của tôi
│   │   │   ├── PatientConsultations.js # Tư vấn (bệnh nhân)
│   │   │   ├── DoctorDashboard.js      # Dashboard bác sĩ
│   │   │   ├── DoctorReviewPrediction.js # Review chẩn đoán
│   │   │   ├── DoctorConsultations.js  # Tư vấn (bác sĩ)
│   │   │   └── AdminDashboard.js       # Dashboard admin
│   │   ├── services/
│   │   │   └── api.js           # Axios instance
│   │   ├── styles/
│   │   │   ├── modern-theme.css # Modern design system
│   │   │   └── glassmorphism-auth.css # Auth pages style
│   │   ├── App.js               # Main app component
│   │   └── index.js             # Entry point
│   └── package.json
│
├── backend/                     # Node.js Backend
│   ├── uploads/                 # Uploaded files (auto-created)
│   ├── tmp/                     # Temporary files
│   ├── server.js                # Main server file
│   ├── seed-admin.js            # Create admin user
│   ├── .env                     # Environment variables
│   └── package.json
│
├── ml_service/                  # Python ML Service
│   ├── train_model/             # Training scripts
│   ├── file_xu_li/              # Data processing
│   ├── .venv/                   # Python virtual environment
│   ├── server.py                # Flask API server
│   ├── predict.py               # Prediction engine
│   ├── extract.py               # OCR engine
│   ├── parse_fields.py          # Field parser
│   ├── preprocessing.py         # Data preprocessing
│   ├── train_all_models.py      # Train all models
│   ├── config.py                # Configuration
│   ├── models.py                # Model definitions
│   ├── requirements.txt         # Python dependencies
│   └── README.md
│
├── models/                      # Trained ML models (auto-created)
│   ├── diabetes_model.pkl
│   ├── heart_model.pkl
│   ├── liver_model.pkl
│   ├── lung_model.keras
│   └── ... (15+ models)
│
├── data/                        # Training datasets
│   ├── diabetes.csv
│   ├── heart.csv
│   ├── kidney_disease.csv
│   ├── mental_health_data.csv
│   └── ... (more datasets)
│
├── logs/                        # Application logs
│   └── ml_service.log
│
├── package.json                 # Root package.json
└── README.md                    # This file
```

---

## ⚙️ Yêu cầu hệ thống

### Phần mềm bắt buộc:

- **Node.js** ≥ 18.0.0
- **npm** ≥ 9.0.0
- **Python** ≥ 3.9.0
- **MongoDB** ≥ 5.0
- **Tesseract OCR** (cho OCR)
- **Poppler** (cho PDF processing)

### Hệ điều hành:

- ✅ Windows 10/11
- ✅ macOS 12+
- ✅ Linux (Ubuntu 20.04+)

### Phần cứng khuyến nghị:

- **RAM**: ≥ 8GB (16GB recommended)
- **CPU**: 4 cores+
- **Disk**: ≥ 10GB free space
- **GPU**: Optional (cho training models nhanh hơn)

---

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone <repository-url>
cd Do_An_Tot_Nghiep
```

### 2. Cài đặt Node.js dependencies

```bash
# Root dependencies
npm install

# Backend dependencies
cd backend
npm install
cd ..

# Frontend dependencies
cd frontend
npm install
cd ..
```

### 3. Cài đặt Python dependencies

```bash
cd ml_service

# Tạo virtual environment (khuyến nghị)
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Cài đặt packages
pip install -r requirements.txt

cd ..
```

### 4. Cài đặt Tesseract OCR

#### Windows:
```bash
# Download từ: https://github.com/UB-Mannheim/tesseract/wiki
# Cài đặt và thêm vào PATH
# Mặc định: C:\Program Files\Tesseract-OCR\tesseract.exe
```

#### macOS:
```bash
brew install tesseract
```

#### Linux:
```bash
sudo apt-get install tesseract-ocr
sudo apt-get install tesseract-ocr-vie  # Vietnamese language pack
```

### 5. Cài đặt Poppler

#### Windows:
```bash
# Download từ: https://github.com/oschwartz10612/poppler-windows/releases
# Giải nén và thêm bin/ vào PATH
```

#### macOS:
```bash
brew install poppler
```

#### Linux:
```bash
sudo apt-get install poppler-utils
```

### 6. Cấu hình đường dẫn OCR

Mở `ml_service/extract.py` và cập nhật:

```python
# Windows example:
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_BIN_PATH = r"C:\poppler-24.08.0\Library\bin"

# macOS/Linux example:
TESSERACT_PATH = "/usr/local/bin/tesseract"
POPPLER_BIN_PATH = "/usr/local/bin"
```

### 7. Train ML models

```bash
cd ml_service
python train_all_models.py
cd ..
```

**Lưu ý**: Training có thể mất 10-30 phút tùy máy. Kết quả sẽ lưu trong `models/`.

---

## 🔧 Cấu hình

### Backend Configuration

Tạo file `backend/.env`:

```env
# Server
PORT=5000
NODE_ENV=development

# Database
MONGO_URI=mongodb://localhost:27017/health_app

# Session
SESSION_SECRET=your-super-secret-key-min-32-characters-long

# Frontend URL (for CORS)
FRONTEND_URL=http://localhost:3000

# ML Service
ML_SERVICE_URL=http://localhost:7000
ML_SERVICE_TIMEOUT=60000

# Python Path (for spawn fallback)
PYTHON_PATH=python
```

### Frontend Configuration

Tạo file `frontend/.env` (optional):

```env
REACT_APP_API_URL=http://localhost:5000
```

### ML Service Configuration

File `ml_service/config.py` đã có sẵn, có thể tùy chỉnh:

```python
# Model paths
MODEL_DIR = "../models"

# Prediction thresholds
THRESHOLD_HIGH = 70
THRESHOLD_MEDIUM = 40

# OCR settings
OCR_LANGUAGE = "vie"  # Vietnamese
OCR_DPI = 300
```

---

## ▶️ Chạy ứng dụng

### Cách 1: Chạy từng service riêng (Recommended)

#### Terminal 1: MongoDB
```bash
# Đảm bảo MongoDB đang chạy
mongod
```

#### Terminal 2: ML Service (Optional - cho HTTP mode)
```bash
cd ml_service
python server.py
# Running on http://localhost:7000
```

#### Terminal 3: Backend
```bash
cd backend
npm start
# Server running on http://localhost:5000
```

#### Terminal 4: Frontend
```bash
cd frontend
npm start
# App running on http://localhost:3000
```

### Cách 2: Chạy song song (Backend + Frontend)

```bash
# Từ root directory
npm start
```

**Lưu ý**: Vẫn cần chạy MongoDB và ML Service riêng.

### Cách 3: Chạy với Docker (Coming soon)

```bash
docker-compose up
```

---

## 🎨 Tính năng chính

### 1. Quản lý người dùng

#### Đăng ký & Đăng nhập
- ✅ Đăng ký với 3 vai trò: Patient, Doctor, Admin
- ✅ Xác thực session-based
- ✅ Glassmorphism UI design
- ✅ Password strength validation

#### Phân quyền
- **Patient**: Tự chẩn đoán, xem lịch sử, tư vấn
- **Doctor**: Review chẩn đoán, quản lý bệnh nhân, tư vấn
- **Admin**: Quản lý users, thống kê hệ thống

### 2. Chẩn đoán AI

#### Nhập liệu thủ công
- Form nhập chỉ số sức khỏe
- Validation real-time
- Auto-calculate BMI
- Mental health questionnaires (PHQ-9, GAD-7, MDQ, ASRS)

#### Upload hồ sơ bệnh án
- Upload PDF/JPG/PNG
- OCR tự động trích xuất text
- Parse 60+ medical fields
- Edit trước khi chẩn đoán

#### Kết quả chẩn đoán
- 15+ bệnh được dự đoán
- Xác suất mắc bệnh (%)
- Phân loại nguy cơ (Thấp/Trung bình/Cao)
- Gợi ý điều trị
- Biểu đồ trực quan
- Export Excel

### 3. Quản lý hồ sơ

#### Lịch sử chẩn đoán
- Xem tất cả chẩn đoán
- Filter theo ngày, trạng thái
- Chi tiết từng lần khám
- Export Excel

#### Hồ sơ bệnh án
- Upload documents
- OCR preview
- Parsed fields table
- Diagnose from records

### 4. Tư vấn trực tuyến

#### Bệnh nhân
- Gửi yêu cầu tư vấn
- Đính kèm chẩn đoán
- Theo dõi trạng thái
- Nhận phản hồi từ bác sĩ

#### Bác sĩ
- Xem danh sách tư vấn
- Filter theo urgency
- Trả lời tư vấn
- Gợi ý hành động

### 5. Dashboard & Analytics

#### Patient Dashboard
- Tổng quan sức khỏe
- Biểu đồ xu hướng
- Chẩn đoán gần đây
- Quick actions

#### Doctor Dashboard
- Pending reviews
- Patient statistics
- Performance metrics
- Recent activities

#### Admin Dashboard
- User management
- System statistics
- Activity logs
- Verify doctors

### 6. Real-time Notifications

- ✅ Socket.io integration
- ✅ Unread count badge
- ✅ Mark as read
- ✅ Notification types:
  - New diagnosis
  - Doctor review
  - Consultation response
  - System alerts

### 7. Modern UI/UX

- ✅ Responsive design
- ✅ Glassmorphism effects
- ✅ Smooth animations
- ✅ Modern color scheme
- ✅ Loading states
- ✅ Empty states
- ✅ Error handling
- ✅ Toast notifications

---

## 📡 API Documentation

### Authentication

```http
POST /api/register
POST /api/login
POST /api/logout
GET  /api/me
```

### Predictions

#### Basic Mode (Legacy)
```http
POST /api/predict                 # Simple prediction
GET  /api/predictions             # Get all predictions
GET  /api/predictions/:id         # Get specific prediction
POST /api/export-excel            # Export to Excel
```

#### Advanced Mode (v2.0) 🆕
```http
POST /api/diagnose/advanced       # Multi-modal prediction with explainability
```

**Features:**
- Multi-modal inputs (X-ray + ECG + Clinical data)
- Grad-CAM heatmaps for lung diseases
- SHAP explanations for cardiac risk
- Clinical risk scores (Framingham, TIMI, GRACE, CHA2DS2-VASc)
- Comorbidity detection with pathophysiology
- Urgency classification (Life-threatening/Urgent/Routine)
- Treatment recommendations

### Temporal Analysis 🆕

```http
GET  /api/temporal/compare/:patientId           # Compare serial studies
GET  /api/temporal/trends/:patientId            # Disease progression trends
GET  /api/temporal/report/:patientId            # Longitudinal report
```

### Records

```http
POST /records/upload
POST /records/parse
POST /records/diagnose
```

### Doctor

```http
GET  /api/doctor/dashboard
GET  /api/doctor/pending-reviews
GET  /api/doctor/prediction/:id
POST /api/doctor/review-prediction/:id          # Extended with explainability review 🆕
GET  /api/doctor/consultations
POST /api/doctor/respond-consultation/:id
```

### Admin & Monitoring 🆕

```http
GET  /api/admin/dashboard
GET  /api/admin/users
PUT  /api/admin/users/:id
DELETE /api/admin/users/:id
POST /api/admin/verify-doctor/:id
GET  /api/admin/performance-metrics             # Performance monitoring 🆕
GET  /api/admin/system-health                   # System health check 🆕
```

### Notifications

```http
GET  /api/notifications
GET  /api/notifications/unread-count
PUT  /api/notifications/:id/read
PUT  /api/notifications/mark-all-read
```

### 📚 Detailed API Documentation

For complete API documentation with request/response examples:
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Migration Guide](docs/MIGRATION_GUIDE.md) - Upgrade from v1.0 to v2.0

---

## 🤖 ML Models

### 🎉 Models Sẵn Sàng (Trained & Ready)

Hệ thống đã có **2 models chính** cho chẩn đoán X-quang phổi:

#### 1. Detection Model - YOLOv8n ✅

**File**: `models/lung_detection_yolov8_colab.pt` (6.2 MB)

| Metric | Value | Status |
|--------|-------|--------|
| **mAP@0.5** | 55.85% | ✅ Tốt |
| **Recall** | 62.31% | ✅ Rất tốt (ít bỏ sót) |
| **Precision** | 55.52% | ✅ Khá tốt |
| **Speed** | 147 FPS | ✅ Real-time |
| **Inference Time** | ~6.8ms/image | ✅ Cực nhanh |

**Trained on**: RSNA Pneumonia (6,012 images, 9,544 bounding boxes)  
**Training time**: 54 phút (Google Colab GPU T4)  
**Purpose**: Phát hiện và khoanh vùng bất thường trên phổi

**Quick Test**:
```bash
yolo detect predict \
    model=models/lung_detection_yolov8_colab.pt \
    source=path/to/xray.png \
    save=True \
    conf=0.25
```

#### 2. Classification Model - DenseNet121 ✅

**File**: `models/chest_xray_classification_densenet121.pth` (27.17 MB)

| Metric | Value |
|--------|-------|
| **Architecture** | DenseNet121 |
| **Parameters** | 6.97M |
| **Classes** | 14 diseases |
| **Type** | Multi-label |
| **Pretrained** | ImageNet |

**14 Disease Classes**:
1. Atelectasis (Xẹp phổi)
2. Cardiomegaly (Tim to)
3. Effusion (Tràn dịch màng phổi)
4. Infiltration (Thâm nhiễm)
5. Mass (Khối u)
6. Nodule (Nốt)
7. Pneumonia (Viêm phổi)
8. Pneumothorax (Tràn khí màng phổi)
9. Consolidation (Đông đặc)
10. Edema (Phù phổi)
11. Emphysema (Khí phế thũng)
12. Fibrosis (Xơ phổi)
13. Pleural_Thickening (Dày màng phổi)
14. Hernia (Thoát vị)

**Quick Test**:
```python
import torch
from torchvision import models, transforms
from PIL import Image

# Load model
checkpoint = torch.load('models/chest_xray_classification_densenet121.pth')
model = models.densenet121()
model.classifier = torch.nn.Sequential(
    torch.nn.Linear(1024, 14),
    torch.nn.Sigmoid()
)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Predict
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

image = Image.open('xray.png').convert('RGB')
image_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    outputs = model(image_tensor)

# Results
for name, prob in zip(checkpoint['class_names'], outputs[0]):
    if prob > 0.5:
        print(f"{name}: {prob:.2%}")
```

#### 3. Integrated System - DrAid Complete 🚀

Kết hợp cả 2 models để có hệ thống chẩn đoán hoàn chỉnh:

```python
from ultralytics import YOLO
import torch

# Load both models
detection_model = YOLO('models/lung_detection_yolov8_colab.pt')
classification_model = load_classification_model(
    'models/chest_xray_classification_densenet121.pth'
)

def diagnose_xray(image_path):
    # 1. Detection - Khoanh vùng bất thường
    detections = detection_model.predict(image_path, conf=0.25)
    
    # 2. Classification - Phân loại bệnh
    diseases = predict_diseases(classification_model, image_path)
    
    # 3. Tính priority score (triage)
    priority_score = calculate_priority(diseases)
    
    # 4. Color-coded warning
    status = 'abnormal' if diseases else 'normal'
    color = 'red' if diseases else 'green'
    
    return {
        'status': status,
        'color': color,
        'detections': detections,
        'diseases': diseases,
        'priority': priority_score
    }
```

**System Performance**:
- Total inference time: ~60-80ms
- Throughput: ~12-15 images/sec
- Real-time capable: ✅ Yes
- Memory usage: ~500MB

**Documentation**:
- [Training Results](COLAB_TRAINING_SUCCESS.md) - Detection model details
- [Classification Model](PRETRAINED_CLASSIFICATION_MODEL.md) - Classification model info
- [Complete System](COMPLETE_SYSTEM_READY.md) - Full system overview
- [Training Guide](GOOGLE_COLAB_TRAINING_GUIDE.md) - How to train on Colab

---

### Danh sách models khác:

| Model | Dataset | Algorithm | Accuracy |
|-------|---------|-----------|----------|
| Diabetes | diabetes.csv | Random Forest | ~85% |
| Heart Disease | heart.csv | Logistic Regression | ~82% |
| Liver Disease | ILPD.csv | SVM | ~78% |
| Kidney Disease | kidney_disease.csv | Random Forest | ~95% |
| Stroke | stroke-data.csv | XGBoost | ~80% |
| Hypertension | hypertension.csv | Random Forest | ~83% |
| Gout | gout.csv | Logistic Regression | ~79% |
| Thyroid | thyroidDF.csv | Random Forest | ~92% |
| Anemia | cbc_data.csv | Random Forest | ~86% |
| Depression | mental_health.csv | Logistic Regression | ~81% |
| Anxiety | mental_health.csv | Random Forest | ~79% |
| Bipolar | bipolar_adhd.csv | SVM | ~77% |
| ADHD | bipolar_adhd.csv | Random Forest | ~75% |

### Training process:

```bash
cd ml_service
python train_all_models.py
```

Output:
```
Training diabetes model...
✓ Diabetes model saved (accuracy: 85.2%)

Training heart model...
✓ Heart model saved (accuracy: 82.1%)

...

All models trained successfully!
Total time: 15m 32s
```

### Model files:

Mỗi model có 3 files:
- `{disease}_model.pkl` - Trained model
- `{disease}_scaler.pkl` - Feature scaler
- `{disease}_features.pkl` - Feature names

---

## 🚢 Triển khai Production

### 1. Environment Variables

```env
NODE_ENV=production
PORT=5000
MONGO_URI=mongodb+srv://user:pass@cluster.mongodb.net/health_app
SESSION_SECRET=<strong-random-secret-64-chars>
FRONTEND_URL=https://yourdomain.com
ML_SERVICE_URL=https://ml.yourdomain.com
```

### 2. Build Frontend

```bash
cd frontend
npm run build
# Output: build/
```

### 3. Serve Frontend

Option 1: Serve from backend
```javascript
// backend/server.js
app.use(express.static(path.join(__dirname, '../frontend/build')));
```

Option 2: Deploy to CDN (Vercel, Netlify)

### 4. Security Checklist

- ✅ Set strong `SESSION_SECRET`
- ✅ Enable HTTPS
- ✅ Configure CORS properly
- ✅ Set `secure: true` for cookies
- ✅ Enable `trust proxy` if behind reverse proxy
- ✅ Rate limiting
- ✅ Input validation
- ✅ SQL injection prevention (Mongoose handles this)
- ✅ XSS protection
- ✅ CSRF protection

### 5. Performance Optimization

- ✅ Enable gzip compression
- ✅ Cache static assets
- ✅ Use CDN for frontend
- ✅ Database indexing
- ✅ Connection pooling
- ✅ Load balancing

### 6. Monitoring

- ✅ Application logs
- ✅ Error tracking (Sentry)
- ✅ Performance monitoring (New Relic)
- ✅ Uptime monitoring
- ✅ Database monitoring

---

## 🐛 Troubleshooting

### ML Service Issues

#### "Models not available"
```bash
# Solution: Train models
cd ml_service
python train_all_models.py
```

#### "OCR returns empty string"
```bash
# Check Tesseract installation
tesseract --version

# Check Poppler installation
pdfinfo -v

# Update paths in ml_service/extract.py
```

#### "Module not found"
```bash
# Reinstall Python dependencies
pip install -r requirements.txt
```

### Backend Issues

#### "MongoDB connection failed"
```bash
# Check MongoDB is running
mongod --version

# Check connection string in .env
MONGO_URI=mongodb://localhost:27017/health_app
```

#### "Session not persisting"
```bash
# Check SESSION_SECRET is set
# Check cookie settings for HTTPS
```

#### "Socket.io not connecting"
```bash
# Check CORS settings
# Check FRONTEND_URL matches client origin
```

### Frontend Issues

#### "API calls failing"
```bash
# Check backend is running
# Check REACT_APP_API_URL in .env
# Check CORS configuration
```

#### "Build fails"
```bash
# Clear cache
rm -rf node_modules package-lock.json
npm install
npm run build
```

### Common Errors

#### Error: "Cannot find module"
```bash
npm install
```

#### Error: "Port already in use"
```bash
# Kill process on port
# Windows:
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS/Linux:
lsof -ti:5000 | xargs kill -9
```

#### Error: "Python not found"
```bash
# Set PYTHON_PATH in backend/.env
PYTHON_PATH=python3
# or
PYTHON_PATH=C:\Python39\python.exe
```

---

## 📚 Tài liệu bổ sung

- [Backend API Documentation](backend/README.md)
- [ML Service Documentation](ml_service/README.md)
- [Frontend Components](frontend/README.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Contributing Guide](docs/CONTRIBUTING.md)

---

## 👥 Team

- **Developer**: [Your Name]
- **Advisor**: [Advisor Name]
- **Institution**: [University Name]

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset sources: Kaggle, UCI ML Repository
- Icons: Bootstrap Icons
- UI Inspiration: Modern healthcare dashboards
- ML Libraries: Scikit-learn, TensorFlow

---

## 📞 Support

Nếu gặp vấn đề, vui lòng:

1. Kiểm tra [Troubleshooting](#-troubleshooting)
2. Xem [Issues](https://github.com/your-repo/issues)
3. Liên hệ: your-email@example.com

---

**Made with ❤️ for better healthcare**
