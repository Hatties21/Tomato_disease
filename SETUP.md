# 🚀 Quick Setup Guide

Hướng dẫn setup nhanh dự án Health Prediction App.

---

## ⚡ Quick Start (5 phút)

### 1. Clone & Install

```bash
# Clone repository
git clone <your-repo-url>
cd Do_An_Tot_Nghiep

# Install all dependencies
npm install
cd backend && npm install && cd ..
cd frontend && npm install && cd ..
```

### 2. Setup Python Environment

```bash
cd ml_service

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

cd ..
```

### 3. Install External Tools

#### Tesseract OCR

**Windows:**
- Download: https://github.com/UB-Mannheim/tesseract/wiki
- Install và thêm vào PATH
- Mặc định: `C:\Program Files\Tesseract-OCR\tesseract.exe`

**macOS:**
```bash
brew install tesseract
```

**Linux:**
```bash
sudo apt-get install tesseract-ocr tesseract-ocr-vie
```

#### Poppler

**Windows:**
- Download: https://github.com/oschwartz10612/poppler-windows/releases
- Giải nén và thêm `bin/` vào PATH

**macOS:**
```bash
brew install poppler
```

**Linux:**
```bash
sudo apt-get install poppler-utils
```

### 4. Configure Paths

Mở `ml_service/extract.py` và cập nhật:

```python
# Windows
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_BIN_PATH = r"C:\poppler-24.08.0\Library\bin"

# macOS/Linux
TESSERACT_PATH = "/usr/local/bin/tesseract"
POPPLER_BIN_PATH = "/usr/local/bin"
```

### 5. Train ML Models

```bash
cd ml_service
python train_all_models.py
# Chờ 10-30 phút...
cd ..
```

### 6. Setup Environment Variables

```bash
# Backend
cp backend/.env.example backend/.env
# Edit backend/.env với config của bạn

# Frontend (optional)
cp frontend/.env.example frontend/.env
```

**Quan trọng**: Đổi `SESSION_SECRET` trong `backend/.env`:

```bash
# Generate random secret
node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```

### 7. Start Services

**Terminal 1: MongoDB**
```bash
mongod
```

**Terminal 2: ML Service (optional)**
```bash
cd ml_service
python server.py
```

**Terminal 3: Backend**
```bash
cd backend
npm start
```

**Terminal 4: Frontend**
```bash
cd frontend
npm start
```

### 8. Create Admin User

```bash
cd backend
node seed-admin.js
# Follow prompts to create admin account
```

### 9. Open Browser

```
http://localhost:3000
```

---

## 📦 What Gets Installed?

### Node.js Packages (~500MB)
- Backend: Express, MongoDB, Socket.io, Multer, etc.
- Frontend: React, Chart.js, Axios, Bootstrap, etc.

### Python Packages (~2GB)
- ML: Scikit-learn, TensorFlow, Pandas, NumPy
- OCR: Pytesseract, PDF2Image, PDFMiner

### ML Models (~100MB)
- 15 trained models in `models/` directory

### Total Disk Space: ~3GB

---

## 🔍 Verify Installation

### Check Node.js
```bash
node --version  # Should be >= 18
npm --version   # Should be >= 9
```

### Check Python
```bash
python --version  # Should be >= 3.9
pip --version     # Should be >= 21
```

### Check MongoDB
```bash
mongod --version  # Should be >= 5.0
```

### Check Tesseract
```bash
tesseract --version
```

### Check Poppler
```bash
pdfinfo -v
```

### Check ML Models
```bash
ls models/
# Should see: diabetes_model.pkl, heart_model.pkl, etc.
```

---

## 🐛 Common Issues

### "Models not available"
```bash
cd ml_service
python train_all_models.py
```

### "MongoDB connection failed"
```bash
# Start MongoDB
mongod

# Or check if already running
ps aux | grep mongod  # macOS/Linux
tasklist | findstr mongod  # Windows
```

### "Port already in use"
```bash
# Kill process on port 5000
# Windows:
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS/Linux:
lsof -ti:5000 | xargs kill -9
```

### "Python not found"
```bash
# Set PYTHON_PATH in backend/.env
PYTHON_PATH=python3
# or
PYTHON_PATH=C:\Python39\python.exe
```

### "OCR returns empty"
```bash
# Check Tesseract
tesseract --version

# Check paths in ml_service/extract.py
```

---

## 📚 Next Steps

1. Read [README.md](README.md) for full documentation
2. Check [API Documentation](README.md#-api-documentation)
3. Explore [ML Models](README.md#-ml-models)
4. See [Troubleshooting](README.md#-troubleshooting)

---

## 💡 Tips

- Use `npm start` from root to run backend + frontend together
- Keep MongoDB running in background
- ML Service is optional - backend can spawn Python directly
- Check logs in `logs/` directory if issues occur
- Use `npm run build` in frontend for production build

---

## 🎯 Development Workflow

```bash
# 1. Start MongoDB (once)
mongod

# 2. Start ML Service (optional, once)
cd ml_service && python server.py

# 3. Start Backend + Frontend (every time)
npm start

# 4. Open browser
# http://localhost:3000
```

---

**Setup complete! Happy coding! 🎉**
