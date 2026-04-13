# 🚀 Quick Start - Train Late Fusion MLP trên Google Colab

Hướng dẫn nhanh để train model trong 5 phút!

---

## Bước 1: Mở Google Colab

1. Truy cập: https://colab.research.google.com/
2. File > New notebook
3. Runtime > Change runtime type > **GPU** (T4)

---

## Bước 2: Copy-Paste Code Cells

### Cell 1: Check GPU
```python
import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

### Cell 2: Load Data Từ Google Drive (Recommended)
```python
from google.colab import drive
drive.mount('/content/drive')

!mkdir -p data/fusion_features/prepared

# Đường dẫn đến files trong Drive của bạn
DRIVE_PATH = '/content/drive/MyDrive/cardiac_risk_models/datasets'

!cp "{DRIVE_PATH}/train_features.h5" data/fusion_features/prepared/train_fusion.h5
!cp "{DRIVE_PATH}/val_features.h5" data/fusion_features/prepared/val_fusion.h5
!cp "{DRIVE_PATH}/test_features.h5" data/fusion_features/prepared/test_fusion.h5

print("✅ Files loaded from Drive!")
!ls -lh data/fusion_features/prepared/
```

### Cell 2 (Alternative): Upload Từ Local
```python
from google.colab import files
import os

!mkdir -p data/fusion_features/prepared

print("Upload train_fusion.h5...")
uploaded = files.upload()
!mv train_features.h5 data/fusion_features/prepared/train_fusion.h5

print("Upload val_fusion.h5...")
uploaded = files.upload()
!mv val_features.h5 data/fusion_features/prepared/val_fusion.h5

print("Upload test_fusion.h5...")
uploaded = files.upload()
!mv test_features.h5 data/fusion_features/prepared/test_fusion.h5
```

### Cell 3: Install Dependencies
```python
!pip install -q h5py matplotlib seaborn tqdm
```

### Cell 4-5: Create Model Files
Copy code từ file `COLAB_TRAINING_GUIDE.md` (Cell 4 và Cell 5)

### Cell 6-7: Load Data & Create Model
Copy code từ file `COLAB_TRAINING_GUIDE.md` (Cell 6 và Cell 7)

### Cell 8: Train!
```python
trainer.train(num_epochs=10, learning_rate=1e-4, patience=10)
```

### Cell 9: Download Model
```python
from google.colab import files
!zip -r fusion_mlp_trained.zip models/fusion_mlp/
files.download('fusion_mlp_trained.zip')
```

---

## ⏱️ Timeline

- Upload data: 2-3 phút
- Setup: 1 phút
- Training: 2-3 giờ (GPU T4)
- Download: 1 phút

**Tổng**: ~3 giờ

---

## 💡 Pro Tips

1. **Colab timeout?** → Save to Drive mỗi epoch
2. **Out of memory?** → Giảm batch_size = 16
3. **Training chậm?** → Verify GPU enabled

---

Xem hướng dẫn chi tiết tại: `COLAB_TRAINING_GUIDE.md`
