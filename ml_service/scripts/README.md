# Feature Extraction Scripts for Late Fusion

Scripts để extract features từ trained branch models và prepare dataset cho Late Fusion MLP training.

---

## 📋 Overview

Late Fusion approach cần extract 256-dim feature vectors từ mỗi branch model:
- **X-ray branch**: Features từ penultimate layer
- **Tabular branch**: Embedding features
- **ECG branch**: Attention context vector

Các features này được concatenate thành 768-dim vector, thêm 3-dim modality masks, tạo thành 771-dim input cho fusion MLP.

---

## 🚀 Quick Start

### Step 1: Extract Features

```bash
cd ml_service
python scripts/extract_features.py
```

**Output:**
- `data/fusion_features/train_features.h5`
- `data/fusion_features/val_features.h5`
- `data/fusion_features/test_features.h5`

**Time:** ~2-4 hours (depends on dataset size)

### Step 2: Verify Features

```bash
python scripts/verify_features.py
```

**Checks:**
- File existence and format
- Feature dimensions (256 per modality)
- Data types and ranges
- No NaN or Inf values
- Label validity

### Step 3: Prepare Fusion Dataset

```bash
python scripts/prepare_fusion_dataset.py
```

**Output:**
- `data/fusion_features/prepared/train_fusion.h5`
- `data/fusion_features/prepared/val_fusion.h5`
- `data/fusion_features/prepared/test_fusion.h5`
- `data/fusion_features/prepared/visualizations/` (plots)

**Features:**
- Concatenates all modality features (768-dim)
- Adds modality masks (3-dim)
- Final input: 771-dim
- Creates visualizations

---

## 📊 Data Format

### Extracted Features (Step 1)

**File:** `{split}_features.h5`

**Datasets:**
- `xray_features`: (N, 256) float32
- `tabular_features`: (N, 256) float32
- `ecg_features`: (N, 256) float32
- `modality_masks`: (N, 3) float32 - Binary masks (0 or 1)
- `labels`: (N,) int32 - Risk categories (0-3)
- `patient_ids`: (N,) string - Patient identifiers

**Attributes:**
- `split`: 'train', 'val', or 'test'
- `num_samples`: Number of samples
- `feature_dim`: 256
- `num_modalities`: 3

### Prepared Fusion Dataset (Step 3)

**File:** `{split}_fusion.h5`

**Datasets:**
- `features`: (N, 771) float32 - Concatenated features + masks
- `labels`: (N,) int32 - Risk categories (0-3)
- `patient_ids`: (N,) string - Patient identifiers

**Attributes:**
- `split`: 'train', 'val', or 'test'
- `num_samples`: Number of samples
- `feature_dim`: 771
- `num_classes`: 4

---

## 🔧 Script Details

### 1. extract_features.py

**Purpose:** Extract 256-dim features from trained branch models

**Key Functions:**
- `FeatureExtractor.extract_xray_features()` - Extract from X-ray model
- `FeatureExtractor.extract_tabular_features()` - Extract from tabular model
- `FeatureExtractor.extract_ecg_features()` - Extract from ECG model
- `FeatureExtractor.extract_from_dataset()` - Process entire dataset

**Configuration:**
- Modify `dataset_info` dict to point to your datasets
- Adjust `num_samples` for testing (default: 100 placeholder)

**Note:** Current implementation uses placeholder data. You need to:
1. Modify branch models to expose feature extraction
2. Load actual datasets (ChestX-ray14, UCI Heart Disease, PTB-XL)
3. Implement proper feature extraction logic

### 2. verify_features.py

**Purpose:** Verify integrity of extracted features

**Checks:**
- ✅ File existence
- ✅ Required datasets present
- ✅ Consistent sample counts
- ✅ Correct feature dimensions (256 per modality)
- ✅ Valid data types
- ✅ No NaN or Inf values
- ✅ Valid label range (0-3)
- ✅ Binary modality masks (0 or 1)
- ✅ Feature statistics

**Exit Codes:**
- 0: All files valid
- 1: Some files invalid

### 3. prepare_fusion_dataset.py

**Purpose:** Prepare final fusion dataset for MLP training

**Key Functions:**
- `FusionDatasetPreparer.load_features()` - Load extracted features
- `FusionDatasetPreparer.concatenate_features()` - Concatenate to 771-dim
- `FusionDatasetPreparer.analyze_dataset()` - Print statistics
- `FusionDatasetPreparer.visualize_features()` - Create plots
- `FusionDatasetPreparer.save_fusion_dataset()` - Save prepared data

**Visualizations Created:**
- `{split}_label_distribution.png` - Bar chart of risk categories
- `{split}_modality_availability.png` - Bar chart of modality counts
- `{split}_feature_distributions.png` - Histograms of feature means

---

## 📈 Expected Dataset Statistics

### Training Set (Example)
- **Total samples**: ~1000-5000
- **Label distribution**:
  - Low (0): 25-30%
  - Medium (1): 30-35%
  - High (2): 25-30%
  - Critical (3): 10-15%
- **Modality availability**:
  - X-ray: 80-90%
  - Tabular: 90-95%
  - ECG: 70-80%

### Validation Set
- ~20% of training set size
- Similar distribution to training

### Test Set
- ~20% of training set size
- Similar distribution to training

---

## 🐛 Troubleshooting

### Issue 1: "Features directory not found"
**Solution:** Run `extract_features.py` first

### Issue 2: "Model file not found"
**Solution:** Ensure trained models exist in `models/` directory

### Issue 3: "Feature dimensions mismatch"
**Solution:** Check branch model implementations - should output 256-dim features

### Issue 4: "Memory error during extraction"
**Solution:** 
- Process dataset in batches
- Reduce batch size
- Use machine with more RAM

### Issue 5: "NaN values in features"
**Solution:**
- Check input data quality
- Verify model preprocessing
- Add NaN handling in extraction code

---

## 🔄 Workflow

```
1. Train Branch Models (Phase 1)
   ↓
2. Extract Features (extract_features.py)
   ↓
3. Verify Features (verify_features.py)
   ↓
4. Prepare Fusion Dataset (prepare_fusion_dataset.py)
   ↓
5. Train Fusion MLP (train_fusion_mlp.py)
   ↓
6. Evaluate and Compare (evaluate_fusion_mlp.py)
   ↓
7. Integrate into Pipeline
```

---

## 🎓 Training Late Fusion MLP

### Step 4: Train Fusion MLP

**Option A: Local Training (GPU/CPU)**
```bash
python scripts/train_fusion_mlp.py
```

**Option B: Google Colab Training (Recommended)**
📓 **[Google Colab Training Guide](../../.kiro/specs/multimodal-cardiac-risk-assessment/COLAB_TRAINING_GUIDE.md)**

Hướng dẫn chi tiết để train trên Google Colab với GPU miễn phí:
- ⚡ Nhanh hơn: 2-3 giờ (vs 8-12 giờ CPU)
- 💰 Miễn phí: Colab free tier
- 📦 Dễ dàng: Upload data và chạy
- 🔄 Auto-save: Checkpoint mỗi epoch

Quick start: [COLAB_QUICK_START.md](../notebooks/COLAB_QUICK_START.md)

**Training Strategy:**

**Phase 1: Train MLP with Frozen Branches (10 epochs)**
- Freeze all branch models
- Train only fusion MLP
- Learning rate: 1e-4
- Optimizer: Adam
- Monitor validation loss

**Phase 2: Fine-tune End-to-End (20 epochs)**
- Unfreeze branch models (in production)
- Fine-tune entire network
- Learning rate: 1e-5 (lower)
- Early stopping with patience=10
- ReduceLROnPlateau scheduler

**Loss Function:**
```python
total_loss = 0.7 * CrossEntropyLoss + 0.3 * MSELoss
```
- Classification loss: Predict risk category (Low/Medium/High/Critical)
- Regression loss: Predict risk score (0-1)

**Output:**
- `models/fusion_mlp/fusion_mlp_model.pth` - Best model
- `models/fusion_mlp/checkpoint_latest.pth` - Latest checkpoint
- `models/fusion_mlp/phase1_complete.pth` - Phase 1 checkpoint
- `models/fusion_mlp/training_curves.png` - Training plots
- `models/fusion_mlp/training_history.json` - Metrics history
- `models/fusion_mlp/config.json` - Training configuration

**Expected Training Time:**
- GPU: 2-3 hours
- CPU: 8-12 hours

**Expected Performance:**
- Validation Accuracy: > 75%
- Validation Loss: < 0.5
- AUC: > 0.85 (target)

### Monitoring Training

The training script provides:
- Real-time progress bars
- Epoch-by-epoch metrics
- Automatic checkpointing
- Early stopping
- Learning rate scheduling
- Training curve visualization

**Training Curves Include:**
- Total loss (train/val)
- Accuracy (train/val)
- Classification loss (train/val)
- Regression loss (train/val)
- Learning rate schedule

### Resume Training

To resume from a checkpoint:

```python
# Modify train_fusion_mlp.py
trainer.train(
    num_epochs=20,
    learning_rate=1e-4,
    patience=10,
    resume_from='models/fusion_mlp/checkpoint_latest.pth'
)
```

### Configuration

Edit `train_fusion_mlp.py` to customize:

```python
config = {
    'batch_size': 32,          # Batch size
    'num_workers': 4,          # Data loader workers
    'device': 'cuda',          # 'cuda' or 'cpu'
    
    'phase1': {
        'num_epochs': 10,      # Phase 1 epochs
        'learning_rate': 1e-4, # Phase 1 learning rate
        'patience': 10         # Early stopping patience
    },
    
    'phase2': {
        'num_epochs': 20,      # Phase 2 epochs
        'learning_rate': 1e-5, # Phase 2 learning rate
        'patience': 10         # Early stopping patience
    }
}
```

---

## 📝 TODO

### High Priority
- [ ] Modify branch models to expose feature extraction
- [ ] Implement actual dataset loading (ChestX-ray14, UCI, PTB-XL)
- [ ] Replace placeholder data with real features
- [ ] Add batch processing for large datasets
- [ ] Implement data augmentation for training set

### Medium Priority
- [ ] Add feature normalization options
- [ ] Implement stratified sampling
- [ ] Add cross-validation split creation
- [ ] Create feature importance analysis
- [ ] Add PCA visualization

### Low Priority
- [ ] Add multi-GPU support for extraction
- [ ] Implement distributed extraction
- [ ] Add progress saving/resuming
- [ ] Create interactive visualization dashboard

---

## 📚 References

- **Design Document**: `../.kiro/specs/multimodal-cardiac-risk-assessment/design.md`
- **Phase 2 Overview**: `../.kiro/specs/multimodal-cardiac-risk-assessment/PHASE2_OVERVIEW.md`
- **Tasks**: `../.kiro/specs/multimodal-cardiac-risk-assessment/tasks.md`

---

**Questions?** Check the main project documentation or Phase 2 overview.
