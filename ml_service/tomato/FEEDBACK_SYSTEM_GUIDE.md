# 🔄 Hệ Thống Feedback & Tự Động Retrain

## 📋 Tổng Quan

Hệ thống cho phép người dùng báo cáo kết quả sai và tự động cải thiện model qua thời gian.

## 🎯 Workflow

```
User → Diagnose → Wrong Result → Click "Báo Cáo Sai"
                                        ↓
                                  Select Correct Class
                                        ↓
                                  Submit Feedback
                                        ↓
                                  Save to Database
                                        ↓
                        Accumulate Feedback (50+ samples)
                                        ↓
                            Automatic Retrain Triggered
                                        ↓
                                Evaluate New Model
                                        ↓
                            Deploy if Better (>0% improvement)
```

## 🏗️ Kiến Trúc

### Backend Components

1. **`feedback_system.py`** - Core feedback management
   - Collect user feedback
   - Store in SQLite database
   - Track retrain history
   - Prepare retrain dataset

2. **`retrain_with_feedback.py`** - Automatic retraining
   - Load feedback data
   - Combine with original dataset
   - Fine-tune model (10 epochs)
   - Evaluate improvement
   - Deploy if better

3. **`server.py`** - API endpoints
   - `POST /api/feedback` - Submit feedback
   - `GET /api/feedback/stats` - Get statistics

### Frontend Components

1. **`FeedbackModal.jsx`** - Feedback UI
   - Report wrong result
   - Select correct class
   - Add optional comment
   - Show submission status

2. **Integration in `TomatoDiagnose.jsx`**
   - Add "Báo Cáo Sai" button
   - Pass diagnosis data to modal
   - Handle feedback submission

## 📊 Database Schema

### Feedback Table

```sql
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY,
    image_path TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    predicted_confidence REAL NOT NULL,
    correct_class TEXT NOT NULL,
    user_comment TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    used_in_retrain BOOLEAN DEFAULT 0,
    image_quality TEXT,
    is_reliable BOOLEAN
);
```

### Retrain History Table

```sql
CREATE TABLE retrain_history (
    id INTEGER PRIMARY KEY,
    num_samples INTEGER NOT NULL,
    old_model_path TEXT,
    new_model_path TEXT,
    old_accuracy REAL,
    new_accuracy REAL,
    improvement REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'pending'
);
```

## 🚀 Cách Sử Dụng

### 1. User Submits Feedback (Frontend)

```javascript
// In TomatoDiagnose.jsx
import FeedbackModal from '../components/FeedbackModal';

const [showFeedbackModal, setShowFeedbackModal] = useState(false);

// After diagnosis
<button onClick={() => setShowFeedbackModal(true)}>
  📝 Báo Cáo Sai
</button>

<FeedbackModal
  isOpen={showFeedbackModal}
  onClose={() => setShowFeedbackModal(false)}
  diagnosisData={{
    imagePath: uploadedImagePath,
    predictedClass: result.disease_class,
    predictedNameVi: result.disease_name_vi,
    confidence: result.confidence
  }}
/>
```

### 2. Backend Receives Feedback

```python
# API endpoint in server.py
@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    # Validate input
    # Save to database
    # Check if ready for retrain
    # Return success
```

### 3. Automatic Retrain (Manual Trigger)

```bash
# Check feedback stats
python -c "from feedback_system import get_feedback_stats; print(get_feedback_stats())"

# Run retrain when ready
python retrain_with_feedback.py
```

**Output:**
```
================================================================================
AUTOMATIC RETRAINING WITH FEEDBACK
================================================================================

📊 Feedback Statistics:
   Total feedback: 52
   Unused feedback: 52
   Ready for retrain: True

📦 Preparing feedback dataset...
   Samples per class: {'Early_Blight': 15, 'Late_Blight': 12, ...}

💾 Backing up current model...
   Backed up to: models/backups/model_backup_20260512_143022.pth

📈 Evaluating current model...
   Current model accuracy: 93.50%

🔄 Creating combined dataset...
   Original training: 1470 images
   Feedback data: 52 images
   Combined: 1522 images

🏋️  Fine-tuning model...
   Epochs: 10
   Learning Rate: 0.0001

============================================================
Epoch 1/10
============================================================
Training: 100%|████████████████████| 48/48 [02:15<00:00]
Train Loss: 0.0523 | Train Acc: 98.35%
Val Loss: 0.1234 | Val Acc: 95.12%
✅ Saved best retrained model! (Val Acc: 95.12%)

...

📊 Evaluating retrained model...
   New model accuracy: 95.20%

============================================================
IMPROVEMENT: +1.70%
============================================================

✅ New model is better! Deploying...
   Deployed to: models/best_model.pth

🎉 Retraining completed successfully!
   Old accuracy: 93.50%
   New accuracy: 95.20%
   Improvement: +1.70%
================================================================================
```

### 4. Automatic Deployment

Nếu model mới tốt hơn:
- ✅ Replace `models/best_model.pth`
- ✅ Backup old model to `models/backups/`
- ✅ Mark feedback as used
- ✅ Log retrain history

Nếu model mới không tốt hơn:
- ⚠️ Keep current model
- ⚠️ Don't mark feedback as used
- ⚠️ Log failed retrain

## ⚙️ Configuration

### Retrain Threshold

```python
# In feedback_system.py
RETRAIN_THRESHOLD = 50  # Retrain when 50+ feedback samples
```

### Fine-tuning Parameters

```python
# In retrain_with_feedback.py
NUM_EPOCHS = 10  # Fine-tuning epochs
LEARNING_RATE = 0.0001  # Lower LR for fine-tuning
```

### Minimum Improvement

```python
# Deploy only if improvement > 0%
if improvement > 0:
    deploy_new_model()
```

## 📈 Monitoring

### Check Feedback Stats

```bash
python -c "
from feedback_system import get_feedback_stats
import json
print(json.dumps(get_feedback_stats(), indent=2))
"
```

**Output:**
```json
{
  "total_feedback": 52,
  "unused_feedback": 52,
  "feedback_by_class": {
    "Tomato___Early_blight": 15,
    "Tomato___Late_blight": 12,
    "Tomato___Bacterial_spot": 10,
    "Tomato___Leaf_Mold": 8,
    "Tomato___healthy": 7
  },
  "confusion_pairs": [
    ["Tomato___Early_blight", "Tomato___Late_blight", 8],
    ["Tomato___Late_blight", "Tomato___Early_blight", 6],
    ["Tomato___Bacterial_spot", "Tomato___Septoria_leaf_spot", 4]
  ],
  "ready_for_retrain": true
}
```

### View Retrain History

```bash
python -c "
from feedback_system import get_feedback_system
system = get_feedback_system()
history = system.get_retrain_history()
for record in history:
    print(f'{record[\"timestamp\"]}: {record[\"improvement\"]:+.2f}% improvement')
"
```

## 🔄 Automatic Retrain (Cron Job)

### Setup Cron (Linux/Mac)

```bash
# Edit crontab
crontab -e

# Add line to run every day at 2 AM
0 2 * * * cd /path/to/tomato_disease/ml_service/tomato && python retrain_with_feedback.py >> logs/retrain.log 2>&1
```

### Setup Task Scheduler (Windows)

1. Open Task Scheduler
2. Create Basic Task
3. Trigger: Daily at 2:00 AM
4. Action: Start a program
   - Program: `python`
   - Arguments: `retrain_with_feedback.py`
   - Start in: `C:\path\to\tomato_disease\ml_service\tomato`

## 📊 Expected Results

### Feedback Collection

- **Week 1:** 10-20 feedback samples
- **Week 2:** 30-50 feedback samples → First retrain
- **Month 1:** 100-200 feedback samples → 2-3 retrains
- **Month 3:** 500+ feedback samples → Stable model

### Accuracy Improvement

- **Initial model:** 90-93%
- **After 1st retrain:** 93-95% (+2-3%)
- **After 2nd retrain:** 95-96% (+1-2%)
- **After 3rd retrain:** 96-97% (+0.5-1%)
- **Plateau:** 97-98% (diminishing returns)

## 🎯 Best Practices

### 1. Encourage User Feedback

- Make feedback button prominent
- Show feedback stats to users
- Gamify: "Your feedback helped improve accuracy by X%"

### 2. Quality Control

- Validate feedback before using
- Remove duplicate feedback
- Filter low-quality images

### 3. Retrain Strategy

- Don't retrain too frequently (wait for 50+ samples)
- Always backup before retrain
- Only deploy if improvement > 0%
- Monitor for overfitting

### 4. User Communication

- Notify users when model improves
- Show changelog: "Model updated with your feedback!"
- Thank users for contributions

## 🐛 Troubleshooting

### Feedback Not Saving

```bash
# Check database
sqlite3 data/feedback/feedback.db "SELECT COUNT(*) FROM feedback;"

# Check permissions
ls -la data/feedback/
```

### Retrain Fails

```bash
# Check logs
tail -f logs/retrain.log

# Check disk space
df -h

# Check GPU/CPU availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Model Not Improving

- Check feedback quality
- Increase retrain epochs
- Adjust learning rate
- Add more data augmentation

## 📚 API Reference

### POST /api/feedback

**Request:**
```json
{
  "image_path": "/path/to/image.jpg",
  "predicted_class": "Tomato___Early_blight",
  "predicted_confidence": 95.5,
  "correct_class": "Tomato___Late_blight",
  "user_comment": "Lá có đốm đen, không phải nâu"
}
```

**Response:**
```json
{
  "success": true,
  "feedback_id": 123,
  "message": "Cảm ơn bạn đã báo cáo!",
  "stats": {
    "total_feedback": 52,
    "unused_feedback": 52,
    "ready_for_retrain": true
  }
}
```

### GET /api/feedback/stats

**Response:**
```json
{
  "success": true,
  "stats": {
    "total_feedback": 52,
    "unused_feedback": 52,
    "feedback_by_class": {...},
    "confusion_pairs": [...],
    "ready_for_retrain": true
  }
}
```

## 🎉 Benefits

### For Users

- ✅ Better accuracy over time
- ✅ Personalized to their use case
- ✅ Feel involved in improvement

### For Developers

- ✅ Continuous improvement
- ✅ Identify weak points
- ✅ Reduce manual labeling

### For System

- ✅ Self-improving AI
- ✅ Adapt to new diseases
- ✅ Handle edge cases

---

**Kết luận:** Hệ thống feedback giúp model tự cải thiện qua thời gian mà không cần can thiệp thủ công! 🚀
