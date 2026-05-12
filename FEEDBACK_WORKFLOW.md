# 🔄 Feedback System Workflow - Visual Guide

## 📊 Kiến Trúc Tổng Quan

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                          │
│                     (React Frontend)                            │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    │
│  │   Upload     │ →  │   Diagnose   │ →  │   Results    │    │
│  │   Image      │    │   Button     │    │   Display    │    │
│  └──────────────┘    └──────────────┘    └──────────────┘    │
│                                                  │              │
│                                                  ↓              │
│                                      ┌──────────────────────┐  │
│                                      │  "Kết quả sai?"      │  │
│                                      │  Báo cáo ngay        │  │
│                                      └──────────────────────┘  │
│                                                  │              │
│                                                  ↓              │
│                                      ┌──────────────────────┐  │
│                                      │  FeedbackModal       │  │
│                                      │  - Select correct    │  │
│                                      │  - Add comment       │  │
│                                      │  - Submit            │  │
│                                      └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                       │
                                       ↓ POST /api/feedback
┌─────────────────────────────────────────────────────────────────┐
│                         BACKEND API                             │
│                     (Flask Server)                              │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  POST /api/feedback                                      │  │
│  │  - Validate input                                        │  │
│  │  - Save to database                                      │  │
│  │  - Copy image to feedback folder                        │  │
│  │  - Check if ready for retrain (50+ samples)             │  │
│  │  - Return success + stats                               │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  feedback_system.py                                      │  │
│  │  - FeedbackSystem class                                  │  │
│  │  - submit_feedback()                                     │  │
│  │  - get_feedback_stats()                                  │  │
│  │  - prepare_retrain_dataset()                            │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                       │
                                       ↓
┌─────────────────────────────────────────────────────────────────┐
│                         DATABASE                                │
│                     (SQLite)                                    │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  feedback table                                          │  │
│  │  ┌────┬────────────┬──────────┬──────────┬────────────┐ │  │
│  │  │ id │ image_path │ predicted│ correct  │ timestamp  │ │  │
│  │  ├────┼────────────┼──────────┼──────────┼────────────┤ │  │
│  │  │ 1  │ /path/...  │ Early_B  │ Late_B   │ 2026-05-12 │ │  │
│  │  │ 2  │ /path/...  │ Healthy  │ Bacterial│ 2026-05-12 │ │  │
│  │  │... │ ...        │ ...      │ ...      │ ...        │ │  │
│  │  └────┴────────────┴──────────┴──────────┴────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  retrain_history table                                   │  │
│  │  ┌────┬────────┬──────────┬──────────┬─────────────┐    │  │
│  │  │ id │ samples│ old_acc  │ new_acc  │ improvement │    │  │
│  │  ├────┼────────┼──────────┼──────────┼─────────────┤    │  │
│  │  │ 1  │ 52     │ 93.50%   │ 95.20%   │ +1.70%      │    │  │
│  │  │... │ ...    │ ...      │ ...      │ ...         │    │  │
│  │  └────┴────────┴──────────┴──────────┴─────────────┘    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                       │
                                       ↓ When 50+ samples
┌─────────────────────────────────────────────────────────────────┐
│                    AUTOMATIC RETRAINING                         │
│              (retrain_with_feedback.py)                         │
│                                                                 │
│  Step 1: Load feedback data                                    │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  feedback_system.prepare_retrain_dataset()               │  │
│  │  → data/feedback/retrain_dataset/                        │  │
│  │     ├── Early_Blight/                                    │  │
│  │     ├── Late_Blight/                                     │  │
│  │     └── ...                                              │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  Step 2: Backup current model                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  models/best_model.pth                                   │  │
│  │  → models/backups/model_backup_20260512_143022.pth      │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  Step 3: Evaluate current model                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Test on test set                                        │  │
│  │  → Old accuracy: 93.50%                                  │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  Step 4: Combine datasets                                      │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Original training: 2249 images                          │  │
│  │  + Feedback data: 52 images                              │  │
│  │  = Combined: 2301 images                                 │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  Step 5: Fine-tune model                                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Epochs: 10                                              │  │
│  │  Learning Rate: 0.0001                                   │  │
│  │  Optimizer: Adam                                         │  │
│  │                                                          │  │
│  │  Epoch 1/10: Val Acc 94.12%                             │  │
│  │  Epoch 2/10: Val Acc 94.56%                             │  │
│  │  ...                                                     │  │
│  │  Epoch 10/10: Val Acc 95.45% ✅ Best!                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  Step 6: Evaluate new model                                    │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Test on test set                                        │  │
│  │  → New accuracy: 95.20%                                  │  │
│  │  → Improvement: +1.70%                                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                       │                         │
│                                       ↓                         │
│  Step 7: Deploy if better                                      │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  if improvement > 0:                                     │  │
│  │      models/retrained_model.pth                          │  │
│  │      → models/best_model.pth                             │  │
│  │      Mark feedback as used                               │  │
│  │      Log retrain history                                 │  │
│  │  ✅ Deployment successful!                               │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                       │
                                       ↓
┌─────────────────────────────────────────────────────────────────┐
│                      IMPROVED MODEL                             │
│                                                                 │
│  Old Accuracy: 93.50%                                          │
│  New Accuracy: 95.20%                                          │
│  Improvement: +1.70%                                           │
│                                                                 │
│  🎉 Model is now better!                                       │
└─────────────────────────────────────────────────────────────────┘
```

## 🔄 User Journey

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER JOURNEY                            │
└─────────────────────────────────────────────────────────────────┘

1. User uploads tomato leaf image
   📸 "tomato_leaf.jpg"
   
2. Click "Chẩn đoán" button
   ⏳ Processing...
   
3. System returns diagnosis
   ✅ "Bệnh héo sớm (Early Blight) - 95% confidence"
   
4. User notices result is wrong
   ❌ "This is actually Late Blight, not Early Blight!"
   
5. User clicks "Kết quả sai? Báo cáo ngay"
   📝 Feedback modal opens
   
6. User selects correct disease
   ✅ Selected: "Bệnh héo muộn (Late Blight)"
   
7. User adds optional comment
   💬 "Lá có nhiều đốm đen, không phải đốm nâu"
   
8. User clicks "Gửi báo cáo"
   ⏳ Submitting...
   
9. System shows success message
   ✅ "Cảm ơn bạn đã báo cáo!"
   📊 "Tổng phản hồi: 52"
   🔄 "Chưa sử dụng: 52"
   ⚡ "Đủ dữ liệu để train lại model!"
   
10. Modal auto-closes after 3 seconds
    ✅ Feedback saved successfully!
```

## 📈 Improvement Timeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    IMPROVEMENT TIMELINE                         │
└─────────────────────────────────────────────────────────────────┘

Week 1: Initial Deployment
├── Accuracy: 90-93%
├── Feedback: 0 samples
└── Status: Collecting feedback

Week 2: First Feedback Collection
├── Accuracy: 90-93%
├── Feedback: 10-20 samples
└── Status: Need more feedback

Week 3: Approaching Threshold
├── Accuracy: 90-93%
├── Feedback: 30-50 samples
└── Status: Almost ready for retrain

Week 4: First Retrain 🎉
├── Accuracy: 93-95% (+2-3%)
├── Feedback: 50-100 samples used
├── Status: Model improved!
└── Action: Deploy new model

Month 2: Second Retrain
├── Accuracy: 95-96% (+1-2%)
├── Feedback: 150-200 samples total
├── Status: Continuous improvement
└── Action: Deploy new model

Month 3: Third Retrain
├── Accuracy: 96-97% (+0.5-1%)
├── Feedback: 250-300 samples total
├── Status: Approaching plateau
└── Action: Deploy new model

Month 6: Mature Model
├── Accuracy: 97-98% (+0.2-0.5%)
├── Feedback: 500+ samples total
├── Status: Stable, high accuracy
└── Action: Maintenance mode
```

## 🎯 Feedback Quality Impact

```
┌─────────────────────────────────────────────────────────────────┐
│                    FEEDBACK QUALITY                             │
└─────────────────────────────────────────────────────────────────┘

High Quality Feedback (✅ Good)
├── Clear, well-lit images
├── Correct disease labels
├── Diverse samples
├── Detailed comments
└── Impact: +2-3% accuracy improvement

Medium Quality Feedback (⚠️ OK)
├── Some unclear images
├── Mostly correct labels
├── Some diversity
├── Basic comments
└── Impact: +1-2% accuracy improvement

Low Quality Feedback (❌ Poor)
├── Blurry, dark images
├── Incorrect labels
├── Duplicate samples
├── No comments
└── Impact: +0-0.5% or negative

Best Practices:
1. ✅ Validate feedback before using
2. ✅ Remove duplicates
3. ✅ Filter low-quality images
4. ✅ Balance classes
5. ✅ Monitor confusion pairs
```

## 🔍 Monitoring Dashboard (Future)

```
┌─────────────────────────────────────────────────────────────────┐
│                    ADMIN DASHBOARD                              │
└─────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  📊 Feedback Statistics                                      │
├──────────────────────────────────────────────────────────────┤
│  Total Feedback:        52                                   │
│  Unused Feedback:       52                                   │
│  Ready for Retrain:     ✅ YES                               │
│  Last Retrain:          2026-05-12 14:30:22                  │
│  Next Retrain:          Ready now!                           │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  📈 Feedback by Class                                        │
├──────────────────────────────────────────────────────────────┤
│  Early_Blight:          15 samples ████████████████          │
│  Late_Blight:           12 samples ████████████              │
│  Bacterial_spot:        10 samples ██████████                │
│  Leaf_Mold:             8 samples  ████████                  │
│  Healthy:               7 samples  ███████                   │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  🔀 Most Confused Pairs                                      │
├──────────────────────────────────────────────────────────────┤
│  Early_Blight → Late_Blight:     8 times                     │
│  Late_Blight → Early_Blight:     6 times                     │
│  Bacterial_spot → Septoria:      4 times                     │
│  Leaf_Mold → Septoria:           3 times                     │
│  Healthy → Early_Blight:         2 times                     │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  📜 Retrain History                                          │
├──────────────────────────────────────────────────────────────┤
│  2026-05-12 14:30:22  |  52 samples  |  +1.70%  |  ✅       │
│  2026-04-28 02:15:10  |  48 samples  |  +2.30%  |  ✅       │
│  2026-04-10 02:10:05  |  51 samples  |  +1.90%  |  ✅       │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  📊 Model Performance                                        │
├──────────────────────────────────────────────────────────────┤
│  Current Accuracy:      95.20%                               │
│  Previous Accuracy:     93.50%                               │
│  Total Improvement:     +5.20% (from 90%)                    │
│  Retrains:              3                                    │
│  Total Feedback Used:   151 samples                          │
└──────────────────────────────────────────────────────────────┘
```

## 🎊 Success Metrics

```
┌─────────────────────────────────────────────────────────────────┐
│                    SUCCESS METRICS                              │
└─────────────────────────────────────────────────────────────────┘

User Engagement
├── Feedback submission rate: 5-10% of diagnoses
├── Average feedback per week: 10-20 samples
└── User retention: 80%+ return users

Model Improvement
├── Accuracy improvement: +2-5% over 3 months
├── Confusion reduction: -30% in confused pairs
└── Confidence calibration: Better aligned with accuracy

System Health
├── Feedback processing time: <100ms
├── Retrain success rate: 95%+
└── Deployment uptime: 99.9%

Business Impact
├── User satisfaction: +20%
├── Diagnosis accuracy: 95%+
└── Support tickets: -40%
```

---

**Hệ thống feedback hoàn chỉnh và sẵn sàng sử dụng! 🚀**
