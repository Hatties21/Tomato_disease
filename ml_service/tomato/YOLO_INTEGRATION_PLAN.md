# 🎯 YOLOv8 Integration Plan - Tomato Disease Detection

## 📋 Tổng Quan

Kế hoạch tích hợp YOLOv8 vào hệ thống tomato disease detection hiện tại.

## 🔄 Kiến Trúc Hiện Tại vs Mới

### Hiện Tại (Classification Only)
```
Input Image → Leaf Segmentation → DenseNet121 → Disease Class
                                                ↓
                                          Confidence Score
```

### Mới (Detection + Classification)
```
Input Image → YOLOv8 Detection → Bounding Boxes (disease regions)
                                        ↓
                                  Crop regions
                                        ↓
                                  DenseNet121 → Disease Class per region
                                        ↓
                                  Aggregate results
```

## 📊 So Sánh Approaches

| Approach | Accuracy | Speed | Complexity | Dataset Requirement |
|----------|----------|-------|------------|---------------------|
| **Current (DenseNet)** | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | Classification only |
| **YOLOv8-CLS** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐ | Classification only |
| **YOLOv8 Detection** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | Bounding boxes |
| **Hybrid (YOLO+DenseNet)** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | Bounding boxes |
| **YOLOv8 Segmentation** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ | Segmentation masks |

## 🎯 Khuyến Nghị: Hybrid Approach

### Lý Do

1. ✅ **Best accuracy:** Kết hợp detection + classification
2. ✅ **Localization:** Biết chính xác vùng bệnh
3. ✅ **Multiple diseases:** Detect nhiều bệnh trên 1 lá
4. ✅ **Better Grad-CAM:** Focus đúng vùng
5. ✅ **Reuse current model:** Không mất công train lại DenseNet

### Workflow

```python
def hybrid_diagnosis(image_path):
    # Step 1: Detect disease regions with YOLO
    yolo_results = yolo_model(image_path)
    
    # Step 2: Classify each region with DenseNet
    diagnoses = []
    for box in yolo_results.boxes:
        # Crop region
        region = crop_image(image, box)
        
        # Classify
        result = densenet_model.predict(region)
        
        diagnoses.append({
            'bbox': box.xyxy,
            'disease': result['predicted_class'],
            'confidence': result['confidence']
        })
    
    # Step 3: Aggregate results
    return aggregate_diagnoses(diagnoses)
```

## 📝 Implementation Plan

### Phase 1: Labeling (2-4 tuần)

**Mục tiêu:** Label 2,000-5,000 ảnh với bounding boxes

**Steps:**
1. ✅ Chuẩn bị dataset
   ```bash
   python prepare_for_labeling.py
   ```

2. ✅ Setup LabelImg
   ```bash
   pip install labelImg
   labelImg data/for_labeling/images data/for_labeling/labels
   ```

3. ✅ Label images (theo LABELING_GUIDE.md)
   - Mục tiêu: 200-500 ảnh/class
   - Thời gian: 10-20 ảnh/giờ
   - Team: 1-3 người

4. ✅ Validate labels
   ```bash
   python check_labels.py
   python visualize_labels.py
   ```

**Output:**
```
data/yolo_tomato_detection/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

---

### Phase 2: Train YOLOv8 Detection (1-2 ngày)

**Mục tiêu:** Train YOLOv8 để detect disease regions

**Steps:**
1. ✅ Install Ultralytics
   ```bash
   pip install ultralytics
   ```

2. ✅ Train model
   ```python
   from ultralytics import YOLO
   
   # Load pretrained model
   model = YOLO('yolov8n.pt')  # nano (fastest)
   # or YOLO('yolov8s.pt')     # small
   # or YOLO('yolov8m.pt')     # medium
   
   # Train
   results = model.train(
       data='data/yolo_tomato_detection/data.yaml',
       epochs=100,
       imgsz=640,
       batch=16,
       name='tomato_detection',
       patience=20,
       save=True,
       device=0  # GPU
   )
   ```

3. ✅ Evaluate
   ```python
   # Validate
   metrics = model.val()
   print(f"mAP50: {metrics.box.map50}")
   print(f"mAP50-95: {metrics.box.map}")
   
   # Test on sample
   results = model('test_image.jpg')
   results[0].show()
   ```

**Expected Results:**
- mAP50: 0.7-0.9 (70-90%)
- Inference time: 10-30ms (GPU)

---

### Phase 3: Integrate YOLO + DenseNet (1 tuần)

**Mục tiêu:** Kết hợp YOLO detection với DenseNet classification

**Steps:**
1. ✅ Create hybrid classifier
   ```python
   # File: hybrid_classifier.py
   from ultralytics import YOLO
   from classifier import TomatoDiseaseClassifier
   import cv2
   
   class HybridTomatoDiseaseDetector:
       def __init__(self, yolo_path, densenet_path):
           self.yolo = YOLO(yolo_path)
           self.densenet = TomatoDiseaseClassifier(densenet_path)
       
       def detect_and_classify(self, image_path):
           # Detect regions
           yolo_results = self.yolo(image_path)
           
           # Load image
           image = cv2.imread(image_path)
           
           # Classify each region
           diagnoses = []
           for box in yolo_results[0].boxes:
               # Crop region
               x1, y1, x2, y2 = map(int, box.xyxy[0])
               region = image[y1:y2, x1:x2]
               
               # Save temp
               temp_path = 'temp_region.jpg'
               cv2.imwrite(temp_path, region)
               
               # Classify
               result = self.densenet.predict_top_k(temp_path)
               
               diagnoses.append({
                   'bbox': [x1, y1, x2, y2],
                   'disease': result['predicted_class'],
                   'disease_vi': result['predicted_class_vi'],
                   'confidence': result['confidence'],
                   'yolo_confidence': float(box.conf[0])
               })
           
           return diagnoses
   ```

2. ✅ Update API endpoint
   ```python
   # File: server.py
   
   # Add new endpoint
   @app.route("/api/detect_and_classify", methods=["POST"])
   def detect_and_classify():
       """Hybrid detection + classification"""
       
       payload = request.get_json()
       image_path = payload.get("image_path")
       
       # Use hybrid detector
       from hybrid_classifier import HybridTomatoDiseaseDetector
       
       detector = HybridTomatoDiseaseDetector(
           yolo_path='models/yolo_tomato_detection.pt',
           densenet_path='models/best_model.pth'
       )
       
       results = detector.detect_and_classify(image_path)
       
       return jsonify({
           'success': True,
           'detections': results,
           'num_detections': len(results)
       })
   ```

3. ✅ Update frontend
   ```javascript
   // Show multiple detections on image
   function displayDetections(detections) {
       detections.forEach(det => {
           // Draw bounding box
           drawBox(det.bbox, det.disease_vi, det.confidence);
       });
   }
   ```

---

### Phase 4: Testing & Optimization (1 tuần)

**Mục tiêu:** Test và tối ưu hệ thống

**Steps:**
1. ✅ A/B Testing
   - So sánh DenseNet only vs Hybrid
   - Đo accuracy, speed, user satisfaction

2. ✅ Optimization
   - Optimize YOLO inference (TensorRT, ONNX)
   - Batch processing
   - Caching

3. ✅ Edge cases
   - Multiple diseases
   - Overlapping regions
   - Low confidence handling

---

## 📊 Expected Improvements

### Accuracy
- **Current:** 85-90% (classification only)
- **With YOLO:** 90-95% (better localization)

### Features
- ✅ **Multiple disease detection:** 1 lá có nhiều bệnh
- ✅ **Disease localization:** Biết chính xác vùng bệnh
- ✅ **Severity estimation:** Tính % diện tích bị bệnh
- ✅ **Better visualization:** Hiển thị boxes rõ ràng

### Use Cases
- ✅ **Early detection:** Phát hiện vết bệnh nhỏ
- ✅ **Mixed infections:** Nhiều bệnh cùng lúc
- ✅ **Disease progression:** Theo dõi diễn biến

---

## 💰 Cost-Benefit Analysis

### Costs
- **Labeling time:** 20-50 giờ (1-2 người)
- **Training time:** 2-4 giờ (GPU)
- **Development time:** 1-2 tuần
- **Total:** ~3-4 tuần

### Benefits
- **Accuracy:** +5-10%
- **Features:** Multiple detection, localization
- **User experience:** Better visualization
- **Scientific value:** Publishable results

### ROI
- **High value** nếu:
  - Cần accuracy cao (medical, research)
  - Cần detect multiple diseases
  - Có thời gian label data

- **Low value** nếu:
  - Chỉ cần classification đơn giản
  - Không có thời gian label
  - Current model đã đủ tốt (>90%)

---

## 🚀 Quick Start

### Option A: Chỉ muốn thử nghiệm

```bash
# 1. Label 100 ảnh (test)
python prepare_for_labeling.py
labelImg data/for_labeling/images data/for_labeling/labels

# 2. Train YOLO (quick test)
pip install ultralytics
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='data.yaml', epochs=10, imgsz=640)
"

# 3. Test
python test_hybrid.py
```

### Option B: Production-ready

```bash
# 1. Label 2000+ ảnh (full dataset)
python prepare_for_labeling.py
# Label với team 2-3 người

# 2. Train YOLO (full training)
python train_yolo_detection.py

# 3. Integrate
python integrate_hybrid.py

# 4. Deploy
python server.py
```

---

## 📚 Resources

### Documentation
- YOLOv8: https://docs.ultralytics.com
- LabelImg: https://github.com/heartexlabs/labelImg
- Roboflow: https://roboflow.com

### Tutorials
- YOLOv8 Training: https://docs.ultralytics.com/modes/train/
- Custom Dataset: https://docs.ultralytics.com/datasets/detect/

### Papers
- YOLOv8: https://arxiv.org/abs/2305.09972
- Plant Disease Detection: https://arxiv.org/abs/2104.08289

---

## ❓ FAQs

### Q: Có nhất thiết phải label không?
A: Không. Có thể dùng YOLOv8-CLS (classification) mà không cần bounding boxes.

### Q: Mất bao lâu để label?
A: 10-20 ảnh/giờ. 2000 ảnh = 100-200 giờ (1-2 người, 2-4 tuần).

### Q: Có thể dùng pre-trained YOLO không?
A: Không. YOLO pre-trained không biết tomato diseases. Phải train lại.

### Q: YOLO có thay thế được DenseNet không?
A: Không nên. Hybrid (YOLO + DenseNet) tốt hơn YOLO alone.

### Q: Cần bao nhiêu ảnh để train YOLO?
A: Minimum 200 ảnh/class. Recommended 500+. Optimal 1000+.

---

## 🎯 Decision Matrix

| Scenario | Recommendation |
|----------|----------------|
| Accuracy < 80% | ✅ Improve preprocessing, keep DenseNet |
| Accuracy 80-90% | 🤔 Consider YOLO if need localization |
| Accuracy > 90% | ❌ Keep current system |
| Need multiple detection | ✅ Use YOLO |
| Need speed (mobile) | ✅ Use YOLOv8-CLS |
| Have time to label | ✅ Use Hybrid |
| No time to label | ❌ Keep DenseNet |

---

**Kết luận:** Đợi model DenseNet train xong, đánh giá accuracy, rồi quyết định có cần YOLO hay không! 🎯
