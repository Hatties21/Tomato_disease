# 🏷️ Hướng Dẫn Label Bounding Boxes Cho Tomato Disease Detection

## 📋 Mục Tiêu

Label bounding boxes quanh **vùng bệnh** trên lá cà chua để train YOLOv8 detection model.

## 🎯 Classes Cần Label

| Class ID | Class Name | Mô Tả | Ví Dụ |
|----------|------------|-------|-------|
| 0 | early_blight_lesion | Vết bệnh héo sớm (màu nâu, vòng tròn đồng tâm) | 🟤⭕ |
| 1 | late_blight_lesion | Vết bệnh héo muộn (màu đen, không đều) | ⬛ |
| 2 | leaf_mold_spot | Đốm nấm lá (màu vàng/xanh) | 🟡🟢 |
| 3 | bacterial_spot | Đốm vi khuẩn (nhỏ, đen, nhiều) | ⚫⚫⚫ |
| 4 | septoria_spot | Đốm Septoria (tròn, viền đen, tâm xám) | ⚪⚫ |
| 5 | spider_mite_damage | Vết nhện đỏ (vàng, khô) | 🟨 |
| 6 | target_spot | Đốm bia (vòng tròn rõ) | 🎯 |
| 7 | mosaic_pattern | Hoa lá (vàng-xanh xen kẽ) | 🟡🟢 |
| 8 | tylcv_symptom | TYLCV (lá cuộn, vàng) | 🌀🟡 |
| 9 | healthy_leaf | Lá khỏe (không label - skip) | ✅ |

## 🖱️ Cách Label Với LabelImg

### Cài Đặt

```bash
pip install labelImg
```

### Chạy LabelImg

```bash
# Chỉ định thư mục ảnh
labelImg data/side/Tomato___Early_blight data/side/Tomato___Early_blight/labels
```

### Shortcuts Quan Trọng

| Phím | Chức Năng |
|------|-----------|
| `W` | Vẽ bounding box mới |
| `D` | Ảnh tiếp theo |
| `A` | Ảnh trước |
| `Ctrl+S` | Save |
| `Del` | Xóa box đang chọn |
| `Ctrl+D` | Copy box cuối |

### Quy Trình Label 1 Ảnh

1. **Mở ảnh** → Nhấn `W`
2. **Vẽ box** → Click góc trên trái → Kéo đến góc dưới phải
3. **Chọn class** → Chọn từ dropdown (ví dụ: "early_blight_lesion")
4. **Lặp lại** → Vẽ tất cả vùng bệnh trên ảnh
5. **Save** → Nhấn `Ctrl+S`
6. **Next** → Nhấn `D`

## 📏 Quy Tắc Label

### ✅ DO (Nên làm)

1. **Vẽ box sát vùng bệnh:**
   ```
   ✅ ĐÚNG: Box vừa khít với vết bệnh
   ❌ SAI: Box quá rộng, bao cả vùng khỏe
   ```

2. **Label tất cả vùng bệnh:**
   ```
   ✅ ĐÚNG: Vẽ 5 boxes cho 5 vết bệnh
   ❌ SAI: Chỉ vẽ 1 box cho vết lớn nhất
   ```

3. **Box không chồng lấn:**
   ```
   ✅ ĐÚNG: Mỗi vết bệnh 1 box riêng
   ❌ SAI: 2 boxes chồng lên nhau
   ```

4. **Bỏ qua vùng quá nhỏ:**
   ```
   ✅ ĐÚNG: Chỉ label vết > 20x20 pixels
   ❌ SAI: Label cả đốm nhỏ li ti
   ```

### ❌ DON'T (Không nên)

1. ❌ **Không label lá khỏe** (class "healthy_leaf" → skip)
2. ❌ **Không vẽ box quá lớn** (bao cả background)
3. ❌ **Không label vùng mờ/không rõ** (skip nếu không chắc)
4. ❌ **Không label vùng bị che khuất** (skip nếu không thấy rõ)

## 🎨 Ví Dụ Cụ Thể

### Early Blight (Héo Sớm)

```
Đặc điểm:
- Vết tròn, màu nâu
- Có vòng tròn đồng tâm (như bia)
- Kích thước: 1-3cm

Cách label:
→ Vẽ box bao quanh từng vết tròn
→ Class: "early_blight_lesion"
→ Một lá có thể có 3-10 boxes
```

### Late Blight (Héo Muộn)

```
Đặc điểm:
- Vết đen, không đều
- Lan nhanh, diện tích lớn
- Có thể bao phủ cả lá

Cách label:
→ Vẽ box bao vùng đen
→ Class: "late_blight_lesion"
→ Có thể 1-2 boxes lớn
```

### Bacterial Spot (Đốm Vi Khuẩn)

```
Đặc điểm:
- Đốm nhỏ, đen
- Rất nhiều đốm
- Phân bố rải rác

Cách label:
→ Vẽ box bao nhóm đốm (không vẽ từng đốm)
→ Class: "bacterial_spot"
→ Nhóm 5-10 đốm thành 1 box
```

## 📊 Số Lượng Cần Label

### Minimum (Tối thiểu)

- **Mỗi class:** 200 ảnh
- **Tổng:** 2,000 ảnh (10 classes × 200)
- **Thời gian:** ~20 giờ (10 ảnh/giờ)

### Recommended (Khuyến nghị)

- **Mỗi class:** 500 ảnh
- **Tổng:** 5,000 ảnh
- **Thời gian:** ~50 giờ

### Optimal (Tối ưu)

- **Mỗi class:** 1,000+ ảnh
- **Tổng:** 10,000+ ảnh
- **Thời gian:** ~100 giờ

## 🚀 Tăng Tốc Label

### 1. Dùng AI Pre-labeling (Roboflow)

```
1. Upload 100 ảnh đã label
2. Train model trên Roboflow
3. Dùng model pre-label 900 ảnh còn lại
4. Chỉ cần review & fix (nhanh hơn 5x)
```

### 2. Chia Team

```
Team 3 người:
- Người 1: Label Early Blight + Late Blight
- Người 2: Label Bacterial Spot + Septoria
- Người 3: Label các class còn lại

→ Xong trong 1 tuần thay vì 1 tháng
```

### 3. Label Batch

```
Thay vì label random:
→ Label theo folder (1 disease 1 lúc)
→ Nhanh hơn vì quen pattern
```

## 📁 Output Format

### Cấu Trúc Thư Mục

```
data/yolo_tomato_detection/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   ├── val/
│   │   ├── img3.jpg
│   └── test/
│       ├── img4.jpg
├── labels/
│   ├── train/
│   │   ├── img1.txt
│   │   ├── img2.txt
│   ├── val/
│   │   ├── img3.txt
│   └── test/
│       ├── img4.txt
└── data.yaml
```

### File Label (YOLO Format)

**img1.txt:**
```
0 0.5 0.3 0.2 0.15
0 0.7 0.6 0.18 0.12
1 0.3 0.8 0.25 0.2
```

**Format:**
```
class_id center_x center_y width height
```

**Giải thích:**
- `class_id`: 0-9 (theo classes.txt)
- `center_x, center_y`: Tọa độ tâm box (0-1, normalized)
- `width, height`: Kích thước box (0-1, normalized)

### data.yaml

```yaml
# Dataset config for YOLOv8
path: data/yolo_tomato_detection
train: images/train
val: images/val
test: images/test

# Classes
nc: 10  # number of classes
names:
  0: early_blight_lesion
  1: late_blight_lesion
  2: leaf_mold_spot
  3: bacterial_spot
  4: septoria_spot
  5: spider_mite_damage
  6: target_spot
  7: mosaic_pattern
  8: tylcv_symptom
  9: healthy_leaf
```

## ✅ Quality Check

### Sau Khi Label Xong

1. **Check số lượng:**
   ```bash
   python check_labels.py
   ```

2. **Visualize boxes:**
   ```bash
   python visualize_labels.py
   ```

3. **Validate format:**
   ```bash
   python validate_yolo_format.py
   ```

## 🎯 Next Steps

Sau khi label xong:

1. ✅ Split train/val/test (70/15/15)
2. ✅ Train YOLOv8 detection model
3. ✅ Evaluate mAP (mean Average Precision)
4. ✅ Integrate vào pipeline hiện tại

## 📞 Tips & Tricks

### Nếu Mệt

- Label 50 ảnh/ngày thay vì 500 ảnh/lần
- Nghỉ 10 phút sau mỗi 100 ảnh
- Nghe nhạc trong khi label

### Nếu Không Chắc

- Skip ảnh đó (đừng label sai)
- Hỏi expert hoặc search Google Images
- Tham khảo PlantVillage dataset

### Nếu Muốn Nhanh

- Dùng Roboflow AI-assisted labeling
- Thuê labeler trên Upwork/Fiverr (~$5-10/100 ảnh)
- Dùng pre-trained model để pre-label

---

**Chúc may mắn với labeling! 🍀**

Nếu cần tool hoặc script hỗ trợ, hãy hỏi tôi!
