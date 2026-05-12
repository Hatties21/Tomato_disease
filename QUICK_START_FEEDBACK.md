# ⚡ Quick Start - Hệ Thống Feedback

## 🚀 Khởi Động Nhanh (5 Phút)

### Bước 1: Start Backend (Terminal 1)
```bash
cd tomato_disease/ml_service/tomato
python server.py
```

**Kết quả:**
```
================================================================================
Starting Tomato Disease Detection API Server
Host: 0.0.0.0
Port: 7000
Number of classes: 10
================================================================================
 * Running on http://0.0.0.0:7000
```

### Bước 2: Start Frontend (Terminal 2)
```bash
cd tomato_disease/frontend
npm start
```

**Kết quả:**
```
Compiled successfully!

You can now view frontend in the browser.

  Local:            http://localhost:3000
  On Your Network:  http://192.168.1.x:3000
```

### Bước 3: Test Feedback (Browser)

1. **Mở browser**: `http://localhost:3000`

2. **Upload ảnh lá cà chua**
   - Click "Chọn ảnh lá cà chua"
   - Chọn file JPG/PNG

3. **Chẩn đoán**
   - Click "🔍 Chẩn Đoán"
   - Đợi kết quả (2-5 giây)

4. **Xem kết quả**
   ```
   🍅 Bệnh héo sớm (Early Blight)
   Độ tin cậy: 95.5%
   ```

5. **Báo cáo nếu sai**
   - Click **"📝 Kết quả sai? Báo cáo ngay"**
   - Modal hiển thị

6. **Chọn bệnh đúng**
   - Dropdown: Chọn "Bệnh héo muộn (Late Blight)"
   - Ghi chú (tùy chọn): "Lá có đốm đen"

7. **Submit**
   - Click "Gửi báo cáo"
   - Xem thông báo thành công:
   ```
   ✅ Cảm ơn bạn đã báo cáo!
   📊 Tổng phản hồi: 1
   🔄 Chưa sử dụng: 1
   ```

8. **Done!** 🎉

## 📊 Kiểm Tra Feedback (Terminal 3)

```bash
cd tomato_disease/ml_service/tomato
python test_feedback_system.py
```

**Kết quả:**
```
================================================================================
TESTING FEEDBACK SYSTEM
================================================================================

📊 Current Statistics:
   Total feedback: 1
   Unused feedback: 1
   Ready for retrain: ❌ NO
   ⏳ Need 49 more feedback samples to retrain

📈 Feedback by class:
   Tomato___Late_blight: 1 samples

✅ Feedback system is working correctly!
```

## 🔄 Thu Thập Thêm Feedback

Lặp lại Bước 3 nhiều lần với các ảnh khác nhau để thu thập 50+ feedback samples.

**Mẹo:**
- Sử dụng ảnh từ các nguồn khác nhau
- Test với các loại bệnh khác nhau
- Báo cáo cả kết quả đúng và sai để có dữ liệu đa dạng

## 🏋️ Train Lại Model (Khi Đủ 50+ Feedback)

```bash
cd tomato_disease/ml_service/tomato
python retrain_with_feedback.py
```

**Thời gian:** 20-30 phút (CPU) hoặc 5-10 phút (GPU)

**Kết quả:**
```
================================================================================
AUTOMATIC RETRAINING WITH FEEDBACK
================================================================================

📊 Feedback Statistics:
   Total feedback: 52
   Unused feedback: 52
   Ready for retrain: True

🏋️  Fine-tuning model...
   Epochs: 10
   Learning Rate: 0.0001

Epoch 1/10: Val Acc 94.12%
Epoch 2/10: Val Acc 94.56%
...
Epoch 10/10: Val Acc 95.45% ✅

📊 Evaluating retrained model...
   New model accuracy: 95.20%

============================================================
IMPROVEMENT: +1.70%
============================================================

✅ New model is better! Deploying...
🎉 Retraining completed successfully!
```

## 🔄 Restart Backend (Sau Khi Train)

```bash
# Stop server hiện tại (Ctrl+C trong Terminal 1)

# Start lại
cd tomato_disease/ml_service/tomato
python server.py
```

Model mới sẽ được load tự động! 🎉

## 📝 Checklist

- [ ] Backend đang chạy (port 7000)
- [ ] Frontend đang chạy (port 3000)
- [ ] Upload ảnh thành công
- [ ] Chẩn đoán hoạt động
- [ ] Nút feedback hiển thị
- [ ] Modal feedback mở được
- [ ] Submit feedback thành công
- [ ] Database lưu feedback
- [ ] Stats hiển thị đúng

## 🎯 Mục Tiêu Ngắn Hạn

### Tuần 1
- [ ] Test hệ thống end-to-end
- [ ] Submit 10-20 feedback samples
- [ ] Verify database hoạt động

### Tuần 2
- [ ] Thu thập 30-50 feedback
- [ ] Monitor feedback stats
- [ ] Chuẩn bị cho retrain đầu tiên

### Tuần 3-4
- [ ] Đạt 50+ feedback
- [ ] Run retrain lần đầu
- [ ] Deploy model mới
- [ ] Test accuracy improvement

## 🐛 Troubleshooting Nhanh

### Backend không start
```bash
# Kiểm tra port 7000 có bị chiếm không
netstat -ano | findstr :7000

# Kill process nếu cần
taskkill /PID <PID> /F

# Start lại
python server.py
```

### Frontend không start
```bash
# Kiểm tra port 3000
netstat -ano | findstr :3000

# Kill process nếu cần
taskkill /PID <PID> /F

# Start lại
npm start
```

### Feedback không lưu
```bash
# Kiểm tra database
cd tomato_disease/ml_service/tomato
sqlite3 data/feedback/feedback.db "SELECT * FROM feedback;"

# Kiểm tra log
tail -f logs/app.log
```

### Modal không hiển thị
- Kiểm tra console trong browser (F12)
- Verify FeedbackModal.jsx được import
- Kiểm tra CSS được load

## 📚 Tài Liệu Chi Tiết

- **Hướng dẫn đầy đủ**: `HUONG_DAN_HE_THONG_FEEDBACK.md`
- **Workflow diagram**: `FEEDBACK_WORKFLOW.md`
- **Tổng kết**: `FEEDBACK_SYSTEM_SUMMARY.md`
- **Technical guide**: `ml_service/tomato/FEEDBACK_SYSTEM_GUIDE.md`

## 💡 Tips

1. **Test thường xuyên**: Mỗi ngày submit 5-10 feedback
2. **Đa dạng hóa**: Test với nhiều loại bệnh khác nhau
3. **Monitor stats**: Chạy `test_feedback_system.py` hàng ngày
4. **Backup quan trọng**: Model cũ được backup tự động
5. **Patience**: Cần 50+ feedback để retrain lần đầu

## 🎊 Kết Luận

Hệ thống feedback đã sẵn sàng! Bắt đầu thu thập feedback ngay hôm nay để cải thiện model! 🚀

**Happy coding! 💪**
