# 🛡️ Hệ Thống Phòng Chống Báo Cáo Giả

## 📋 Tổng Quan

Hệ thống feedback có thể bị lợi dụng bởi:
- **Spam/Flood**: User submit quá nhiều feedback trong thời gian ngắn
- **Malicious**: User cố tình báo cáo sai để phá hoại model
- **Low Quality**: Feedback chất lượng thấp, không đáng tin cậy
- **Duplicate**: Feedback trùng lặp
- **Inconsistent**: Feedback mâu thuẫn với nhau

## 🛡️ Các Lớp Bảo Vệ

### 1. Rate Limiting (Giới Hạn Tốc Độ)

**Mục đích**: Ngăn chặn spam/flood

**Cơ chế**:
- Giới hạn: **10 feedback/user/giờ**
- Tracking: Theo dõi timestamp của mỗi feedback
- Action: Reject nếu vượt quá giới hạn

**Ví dụ**:
```
User A submit 5 feedback trong 10 phút → ✅ OK
User A submit 11 feedback trong 1 giờ → ❌ REJECT
Message: "Vượt quá giới hạn 10 feedback/giờ. Vui lòng thử lại sau."
```

### 2. User Reputation (Uy Tín Người Dùng)

**Mục đích**: Track độ tin cậy của từng user

**Cơ chế**:
- Reputation score: 0.0 - 1.0
- Bắt đầu: 1.0 (perfect score)
- Feedback đúng: +0.05
- Feedback sai: -0.1
- Auto-block: Nếu > 50% feedback bị reject và > 10 rejections

**Ví dụ**:
```
User B:
- Total feedback: 20
- Accepted: 18
- Rejected: 2
- Reputation: 0.95 → ✅ High reputation, auto-accept

User C:
- Total feedback: 15
- Accepted: 5
- Rejected: 10
- Reputation: 0.35 → ⚠️ Low reputation, requires review
- Status: BLOCKED → ❌ Cannot submit more feedback
```

### 3. Confidence Threshold (Ngưỡng Độ Tin Cậy)

**Mục đích**: Chỉ chấp nhận feedback cho dự đoán có confidence cao

**Cơ chế**:
- Threshold: **70%**
- Nếu confidence < 70%: Feedback cần admin review
- Lý do: Dự đoán confidence thấp có thể đúng hoặc sai

**Ví dụ**:
```
Prediction: Early_Blight (95%) → Late_Blight
✅ Auto-accept (confidence cao, có thể sai)

Prediction: Early_Blight (55%) → Late_Blight
⚠️ Requires review (confidence thấp, không chắc)
```

### 4. Duplicate Detection (Phát Hiện Trùng Lặp)

**Mục đích**: Ngăn chặn submit cùng một feedback nhiều lần

**Cơ chế**:
- Hash image: MD5 hash của ảnh (resize 64x64)
- Check: Same image + same correction
- Action: Reject nếu trùng lặp

**Ví dụ**:
```
User D submit:
- Image: tomato1.jpg
- Predicted: Early_Blight
- Correct: Late_Blight
✅ Accepted

User D submit lại:
- Image: tomato1.jpg (same)
- Predicted: Early_Blight
- Correct: Late_Blight
❌ REJECT: "Feedback trùng lặp đã tồn tại"
```

### 5. Consistency Check (Kiểm Tra Tính Nhất Quán)

**Mục đích**: Phát hiện pattern đáng ngờ

**Cơ chế**:
- Track: Feedback patterns của mỗi user
- Alert: Nếu user luôn báo cáo cùng một pattern
- Example: Luôn báo cáo Early_Blight → Late_Blight

**Ví dụ**:
```
User E feedback history:
- Early_Blight → Late_Blight (15 times)
- Early_Blight → Late_Blight (16 times)
- Early_Blight → Late_Blight (17 times)

⚠️ WARNING: Pattern đáng ngờ
Action: Requires admin review
```

### 6. Consensus Voting (Bỏ Phiếu Đồng Thuận)

**Mục đích**: Cần nhiều users đồng ý mới chấp nhận

**Cơ chế**:
- Threshold: **3 users**
- Track: Số users đồng ý về cùng một correction
- Priority: Feedback có consensus cao được ưu tiên

**Ví dụ**:
```
Image: tomato_leaf.jpg
Predicted: Early_Blight

User F: Correct = Late_Blight (vote 1/3)
User G: Correct = Late_Blight (vote 2/3)
User H: Correct = Late_Blight (vote 3/3) ✅ CONSENSUS!

→ Feedback này rất đáng tin cậy, ưu tiên sử dụng
```

## 🔄 Quy Trình Validation

```
User submit feedback
        ↓
┌───────────────────────────────────────┐
│  1. Rate Limiting Check               │
│  - Max 10 feedback/hour               │
│  - Reject if exceeded                 │
└───────────────────────────────────────┘
        ↓
┌───────────────────────────────────────┐
│  2. User Reputation Check             │
│  - Get reputation score               │
│  - Block if reputation < 0.3          │
│  - Auto-accept if reputation > 0.8    │
└───────────────────────────────────────┘
        ↓
┌───────────────────────────────────────┐
│  3. Confidence Threshold Check        │
│  - Require review if confidence < 70% │
└───────────────────────────────────────┘
        ↓
┌───────────────────────────────────────┐
│  4. Duplicate Detection               │
│  - Hash image                         │
│  - Check if exists                    │
│  - Reject if duplicate                │
└───────────────────────────────────────┘
        ↓
┌───────────────────────────────────────┐
│  5. Consistency Check                 │
│  - Check user's feedback history      │
│  - Flag if suspicious pattern         │
└───────────────────────────────────────┘
        ↓
┌───────────────────────────────────────┐
│  6. Consensus Voting                  │
│  - Track votes for same correction    │
│  - Increase priority if consensus     │
└───────────────────────────────────────┘
        ↓
┌───────────────────────────────────────┐
│  Decision                             │
│  - Auto-accept: High reputation       │
│  - Requires review: Low confidence    │
│  - Reject: Failed checks              │
└───────────────────────────────────────┘
```

## 📊 Database Schema

### user_reputation Table

```sql
CREATE TABLE user_reputation (
    user_id TEXT PRIMARY KEY,
    total_feedback INTEGER DEFAULT 0,
    accepted_feedback INTEGER DEFAULT 0,
    rejected_feedback INTEGER DEFAULT 0,
    reputation_score REAL DEFAULT 1.0,
    is_blocked BOOLEAN DEFAULT 0,
    last_feedback_time DATETIME,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### feedback_validation Table

```sql
CREATE TABLE feedback_validation (
    feedback_id INTEGER PRIMARY KEY,
    validation_status TEXT DEFAULT 'pending',  -- pending, approved, rejected
    validation_reason TEXT,
    requires_review BOOLEAN DEFAULT 0,
    reviewed_by TEXT,
    reviewed_at DATETIME,
    FOREIGN KEY (feedback_id) REFERENCES feedback(id)
);
```

### feedback_consensus Table

```sql
CREATE TABLE feedback_consensus (
    image_hash TEXT,
    predicted_class TEXT,
    correct_class TEXT,
    vote_count INTEGER DEFAULT 1,
    user_ids TEXT,  -- Comma-separated user IDs
    PRIMARY KEY (image_hash, predicted_class, correct_class)
);
```

## 🎯 Các Trường Hợp Xử Lý

### Case 1: User Uy Tín Cao

```
User: john_doe
Reputation: 0.95
Feedback: Early_Blight → Late_Blight
Confidence: 95%

Validation:
✅ Rate limit: OK
✅ Reputation: High (0.95)
✅ Confidence: High (95%)
✅ Not duplicate
✅ Consistent

Decision: ✅ AUTO-ACCEPT
Message: "Feedback được chấp nhận (user uy tín)"
```

### Case 2: User Mới

```
User: new_user
Reputation: 1.0 (default)
Feedback: Early_Blight → Late_Blight
Confidence: 95%

Validation:
✅ Rate limit: OK
✅ Reputation: Perfect (1.0)
✅ Confidence: High (95%)
✅ Not duplicate
✅ Consistent

Decision: ✅ AUTO-ACCEPT
Message: "Feedback hợp lệ"
```

### Case 3: Confidence Thấp

```
User: jane_smith
Reputation: 0.85
Feedback: Early_Blight → Late_Blight
Confidence: 55%

Validation:
✅ Rate limit: OK
✅ Reputation: High (0.85)
⚠️ Confidence: Low (55%)
✅ Not duplicate
✅ Consistent

Decision: ⚠️ REQUIRES REVIEW
Message: "Feedback cần được admin xem xét"
```

### Case 4: Spam/Flood

```
User: spammer
Reputation: 0.7
Feedback: 11th feedback in 1 hour

Validation:
❌ Rate limit: EXCEEDED (11 > 10)

Decision: ❌ REJECT
Message: "Vượt quá giới hạn 10 feedback/giờ. Vui lòng thử lại sau."
```

### Case 5: User Bị Chặn

```
User: bad_actor
Reputation: 0.2
Total feedback: 20
Rejected: 15 (75%)
Status: BLOCKED

Validation:
❌ User blocked

Decision: ❌ REJECT
Message: "User bị chặn do vi phạm quy định"
```

### Case 6: Feedback Trùng Lặp

```
User: duplicate_user
Feedback: Same image + same correction as before

Validation:
✅ Rate limit: OK
✅ Reputation: OK
✅ Confidence: OK
❌ Duplicate: Found existing

Decision: ❌ REJECT
Message: "Feedback trùng lặp đã tồn tại"
```

### Case 7: Pattern Đáng Ngờ

```
User: suspicious_user
Feedback history:
- Early_Blight → Late_Blight (12 times)
- Early_Blight → Late_Blight (13 times)

Validation:
✅ Rate limit: OK
✅ Reputation: OK
✅ Confidence: OK
✅ Not duplicate
⚠️ Inconsistent: Suspicious pattern

Decision: ⚠️ REQUIRES REVIEW
Message: "Feedback cần được admin xem xét"
```

## 🔧 Admin Review System

### Xem Feedback Cần Review

```python
from feedback_validator import get_validator

validator = get_validator()
pending = validator.get_pending_reviews()

for feedback in pending:
    print(f"ID: {feedback['id']}")
    print(f"Image: {feedback['image_path']}")
    print(f"Predicted: {feedback['predicted_class']}")
    print(f"Correct: {feedback['correct_class']}")
    print(f"Confidence: {feedback['confidence']}")
    print(f"Reason: {feedback['reason']}")
    print()
```

### Approve Feedback

```python
validator.approve_feedback(
    feedback_id=123,
    admin_id="admin_user"
)
```

### Reject Feedback

```python
validator.reject_feedback(
    feedback_id=124,
    admin_id="admin_user",
    reason="Feedback không chính xác, ảnh không rõ"
)
```

## 📈 Monitoring & Analytics

### Xem Reputation của Users

```sql
SELECT user_id, reputation_score, total_feedback, 
       accepted_feedback, rejected_feedback, is_blocked
FROM user_reputation
ORDER BY reputation_score DESC
LIMIT 10;
```

### Xem Feedback Cần Review

```sql
SELECT f.id, f.predicted_class, f.correct_class, 
       fv.validation_reason, f.timestamp
FROM feedback f
JOIN feedback_validation fv ON f.id = fv.feedback_id
WHERE fv.validation_status = 'pending'
AND fv.requires_review = 1
ORDER BY f.timestamp DESC;
```

### Xem Consensus Votes

```sql
SELECT predicted_class, correct_class, vote_count, user_ids
FROM feedback_consensus
WHERE vote_count >= 3
ORDER BY vote_count DESC;
```

## ⚙️ Cấu Hình

### Điều Chỉnh Ngưỡng

```python
# Trong feedback_validator.py

# Rate limiting
RATE_LIMIT_WINDOW = 3600  # 1 hour
MAX_FEEDBACK_PER_HOUR = 10  # Có thể tăng lên 20, 30

# Confidence threshold
MIN_CONFIDENCE_FOR_FEEDBACK = 70.0  # Có thể giảm xuống 60.0

# Reputation
MIN_USER_REPUTATION = 0.3  # Có thể tăng lên 0.5
AUTO_ACCEPT_REPUTATION = 0.8  # Có thể giảm xuống 0.7

# Consensus
CONSENSUS_THRESHOLD = 3  # Có thể tăng lên 5
```

## 🎯 Best Practices

### 1. Monitor Thường Xuyên

```bash
# Xem pending reviews hàng ngày
python -c "
from feedback_validator import get_validator
validator = get_validator()
pending = validator.get_pending_reviews()
print(f'Pending reviews: {len(pending)}')
"
```

### 2. Review Nhanh

- Review feedback trong vòng 24 giờ
- Approve feedback tốt để tăng reputation
- Reject feedback xấu để giảm reputation

### 3. Communicate Với Users

- Thông báo khi feedback được approve
- Giải thích khi feedback bị reject
- Khuyến khích feedback chất lượng cao

### 4. Adjust Thresholds

- Bắt đầu với thresholds nghiêm ngặt
- Điều chỉnh dựa trên data thực tế
- Monitor false positive/negative rates

## 🚨 Xử Lý Tình Huống Khẩn Cấp

### Tình Huống 1: Mass Spam Attack

```bash
# Block tất cả feedback từ IP/user cụ thể
sqlite3 data/feedback/feedback.db "
UPDATE user_reputation 
SET is_blocked = 1 
WHERE user_id = 'spammer_id';
"
```

### Tình Huống 2: Coordinated Attack

```bash
# Tăng consensus threshold tạm thời
# Trong feedback_validator.py
CONSENSUS_THRESHOLD = 5  # Tăng từ 3 lên 5
```

### Tình Huống 3: False Positives

```bash
# Giảm thresholds nếu quá nhiều feedback tốt bị reject
MIN_CONFIDENCE_FOR_FEEDBACK = 60.0  # Giảm từ 70
MIN_USER_REPUTATION = 0.2  # Giảm từ 0.3
```

## 📊 Metrics Quan Trọng

### Validation Metrics

```
Total Feedback: 100
├── Auto-accepted: 70 (70%)
├── Requires review: 20 (20%)
└── Rejected: 10 (10%)

Rejection Reasons:
├── Rate limit: 3 (30%)
├── Duplicate: 4 (40%)
├── User blocked: 2 (20%)
└── Low confidence: 1 (10%)
```

### User Metrics

```
Total Users: 50
├── High reputation (>0.8): 30 (60%)
├── Medium reputation (0.5-0.8): 15 (30%)
├── Low reputation (<0.5): 3 (6%)
└── Blocked: 2 (4%)
```

### Consensus Metrics

```
Feedback with Consensus (≥3 votes): 25
├── 3 votes: 15
├── 4 votes: 7
├── 5 votes: 2
└── 6+ votes: 1
```

## 🎉 Kết Luận

Hệ thống phòng chống báo cáo giả đã được tích hợp với **6 lớp bảo vệ**:

1. ✅ Rate Limiting - Ngăn spam
2. ✅ User Reputation - Track độ tin cậy
3. ✅ Confidence Threshold - Lọc feedback chất lượng thấp
4. ✅ Duplicate Detection - Ngăn trùng lặp
5. ✅ Consistency Check - Phát hiện pattern đáng ngờ
6. ✅ Consensus Voting - Xác nhận bằng đa số

**Model của bạn được bảo vệ khỏi feedback giả! 🛡️**

---

**Hệ thống an toàn và đáng tin cậy! 🚀**
