# Admin Account Setup Guide

## 📋 Tài khoản quản trị viên mặc định

Hệ thống đã được thiết lập với tài khoản admin sau:

```
Username: Nguyen Duc Toan
Password: 123456
Email: giautenbantoan@gmail.com
Phone: 0335066860
Role: admin
```

## 🔐 Đăng nhập

1. Truy cập: http://localhost:3000/login
2. Nhập username: `Nguyen Duc Toan`
3. Nhập password: `123456`
4. Nhấn "Đăng nhập"

## 🛠️ Tạo tài khoản admin mới

Nếu bạn muốn tạo thêm tài khoản admin:

```bash
cd backend
node seed-admin.js
```

Script sẽ hỏi:
- Username (tên đăng nhập)
- Password (tối thiểu 6 ký tự)
- Full Name (họ tên đầy đủ)
- Email (tùy chọn)
- Phone (tùy chọn)

## 📊 Phân quyền trong hệ thống

### 1. **Admin** (Quản trị viên)
- Quản lý tất cả users (patients, doctors)
- Xem/sửa/xóa tài khoản
- Kích hoạt/vô hiệu hóa tài khoản
- Xác thực tài khoản bác sĩ
- Xem toàn bộ lịch sử chẩn đoán
- Quản lý hệ thống

### 2. **Doctor** (Bác sĩ)
- Cần được admin xác thực trước khi sử dụng
- Xem hồ sơ bệnh nhân được gán
- Thực hiện chẩn đoán
- Review kết quả AI
- Quản lý hồ sơ bệnh án

### 3. **Patient** (Bệnh nhân)
- Tự động được kích hoạt khi đăng ký
- Thực hiện tự chẩn đoán
- Xem lịch sử chẩn đoán của mình
- Quản lý thông tin cá nhân

## 🔒 Bảo mật

### Thay đổi mật khẩu mặc định

**Quan trọng:** Vì lý do bảo mật, nên đổi mật khẩu admin mặc định ngay sau khi đăng nhập lần đầu.

Có 2 cách:

#### Cách 1: Qua giao diện web (nếu có chức năng)
1. Đăng nhập với tài khoản admin
2. Vào Settings → Change Password
3. Nhập mật khẩu mới

#### Cách 2: Qua MongoDB
```bash
# Connect to MongoDB
mongosh

# Switch to database
use medical_db

# Update password (replace with your new hashed password)
db.users.updateOne(
  { username: "Nguyen Duc Toan" },
  { $set: { password: "<new_hashed_password>" } }
)
```

Hoặc tạo script Node.js để đổi mật khẩu:
```javascript
const bcrypt = require('bcrypt');
// ... your mongoose connection ...

async function changePassword(username, newPassword) {
  const hash = await bcrypt.hash(newPassword, 10);
  await User.findOneAndUpdate(
    { username },
    { $set: { password: hash } }
  );
  console.log('Password updated!');
}

changePassword('Nguyen Duc Toan', 'your_new_secure_password');
```

## 📁 Cấu trúc files

```
backend/
├── seed-admin.js          # Script tạo admin account
├── ADMIN_CREDENTIALS.md   # File này - hướng dẫn admin
├── server.js              # Backend server
└── .env                   # Environment variables (chứa MONGO_URI)
```

## 🚀 Khởi động hệ thống

### 1. Backend (Node.js)
```bash
cd backend
npm install
node server.js
```
Server chạy tại: http://localhost:3001

### 2. ML Service (Python)
```bash
cd ml_service
python app.py
```
Service chạy tại: http://localhost:5000

### 3. Frontend (React)
```bash
cd frontend
npm install
npm start
```
App chạy tại: http://localhost:3000

## 🔧 Troubleshooting

### Không đăng nhập được?

1. **Kiểm tra MongoDB có chạy không:**
   ```bash
   # Check MongoDB status
   net start MongoDB
   ```

2. **Kiểm tra tài khoản có tồn tại không:**
   ```bash
   cd backend
   node seed-admin.js
   # Sẽ hiển thị admin hiện có
   ```

3. **Kiểm tra role và isActive:**
   ```javascript
   // In MongoDB shell
   db.users.findOne({ username: "Nguyen Duc Toan" })
   // Phải có: role: "admin", isActive: true, isVerified: true
   ```

### Quên mật khẩu admin?

Chạy lại script để reset:
```bash
cd backend
node seed-admin.js
```
Chọn "yes" khi được hỏi có muốn tạo admin mới.

## 📞 Liên hệ

Nếu có vấn đề, liên hệ:
- Email: giautenbantoan@gmail.com
- Phone: 0335066860

---

**Lưu ý:** File này chứa thông tin nhạy cảm. Không commit lên Git repository công khai!
