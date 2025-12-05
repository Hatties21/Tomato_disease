# ✅ Pre-Push Checklist

Kiểm tra trước khi push lên GitHub để đảm bảo repository sạch sẽ và an toàn.

---

## 🔒 Security Check

### 1. Environment Variables
- [ ] Đã xóa tất cả file `.env` (chỉ giữ `.env.example`)
- [ ] Không có API keys trong code
- [ ] Không có passwords trong code
- [ ] `SESSION_SECRET` không phải giá trị mặc định

```bash
# Check for .env files
find . -name ".env" -not -path "*/node_modules/*"

# Should only see .env.example files
```

### 2. Credentials
- [ ] Đã xóa `ADMIN_CREDENTIALS.md`
- [ ] Không có private keys (.pem, .key)
- [ ] Không có certificates trong repo

```bash
# Check for credential files
find . -name "*credentials*" -o -name "*.pem" -o -name "*.key"
```

---

## 🗑️ Clean Up Large Files

### 1. ML Models
- [ ] Xóa trained models (sẽ được ignore bởi .gitignore)
- [ ] Chỉ giữ `.gitkeep` trong `models/`

```bash
# Remove models (they'll be regenerated)
rm -f models/*.pkl models/*.h5 models/*.keras
```

### 2. Uploaded Files
- [ ] Xóa user uploads
- [ ] Xóa temporary files

```bash
# Clean uploads
rm -rf backend/uploads/*
rm -rf backend/tmp/*
```

### 3. Datasets
- [ ] Xóa large CSV files (hoặc thêm vào .gitignore)
- [ ] Chỉ giữ sample datasets nếu cần

```bash
# Check dataset sizes
du -sh data/*.csv

# Remove large files
rm -f data/large_dataset.csv
```

### 4. Node Modules
- [ ] Đã có trong .gitignore
- [ ] Không commit `node_modules/`

```bash
# Verify node_modules is ignored
git check-ignore node_modules/
```

### 5. Python Virtual Environments
- [ ] Đã có trong .gitignore
- [ ] Không commit `.venv/`, `venv/`

```bash
# Verify venv is ignored
git check-ignore ml_service/.venv/
```

---

## 📝 Documentation Check

- [ ] README.md đã cập nhật
- [ ] SETUP.md có hướng dẫn đầy đủ
- [ ] API documentation đầy đủ
- [ ] Comments trong code rõ ràng
- [ ] Có LICENSE file

---

## 🧪 Testing

- [ ] All tests pass
- [ ] No console errors
- [ ] Application runs successfully

```bash
# Test backend
cd backend && npm start

# Test frontend
cd frontend && npm start

# Test ML service
cd ml_service && python server.py
```

---

## 📦 Dependencies

- [ ] `package.json` đã cập nhật
- [ ] `requirements.txt` đã cập nhật
- [ ] Không có unused dependencies

```bash
# Check for unused npm packages
npx depcheck

# Check Python packages
pip list
```

---

## 🎨 Code Quality

- [ ] Code formatted properly
- [ ] No debug console.logs
- [ ] No commented-out code blocks
- [ ] Meaningful variable names

```bash
# Search for console.log
grep -r "console.log" frontend/src/

# Search for debugger
grep -r "debugger" frontend/src/
```

---

## 📊 Repository Size

```bash
# Check repository size
du -sh .git

# Check largest files
git ls-files | xargs du -h | sort -rh | head -20

# If repo is too large (>100MB), consider:
# - Using Git LFS for large files
# - Removing large files from history
# - Splitting into multiple repos
```

---

## 🔍 Final Checks

### 1. Git Status
```bash
git status

# Should not see:
# - .env files
# - node_modules/
# - .venv/
# - *.pkl, *.h5, *.keras
# - uploads/
# - *.log
```

### 2. Git Diff
```bash
git diff

# Review all changes before committing
```

### 3. Commit Message
```bash
# Use meaningful commit messages
git commit -m "feat: add new feature"
git commit -m "fix: resolve bug"
git commit -m "docs: update README"
```

---

## 🚀 Ready to Push!

```bash
# Add files
git add .

# Commit
git commit -m "your message"

# Push
git push origin main
```

---

## ⚠️ Common Mistakes to Avoid

1. ❌ Pushing `.env` files
2. ❌ Pushing `node_modules/`
3. ❌ Pushing trained ML models
4. ❌ Pushing user uploads
5. ❌ Pushing credentials
6. ❌ Pushing large datasets
7. ❌ Pushing temporary files
8. ❌ Pushing IDE config (`.vscode/`, `.idea/`)

---

## 📋 Quick Command

```bash
# Run all checks at once
echo "Checking for sensitive files..."
find . -name ".env" -not -path "*/node_modules/*" && \
find . -name "*credentials*" && \
git status && \
echo "✅ All checks passed!"
```

---

## 🆘 If You Accidentally Pushed Sensitive Data

```bash
# Remove file from git history
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch path/to/file" \
  --prune-empty --tag-name-filter cat -- --all

# Force push
git push origin --force --all

# Then:
# 1. Rotate all exposed credentials
# 2. Change all passwords
# 3. Regenerate API keys
```

---

**Remember: Once pushed to GitHub, consider it public forever!** 🔒
