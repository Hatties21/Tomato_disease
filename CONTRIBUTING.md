# 🤝 Contributing Guide

Cảm ơn bạn đã quan tâm đến việc đóng góp cho dự án Health Prediction App!

---

## 📋 Quy trình đóng góp

### 1. Fork & Clone

```bash
# Fork repository trên GitHub
# Clone fork của bạn
git clone https://github.com/YOUR_USERNAME/Do_An_Tot_Nghiep.git
cd Do_An_Tot_Nghiep

# Add upstream remote
git remote add upstream https://github.com/ORIGINAL_OWNER/Do_An_Tot_Nghiep.git
```

### 2. Create Branch

```bash
# Update main branch
git checkout main
git pull upstream main

# Create feature branch
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

### 3. Make Changes

- Viết code
- Test kỹ
- Commit với message rõ ràng

### 4. Commit

```bash
git add .
git commit -m "feat: add new feature"
# or
git commit -m "fix: resolve bug in prediction"
```

**Commit message format:**
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation
- `style:` - Code style (formatting)
- `refactor:` - Code refactoring
- `test:` - Add tests
- `chore:` - Maintenance

### 5. Push & Pull Request

```bash
git push origin feature/your-feature-name
```

Tạo Pull Request trên GitHub với:
- Mô tả rõ ràng thay đổi
- Screenshots (nếu có UI changes)
- Link đến issue (nếu có)

---

## 🎯 Areas to Contribute

### Frontend
- [ ] UI/UX improvements
- [ ] New visualizations
- [ ] Accessibility features
- [ ] Mobile responsiveness
- [ ] Performance optimization

### Backend
- [ ] API improvements
- [ ] New endpoints
- [ ] Security enhancements
- [ ] Performance optimization
- [ ] Error handling

### ML Service
- [ ] New disease models
- [ ] Model accuracy improvements
- [ ] OCR enhancements
- [ ] Parser improvements
- [ ] Feature engineering

### Documentation
- [ ] README improvements
- [ ] API documentation
- [ ] Code comments
- [ ] Tutorials
- [ ] Translations

### Testing
- [ ] Unit tests
- [ ] Integration tests
- [ ] E2E tests
- [ ] Performance tests

---

## 📝 Code Style

### JavaScript/React
```javascript
// Use ES6+ features
const myFunction = (param) => {
  // Use meaningful names
  const userData = fetchUserData();
  
  // Add comments for complex logic
  // Calculate risk score based on multiple factors
  const riskScore = calculateRisk(userData);
  
  return riskScore;
};

// Use async/await
const fetchData = async () => {
  try {
    const response = await api.get('/endpoint');
    return response.data;
  } catch (error) {
    console.error('Error:', error);
    throw error;
  }
};
```

### Python
```python
# Follow PEP 8
def calculate_prediction(features):
    """
    Calculate disease prediction based on features.
    
    Args:
        features (dict): Patient features
        
    Returns:
        dict: Prediction results
    """
    # Use type hints
    result: dict = {}
    
    # Use meaningful variable names
    normalized_features = normalize_features(features)
    
    return result
```

---

## ✅ Before Submitting

### Checklist:
- [ ] Code follows project style
- [ ] All tests pass
- [ ] No console errors
- [ ] Documentation updated
- [ ] Commit messages are clear
- [ ] Branch is up to date with main

### Run Tests:
```bash
# Frontend tests
cd frontend
npm test

# Backend tests (if available)
cd backend
npm test

# Python tests
cd ml_service
pytest
```

### Check Linting:
```bash
# JavaScript
npm run lint

# Python
flake8 ml_service/
black ml_service/ --check
```

---

## 🐛 Reporting Bugs

### Bug Report Template:

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce:
1. Go to '...'
2. Click on '...'
3. See error

**Expected behavior**
What you expected to happen.

**Screenshots**
If applicable, add screenshots.

**Environment:**
- OS: [e.g. Windows 11]
- Browser: [e.g. Chrome 120]
- Node version: [e.g. 18.17.0]
- Python version: [e.g. 3.9.7]

**Additional context**
Any other context about the problem.
```

---

## 💡 Feature Requests

### Feature Request Template:

```markdown
**Is your feature request related to a problem?**
A clear description of the problem.

**Describe the solution you'd like**
What you want to happen.

**Describe alternatives you've considered**
Other solutions you've thought about.

**Additional context**
Any other context or screenshots.
```

---

## 📚 Resources

- [React Documentation](https://react.dev/)
- [Express Documentation](https://expressjs.com/)
- [MongoDB Documentation](https://docs.mongodb.com/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [TensorFlow Documentation](https://www.tensorflow.org/)

---

## 🙏 Thank You!

Every contribution helps make this project better. We appreciate your time and effort!

---

## 📞 Questions?

- Open an issue
- Email: your-email@example.com
- Discord: [Your Discord Server]

---

**Happy Contributing! 🎉**
