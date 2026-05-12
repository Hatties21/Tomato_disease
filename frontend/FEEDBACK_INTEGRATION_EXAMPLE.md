# 🔄 Cách Tích Hợp Feedback Button Vào TomatoDiagnose

## 📝 Bước 1: Import FeedbackModal

```javascript
// In TomatoDiagnose.jsx
import FeedbackModal from '../components/FeedbackModal';
```

## 📝 Bước 2: Add State

```javascript
const [showFeedbackModal, setShowFeedbackModal] = useState(false);
const [currentDiagnosisData, setCurrentDiagnosisData] = useState(null);
```

## 📝 Bước 3: Save Diagnosis Data

```javascript
// After successful diagnosis
const handleDiagnoseSuccess = (result, imagePath) => {
  // Save for feedback
  setCurrentDiagnosisData({
    imagePath: imagePath,
    predictedClass: result.disease_class,
    predictedNameVi: result.disease_name_vi,
    predictedNameEn: result.disease_name_en,
    confidence: result.confidence
  });
  
  // ... rest of your code
};
```

## 📝 Bước 4: Add Feedback Button

```javascript
// In the results section, after showing diagnosis
{diagnosisResult && (
  <div className="diagnosis-results">
    {/* Existing result display */}
    <div className="result-card">
      <h3>{diagnosisResult.disease_name_vi}</h3>
      <p>Độ tin cậy: {diagnosisResult.confidence}%</p>
    </div>
    
    {/* NEW: Feedback Button */}
    <div className="feedback-section">
      <button 
        className="feedback-button"
        onClick={() => setShowFeedbackModal(true)}
        title="Báo cáo nếu kết quả không chính xác"
      >
        <span className="icon">📝</span>
        <span className="text">Kết quả sai? Báo cáo ngay</span>
      </button>
      <p className="feedback-hint">
        Phản hồi của bạn giúp cải thiện độ chính xác
      </p>
    </div>
  </div>
)}
```

## 📝 Bước 5: Add FeedbackModal Component

```javascript
// At the end of your component, before closing tag
return (
  <div className="tomato-diagnose">
    {/* ... existing code ... */}
    
    {/* Feedback Modal */}
    <FeedbackModal
      isOpen={showFeedbackModal}
      onClose={() => setShowFeedbackModal(false)}
      diagnosisData={currentDiagnosisData}
    />
  </div>
);
```

## 🎨 Bước 6: Add CSS Styles

```css
/* Add to TomatoDiagnose.css */

.feedback-section {
  margin-top: 24px;
  padding: 20px;
  background-color: #f8f9fa;
  border-radius: 12px;
  text-align: center;
}

.feedback-button {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 12px 24px;
  background-color: #ff9800;
  color: white;
  border: none;
  border-radius: 8px;
  font-size: 16px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.3s;
  box-shadow: 0 2px 8px rgba(255, 152, 0, 0.3);
}

.feedback-button:hover {
  background-color: #f57c00;
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(255, 152, 0, 0.4);
}

.feedback-button .icon {
  font-size: 20px;
}

.feedback-hint {
  margin-top: 12px;
  font-size: 13px;
  color: #666;
}
```

## 📱 Complete Example

```javascript
import React, { useState } from 'react';
import FeedbackModal from '../components/FeedbackModal';
import './TomatoDiagnose.css';

function TomatoDiagnose() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [diagnosisResult, setDiagnosisResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  
  // Feedback state
  const [showFeedbackModal, setShowFeedbackModal] = useState(false);
  const [currentDiagnosisData, setCurrentDiagnosisData] = useState(null);

  const handleImageUpload = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedImage(file);
      // ... upload logic
    }
  };

  const handleDiagnose = async () => {
    setIsLoading(true);
    
    try {
      // Call API
      const response = await fetch('http://localhost:7000/api/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_path: uploadedImagePath })
      });
      
      const result = await response.json();
      
      if (result.success) {
        setDiagnosisResult(result);
        
        // Save for feedback
        setCurrentDiagnosisData({
          imagePath: uploadedImagePath,
          predictedClass: result.disease_class,
          predictedNameVi: result.disease_name_vi,
          predictedNameEn: result.disease_name_en,
          confidence: result.confidence
        });
      }
    } catch (error) {
      console.error('Diagnosis error:', error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="tomato-diagnose">
      <h1>Chẩn Đoán Bệnh Cà Chua</h1>
      
      {/* Upload Section */}
      <div className="upload-section">
        <input type="file" onChange={handleImageUpload} />
        <button onClick={handleDiagnose} disabled={!selectedImage || isLoading}>
          {isLoading ? 'Đang chẩn đoán...' : 'Chẩn đoán'}
        </button>
      </div>

      {/* Results Section */}
      {diagnosisResult && (
        <div className="results-section">
          <div className="result-card">
            <h2>{diagnosisResult.disease_name_vi}</h2>
            <p className="confidence">
              Độ tin cậy: {diagnosisResult.confidence}%
            </p>
            <p className="description">
              {diagnosisResult.recommendation?.symptoms}
            </p>
          </div>

          {/* Feedback Section */}
          <div className="feedback-section">
            <button 
              className="feedback-button"
              onClick={() => setShowFeedbackModal(true)}
            >
              <span className="icon">📝</span>
              <span className="text">Kết quả sai? Báo cáo ngay</span>
            </button>
            <p className="feedback-hint">
              💡 Phản hồi của bạn giúp cải thiện độ chính xác của hệ thống
            </p>
          </div>
        </div>
      )}

      {/* Feedback Modal */}
      <FeedbackModal
        isOpen={showFeedbackModal}
        onClose={() => setShowFeedbackModal(false)}
        diagnosisData={currentDiagnosisData}
      />
    </div>
  );
}

export default TomatoDiagnose;
```

## 🎯 User Flow

1. **User uploads image** → Diagnose
2. **System shows result** → "Early Blight, 95%"
3. **User sees "Kết quả sai?" button** → Clicks
4. **Modal opens** → Shows current result
5. **User selects correct class** → "Late Blight"
6. **User adds comment** (optional) → "Lá có đốm đen"
7. **User clicks "Gửi báo cáo"** → Submits
8. **System shows success** → "Cảm ơn! Đã nhận 52 phản hồi"
9. **Modal auto-closes** → Back to results

## 📊 Admin Dashboard (Optional)

Bạn có thể tạo admin page để xem feedback stats:

```javascript
// AdminDashboard.jsx
import React, { useEffect, useState } from 'react';

function AdminDashboard() {
  const [stats, setStats] = useState(null);

  useEffect(() => {
    fetch('http://localhost:7000/api/feedback/stats')
      .then(res => res.json())
      .then(data => setStats(data.stats));
  }, []);

  if (!stats) return <div>Loading...</div>;

  return (
    <div className="admin-dashboard">
      <h1>📊 Feedback Statistics</h1>
      
      <div className="stats-grid">
        <div className="stat-card">
          <h3>Total Feedback</h3>
          <p className="stat-value">{stats.total_feedback}</p>
        </div>
        
        <div className="stat-card">
          <h3>Unused Feedback</h3>
          <p className="stat-value">{stats.unused_feedback}</p>
        </div>
        
        <div className="stat-card">
          <h3>Ready for Retrain</h3>
          <p className="stat-value">
            {stats.ready_for_retrain ? '✅ Yes' : '❌ No'}
          </p>
        </div>
      </div>

      <div className="feedback-by-class">
        <h2>Feedback by Class</h2>
        {Object.entries(stats.feedback_by_class).map(([cls, count]) => (
          <div key={cls} className="class-row">
            <span>{cls}</span>
            <span>{count}</span>
          </div>
        ))}
      </div>

      <div className="confusion-pairs">
        <h2>Most Confused Pairs</h2>
        {stats.confusion_pairs.map(([pred, correct, count], idx) => (
          <div key={idx} className="confusion-row">
            <span>{pred}</span>
            <span>→</span>
            <span>{correct}</span>
            <span>({count} times)</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default AdminDashboard;
```

## ✅ Testing

1. **Test feedback submission:**
   ```bash
   # Start backend
   cd tomato_disease/ml_service/tomato
   python server.py
   
   # Start frontend
   cd tomato_disease/frontend
   npm start
   ```

2. **Submit test feedback:**
   - Upload image
   - Get diagnosis
   - Click "Báo cáo sai"
   - Select correct class
   - Submit

3. **Check database:**
   ```bash
   sqlite3 data/feedback/feedback.db "SELECT * FROM feedback;"
   ```

4. **Check stats:**
   ```bash
   python -c "from feedback_system import get_feedback_stats; print(get_feedback_stats())"
   ```

## 🎉 Done!

Bây giờ hệ thống của bạn có:
- ✅ Feedback button
- ✅ Feedback modal
- ✅ Database storage
- ✅ Automatic retrain (manual trigger)
- ✅ Model deployment

Người dùng có thể báo cáo kết quả sai và model sẽ tự động cải thiện! 🚀
