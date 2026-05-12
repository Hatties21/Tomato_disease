import React, { useState } from 'react';
import './FeedbackModal.css';

const DISEASE_OPTIONS = [
  { value: 'Tomato___Bacterial_spot', label: 'Đốm vi khuẩn (Bacterial Spot)' },
  { value: 'Tomato___Early_blight', label: 'Bệnh héo sớm (Early Blight)' },
  { value: 'Tomato___Late_blight', label: 'Bệnh héo muộn (Late Blight)' },
  { value: 'Tomato___Leaf_Mold', label: 'Nấm lá (Leaf Mold)' },
  { value: 'Tomato___Septoria_leaf_spot', label: 'Đốm lá Septoria (Septoria Leaf Spot)' },
  { value: 'Tomato___Spider_mites Two-spotted_spider_mite', label: 'Nhện đỏ (Spider Mites)' },
  { value: 'Tomato___Target_Spot', label: 'Đốm bia (Target Spot)' },
  { value: 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', label: 'Virus vàng lá và cuộn lá cà chua (TYLCV)' },
  { value: 'Tomato___Tomato_mosaic_virus', label: 'Virus khảm lá cà chua (Mosaic Virus)' },
  { value: 'Tomato___healthy', label: 'Khỏe mạnh (Healthy)' }
];

function FeedbackModal({ isOpen, onClose, diagnosisData }) {
  const [correctClass, setCorrectClass] = useState('');
  const [comment, setComment] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitStatus, setSubmitStatus] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (!correctClass) {
      alert('Vui lòng chọn kết quả đúng');
      return;
    }

    setIsSubmitting(true);
    setSubmitStatus(null);

    try {
      const response = await fetch('http://localhost:7000/api/feedback', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          image_path: diagnosisData.imagePath,
          predicted_class: diagnosisData.predictedClass,
          predicted_confidence: diagnosisData.confidence,
          correct_class: correctClass,
          user_comment: comment
        })
      });

      const data = await response.json();

      if (data.success) {
        setSubmitStatus({
          type: 'success',
          message: data.message,
          stats: data.stats
        });
        
        // Auto close after 3 seconds
        setTimeout(() => {
          onClose();
          setCorrectClass('');
          setComment('');
          setSubmitStatus(null);
        }, 3000);
      } else {
        setSubmitStatus({
          type: 'error',
          message: data.error || 'Có lỗi xảy ra'
        });
      }
    } catch (error) {
      console.error('Feedback submission error:', error);
      setSubmitStatus({
        type: 'error',
        message: 'Không thể kết nối đến server'
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="feedback-modal-overlay" onClick={onClose}>
      <div className="feedback-modal" onClick={(e) => e.stopPropagation()}>
        <div className="feedback-modal-header">
          <h2>📝 Báo Cáo Kết Quả Sai</h2>
          <button className="close-button" onClick={onClose}>×</button>
        </div>

        <div className="feedback-modal-body">
          {submitStatus ? (
            <div className={`submit-status ${submitStatus.type}`}>
              <div className="status-icon">
                {submitStatus.type === 'success' ? '✅' : '❌'}
              </div>
              <p>{submitStatus.message}</p>
              {submitStatus.stats && (
                <div className="feedback-stats">
                  <p>📊 Tổng phản hồi: {submitStatus.stats.total_feedback}</p>
                  <p>🔄 Chưa sử dụng: {submitStatus.stats.unused_feedback}</p>
                  {submitStatus.stats.ready_for_retrain && (
                    <p className="ready-retrain">
                      ⚡ Đủ dữ liệu để train lại model!
                    </p>
                  )}
                </div>
              )}
            </div>
          ) : (
            <form onSubmit={handleSubmit}>
              <div className="diagnosis-info">
                <h3>Kết quả hiện tại:</h3>
                <div className="current-result">
                  <span className="label">Dự đoán:</span>
                  <span className="value">{diagnosisData?.predictedNameVi}</span>
                </div>
                <div className="current-result">
                  <span className="label">Độ tin cậy:</span>
                  <span className="value">{diagnosisData?.confidence}%</span>
                </div>
              </div>

              <div className="form-group">
                <label htmlFor="correctClass">
                  Kết quả đúng là gì? <span className="required">*</span>
                </label>
                <select
                  id="correctClass"
                  value={correctClass}
                  onChange={(e) => setCorrectClass(e.target.value)}
                  required
                  disabled={isSubmitting}
                >
                  <option value="">-- Chọn bệnh đúng --</option>
                  {DISEASE_OPTIONS.map(option => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-group">
                <label htmlFor="comment">
                  Ghi chú (tùy chọn)
                </label>
                <textarea
                  id="comment"
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="Ví dụ: Lá có nhiều đốm đen, không phải đốm nâu..."
                  rows="4"
                  disabled={isSubmitting}
                />
              </div>

              <div className="form-actions">
                <button
                  type="button"
                  className="btn-cancel"
                  onClick={onClose}
                  disabled={isSubmitting}
                >
                  Hủy
                </button>
                <button
                  type="submit"
                  className="btn-submit"
                  disabled={isSubmitting}
                >
                  {isSubmitting ? 'Đang gửi...' : 'Gửi báo cáo'}
                </button>
              </div>
            </form>
          )}
        </div>

        <div className="feedback-modal-footer">
          <p className="info-text">
            💡 Phản hồi của bạn sẽ giúp cải thiện độ chính xác của hệ thống.
            Khi đủ dữ liệu, model sẽ tự động được train lại.
          </p>
        </div>
      </div>
    </div>
  );
}

export default FeedbackModal;
