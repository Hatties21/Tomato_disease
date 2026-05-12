// frontend/src/pages/TomatoResult.jsx
import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import axios from 'axios';
import './TomatoResult.css';

const TomatoResult = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const [diagnosis, setDiagnosis] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const diseaseLabelsVi = {
    'Bacterial_Spot': 'Đốm Vi Khuẩn',
    'Early_Blight': 'Sương Mai Sớm',
    'Late_Blight': 'Sương Mai Muộn',
    'Leaf_Mold': 'Nấm Lá',
    'Septoria_Leaf_Spot': 'Đốm Lá Septoria',
    'Spider_Mites': 'Nhện Đỏ',
    'Target_Spot': 'Đốm Mục Tiêu',
    'Yellow_Leaf_Curl_Virus': 'Virus Xoăn Lá Vàng',
    'Mosaic_Virus': 'Virus Khảm',
    'Healthy': 'Khỏe Mạnh'
  };

  useEffect(() => {
    fetchDiagnosis();
  }, [id]);

  const fetchDiagnosis = async () => {
    setLoading(true);
    setError(null);

    try {
      const response = await axios.get(
        `http://localhost:5000/api/tomato/diagnosis/${id}`
      );
      setDiagnosis(response.data.data); // Backend returns { success: true, data: {...} }
    } catch (err) {
      console.error('Error fetching diagnosis:', err);
      setError(err.response?.data?.error?.message || 'Không thể tải thông tin chẩn đoán');
    } finally {
      setLoading(false);
    }
  };

  const handleBack = () => {
    navigate('/tomato-history');
  };

  const handleNewDiagnosis = () => {
    navigate('/tomato-diagnose');
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 90) return '#48bb78';
    if (confidence >= 70) return '#ecc94b';
    return '#f56565';
  };

  const formatDate = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleString('vi-VN', {
      year: 'numeric',
      month: 'long',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  if (loading) {
    return (
      <div className="tomato-result-container">
        <div className="loading-state">
          <div className="spinner"></div>
          <p>Đang tải thông tin chẩn đoán...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="tomato-result-container">
        <div className="error-state">
          <h2>❌ Lỗi</h2>
          <p>{error}</p>
          <div className="error-actions">
            <button onClick={fetchDiagnosis} className="btn-retry">
              🔄 Thử Lại
            </button>
            <button onClick={handleBack} className="btn-back">
              ← Quay Lại
            </button>
          </div>
        </div>
      </div>
    );
  }

  if (!diagnosis) {
    return (
      <div className="tomato-result-container">
        <div className="empty-state">
          <h2>📭 Không tìm thấy</h2>
          <p>Không tìm thấy thông tin chẩn đoán</p>
          <button onClick={handleBack} className="btn-back">
            ← Quay Lại
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="tomato-result-container">
      {/* Header */}
      <div className="result-header">
        <button onClick={handleBack} className="btn-back-header">
          ← Quay lại lịch sử
        </button>
        <h1>📊 Chi Tiết Chẩn Đoán</h1>
      </div>

      {/* Main Diagnosis Card */}
      <div 
        className="main-diagnosis-card"
        style={{ borderLeftColor: getConfidenceColor(diagnosis.confidence) }}
      >
        <div className="diagnosis-header">
          <div className="disease-name">
            <h2>{diseaseLabelsVi[diagnosis.diseaseClass] || diagnosis.diseaseClass}</h2>
            <p className="disease-class-en">{diagnosis.diseaseClass}</p>
          </div>
          <div 
            className="confidence-badge-large"
            style={{ backgroundColor: getConfidenceColor(diagnosis.confidence) }}
          >
            <div className="confidence-value">{diagnosis.confidence.toFixed(1)}%</div>
            <div className="confidence-label">Độ tin cậy</div>
          </div>
        </div>

        <div className="diagnosis-meta">
          <div className="meta-item">
            <span className="meta-icon">🕐</span>
            <div>
              <div className="meta-label">Thời gian chẩn đoán</div>
              <div className="meta-value">{formatDate(diagnosis.timestamp)}</div>
            </div>
          </div>

          <div className="meta-item">
            <span className="meta-icon">👤</span>
            <div>
              <div className="meta-label">User ID</div>
              <div className="meta-value">{diagnosis.userId}</div>
            </div>
          </div>

          {diagnosis.performance && (
            <div className="meta-item">
              <span className="meta-icon">⚡</span>
              <div>
                <div className="meta-label">Thời gian xử lý</div>
                <div className="meta-value">{diagnosis.performance.total_time_ms}ms</div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Top 3 Predictions */}
      {diagnosis.top3Predictions && diagnosis.top3Predictions.length > 0 && (
        <div className="predictions-card">
          <h3>📊 Top 3 Dự Đoán</h3>
          <div className="predictions-grid">
            {diagnosis.top3Predictions.map((pred, index) => (
              <div key={index} className="prediction-card">
                <div className="prediction-rank">#{index + 1}</div>
                <div className="prediction-content">
                  <h4>{diseaseLabelsVi[pred.diseaseClass] || pred.diseaseClass}</h4>
                  <p className="prediction-class-en">{pred.diseaseClass}</p>
                  <div className="prediction-confidence-bar">
                    <div 
                      className="confidence-fill"
                      style={{ 
                        width: `${pred.confidence}%`,
                        backgroundColor: getConfidenceColor(pred.confidence)
                      }}
                    ></div>
                  </div>
                  <div className="prediction-confidence-text">
                    {pred.confidence.toFixed(1)}%
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Heatmap / Overlay */}
      {(diagnosis.overlayImagePath || diagnosis.heatmapImagePath) && (
        <div className="heatmap-card">
          <h3>🔥 Grad-CAM Overlay</h3>
          <p className="heatmap-description">
            Ảnh gốc được phủ lớp heatmap để hiển thị vùng trên lá mà AI tập trung khi đưa ra chẩn đoán.
            Vùng màu đỏ/vàng là vùng quan trọng nhất.
          </p>
          <div className="heatmap-image">
            <img 
              src={`http://localhost:5000${diagnosis.overlayImagePath || diagnosis.heatmapImagePath}`} 
              alt="Grad-CAM Overlay"
              onError={(e) => {
                e.target.style.display = 'none';
                e.target.nextSibling.style.display = 'block';
              }}
            />
            <div className="image-error" style={{ display: 'none' }}>
              ⚠️ Không thể tải overlay
            </div>
          </div>
        </div>
      )}

      {/* Recommendation */}
      {diagnosis.recommendation && (
        <div className="recommendation-card">
          <h3>💊 Khuyến Nghị Điều Trị</h3>
          
          <div className="recommendation-grid">
            <div className="recommendation-item">
              <div className="recommendation-icon">🔍</div>
              <div className="recommendation-content">
                <h4>Triệu Chứng</h4>
                <p>{diagnosis.recommendation.symptoms}</p>
              </div>
            </div>

            <div className="recommendation-item">
              <div className="recommendation-icon">🦠</div>
              <div className="recommendation-content">
                <h4>Nguyên Nhân</h4>
                <p>{diagnosis.recommendation.cause}</p>
              </div>
            </div>

            <div className="recommendation-item">
              <div className="recommendation-icon">💉</div>
              <div className="recommendation-content">
                <h4>Cách Điều Trị</h4>
                <p>{diagnosis.recommendation.treatment}</p>
              </div>
            </div>

            <div className="recommendation-item">
              <div className="recommendation-icon">🛡️</div>
              <div className="recommendation-content">
                <h4>Phòng Ngừa</h4>
                <p>{diagnosis.recommendation.prevention}</p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Actions */}
      <div className="result-actions">
        <button onClick={handleNewDiagnosis} className="btn-new-diagnosis">
          🍅 Chẩn Đoán Mới
        </button>
        <button onClick={handleBack} className="btn-back-action">
          📋 Xem Lịch Sử
        </button>
      </div>
    </div>
  );
};

export default TomatoResult;
