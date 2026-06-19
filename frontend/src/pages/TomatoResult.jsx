import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import api from '../services/api';
import './TomatoResult.css';

const TomatoResult = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const { user, isAuthenticated } = useAuth();
  const [diagnosis, setDiagnosis] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const diseaseLabelsVi = {
    Bacterial_Spot: 'Đốm Vi Khuẩn',
    Early_Blight: 'Sương Mai Sớm',
    Late_Blight: 'Sương Mai Muộn',
    Leaf_Mold: 'Nấm Lá',
    Septoria_Leaf_Spot: 'Đốm Lá Septoria',
    Spider_Mites: 'Nhện Đỏ',
    Target_Spot: 'Đốm Mục Tiêu',
    Yellow_Leaf_Curl_Virus: 'Virus Xoăn Lá Vàng',
    Mosaic_Virus: 'Virus Khảm',
    Healthy: 'Khỏe Mạnh',
  };

  useEffect(() => {
    fetchDiagnosis();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const fetchDiagnosis = async () => {
    setLoading(true);
    setError(null);

    try {
      const userId = isAuthenticated && user?._id ? user._id : 'anonymous';
      const response = await api.get(`/api/tomato/diagnosis/${id}`, {
        params: { userId: userId }  // Gửi userId để verify ownership
      });
      setDiagnosis(response.data.data);
    } catch (err) {
      setError(err.response?.data?.error?.message || 'Không thể tải thông tin chẩn đoán.');
    } finally {
      setLoading(false);
    }
  };

  const handleBack = () => navigate('/tomato-history');
  const handleNewDiagnosis = () => navigate('/tomato-diagnose');

  const getConfidenceColor = (confidence) => {
    if (confidence >= 90) return '#1f7a4d';
    if (confidence >= 70) return '#9a6b11';
    return '#9b2c2c';
  };

  const formatDate = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleString('vi-VN', {
      year: 'numeric',
      month: 'long',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  };

  const normalizeSeverity = (value) => {
    if (!value || value.severity === 'unknown') return null;

    const affectedPercentage =
      typeof value.affectedPercentage === 'number'
        ? value.affectedPercentage
        : (typeof value.affected_percentage === 'number' ? value.affected_percentage : 0);

    return {
      label: value.severityVi || value.severity_vi || value.severityEn || value.severity_en || value.severity,
      color: value.severityColor || value.severity_color || '#6b7280',
      affectedPercentage: Math.max(0, Math.min(100, affectedPercentage)),
    };
  };

  if (loading) {
    return (
      <div className="tomato-result-container">
        <div className="loading-state">
          <div className="spinner" />
          <p>Đang tải thông tin chẩn đoán...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="tomato-result-container">
        <div className="error-state">
          <h2>Không thể tải dữ liệu</h2>
          <p>{error}</p>
          <div className="error-actions">
            <button onClick={fetchDiagnosis} className="btn-retry">
              Thử lại
            </button>
            <button onClick={handleBack} className="btn-back">
              Quay lại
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
          <h2>Không tìm thấy kết quả</h2>
          <p>Không có bản ghi phù hợp với ID được yêu cầu.</p>
          <button onClick={handleBack} className="btn-back">
            Quay lại
          </button>
        </div>
      </div>
    );
  }

  const severity = normalizeSeverity(diagnosis.severity);

  return (
    <div className="tomato-result-container">
      <div className="result-header">
        <button onClick={handleBack} className="btn-back-header">
          Quay lại lịch sử
        </button>
        <h1>Chi Tiết Chẩn Đoán</h1>
      </div>

      <div className="main-diagnosis-card" style={{ borderLeftColor: getConfidenceColor(diagnosis.confidence) }}>
        <div className="diagnosis-header">
          <div className="disease-name">
            <h2>{diseaseLabelsVi[diagnosis.diseaseClass] || diagnosis.diseaseClass}</h2>
            <p className="disease-class-en">{diagnosis.diseaseClass}</p>
          </div>
          {/* Ẩn độ tin cậy
          <div className="confidence-badge-large" style={{ backgroundColor: getConfidenceColor(diagnosis.confidence) }}>
            <div className="confidence-value">{diagnosis.confidence.toFixed(1)}%</div>
            <div className="confidence-label">Độ tin cậy</div>
          </div>
          */}
        </div>

        <div className="diagnosis-meta">
          <div className="meta-item">
            <div>
              <div className="meta-label">Thời gian chẩn đoán</div>
              <div className="meta-value">{formatDate(diagnosis.timestamp)}</div>
            </div>
          </div>
          <div className="meta-item">
            <div>
              <div className="meta-label">User ID</div>
              <div className="meta-value">{diagnosis.userId}</div>
            </div>
          </div>
          {diagnosis.processingTime && (
            <div className="meta-item">
              <div>
                <div className="meta-label">Thời gian xử lý</div>
                <div className="meta-value">{diagnosis.processingTime}ms</div>
              </div>
            </div>
          )}
        </div>
      </div>

      {severity && (
        <div className="severity-card">
          <div className="severity-card-header">
            <div>
              <h3>Mức Độ Bệnh</h3>
              <p>Ước tính từ diện tích các vùng bệnh được phát hiện.</p>
            </div>
            <span className="severity-pill" style={{ backgroundColor: severity.color }}>
              {severity.label}
            </span>
          </div>
          <div className="severity-meter progress-modern">
            <div
              className="severity-meter-fill progress-modern-bar"
              style={{ width: `${severity.affectedPercentage}%`, backgroundColor: severity.color }}
            />
          </div>
          <div className="severity-card-footer">
            <span>Vùng ảnh hưởng</span>
            <strong>{severity.affectedPercentage.toFixed(1)}%</strong>
          </div>
        </div>
      )}

      {diagnosis.top3Predictions && diagnosis.top3Predictions.length > 0 && (
        <div className="predictions-card">
          <h3>Top 3 Dự Đoán</h3>
          <div className="predictions-grid">
            {diagnosis.top3Predictions.map((pred, index) => {
              const cls = pred.class || pred.diseaseClass;
              const conf = typeof pred.confidence === 'number' ? pred.confidence : 0;
              return (
                <div key={index} className="prediction-card">
                  <div className="prediction-rank">#{index + 1}</div>
                  <div className="prediction-content">
                    <h4>{pred.nameVi || pred.name_vi || diseaseLabelsVi[cls] || cls}</h4>
                    <p className="prediction-class-en">{pred.nameEn || pred.name_en || cls}</p>
                    <div className="prediction-confidence-bar">
                      <div
                        className="confidence-fill"
                        style={{ width: `${conf}%`, backgroundColor: getConfidenceColor(conf) }}
                      />
                    </div>
                    <div className="prediction-confidence-text">{conf.toFixed(1)}%</div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {(diagnosis.overlayImagePath || diagnosis.heatmapImagePath) && (
        <div className="heatmap-card">
          <h3>Vùng Bệnh Được Phát Hiện</h3>
          <p className="heatmap-description">
            Vùng màu đánh dấu các pixel bất thường mà mô hình tập trung trên lá.
          </p>
          <div className="heatmap-image">
            <img
              src={`${api.defaults.baseURL}${diagnosis.overlayImagePath || diagnosis.heatmapImagePath}`}
              alt="Vùng bệnh được phát hiện"
              onError={(e) => {
                e.target.style.display = 'none';
                const sibling = e.target.nextSibling;
                if (sibling) sibling.style.display = 'block';
              }}
            />
            <div className="image-error" style={{ display: 'none' }}>
              Không thể tải overlay.
            </div>
          </div>
        </div>
      )}

      {diagnosis.recommendation && (
        <div className="recommendation-card">
          <h3>Khuyến Nghị Điều Trị</h3>

          <div className="recommendation-grid">
            <div className="recommendation-item">
              <div className="recommendation-content">
                <h4>Triệu Chứng</h4>
                <p>{diagnosis.recommendation.symptoms}</p>
              </div>
            </div>
            <div className="recommendation-item">
              <div className="recommendation-content">
                <h4>Nguyên Nhân</h4>
                <p>{diagnosis.recommendation.cause}</p>
              </div>
            </div>
            <div className="recommendation-item">
              <div className="recommendation-content">
                <h4>Cách Điều Trị</h4>
                <p>{diagnosis.recommendation.treatment}</p>
              </div>
            </div>
            <div className="recommendation-item">
              <div className="recommendation-content">
                <h4>Phòng Ngừa</h4>
                <p>{diagnosis.recommendation.prevention}</p>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="result-actions">
        <button onClick={handleNewDiagnosis} className="btn-new-diagnosis">
          Chẩn đoán mới
        </button>
        <button onClick={handleBack} className="btn-back-action">
          Về lịch sử
        </button>
      </div>
    </div>
  );
};

export default TomatoResult;
