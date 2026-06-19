import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDiagnosis } from '../contexts/DiagnosisContext';
import { useAuth } from '../contexts/AuthContext';
import api from '../services/api';
import './TomatoDiagnose.css';

const TomatoDiagnose = () => {
  const navigate = useNavigate();
  const { user, isAuthenticated } = useAuth();
  const {
    selectedFile,
    setSelectedFile,
    preview,
    setPreview,
    results,
    setResults,
    loading,
    setLoading,
    error,
    setError,
    clearDiagnosis,
  } = useDiagnosis();

  const [userId, setUserId] = useState('anonymous');

  useEffect(() => {
    if (isAuthenticated && user?._id) {
      setUserId(user._id);
    } else {
      setUserId('anonymous');
    }
  }, [isAuthenticated, user]);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    if (!validTypes.includes(file.type)) {
      setError('Vui lòng chọn file JPG hoặc PNG.');
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError('Kích thước file tối đa 10MB.');
      return;
    }

    setSelectedFile(file);
    setPreview(URL.createObjectURL(file));
    setResults(null);
    setError(null);
  };

  const handleDiagnose = async () => {
    if (!selectedFile) {
      setError('Vui lòng chọn ảnh trước khi chẩn đoán.');
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('userId', userId);

    try {
      const response = await api.post('/api/tomato/diagnose', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      setResults(response.data);

      const warnings = response.data?.warnings || [];
      const confidence = response.data?.diagnosis?.confidence || 0;
      const isReliable = response.data?.diagnosis?.isReliable !== false;

      if (warnings.length > 0) {
        const highOrCritical = warnings.find(
          (w) => w.level === 'CRITICAL' || w.level === 'HIGH'
        );
        if (highOrCritical) {
          const msg = [
            highOrCritical.message || 'Cảnh báo chất lượng kết quả',
            highOrCritical.details || '',
            highOrCritical.suggestion || '',
          ]
            .filter(Boolean)
            .join('\n\n');
          setTimeout(() => alert(msg), 250);
        }
      } else if (isReliable && confidence > 80) {
        const msg = `Chẩn đoán hoàn tất.\nBệnh: ${response.data.diagnosis.diseaseNameVi}`;
        setTimeout(() => alert(msg), 250);
      }
    } catch (err) {
      const errorMessage =
        err.data?.error?.message ||
        err.data?.details ||
        err.data?.error ||
        err.response?.data?.error?.message ||
        err.response?.data?.error ||
        'Không thể chẩn đoán, vui lòng thử lại.';
      setError(errorMessage);
      alert(errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => clearDiagnosis();
  const handleViewHistory = () => navigate('/tomato-history');

  const getSeverityColor = (confidence, isReliable) => {
    if (!isReliable) return '#525f6b';
    if (confidence >= 80) return '#1f7a4d';
    if (confidence >= 60) return '#9a6b11';
    return '#9b2c2c';
  };

  const getSeverityLabel = (confidence, isReliable) => {
    if (!isReliable) return 'Độ tin cậy thấp, cần xem xét thêm';
    if (confidence >= 80) return 'Độ tin cậy cao';
    if (confidence >= 60) return 'Độ tin cậy trung bình';
    return 'Độ tin cậy thấp';
  };

  const normalizeSeverity = (value) => {
    if (!value || value.severity === 'unknown') return null;

    const affectedPercentage =
      typeof value.affectedPercentage === 'number'
        ? value.affectedPercentage
        : (typeof value.affected_percentage === 'number' ? value.affected_percentage : 0);

    return {
      label: value.severityVi || value.severity_vi || value.severityEn || value.severity_en || value.severity,
      level: value.severityLevel ?? value.severity_level ?? -1,
      color: value.severityColor || value.severity_color || '#6b7280',
      affectedPercentage: Math.max(0, Math.min(100, affectedPercentage)),
    };
  };

  const severity = normalizeSeverity(results?.severity || results?.diagnosis?.severity);

  return (
    <div className="tomato-diagnose-container">
      <div className="tomato-diagnose-header">
        <h1>Chẩn Đoán Bệnh Cà Chua</h1>
        <p>Phân tích ảnh lá cà chua và trả kết quả đánh giá tự động.</p>
      </div>

      <div className="tomato-diagnose-content">
        <div className="upload-section">
          <div className="upload-card">
            <h3>Nhập Ảnh Đầu Vào</h3>

            <div className="user-input">
              <label htmlFor="userId">User ID (tùy chọn)</label>
              <input
                type="text"
                id="userId"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                disabled={isAuthenticated}
                placeholder="Mặc định: anonymous"
                className="user-id-input"
              />
            </div>

            <div className="file-input-wrapper">
              <input
                type="file"
                id="tomato-file"
                accept="image/jpeg,image/jpg,image/png"
                onChange={handleFileSelect}
                style={{ display: 'none' }}
              />
              <label
                htmlFor="tomato-file"
                className="file-input-label"
                title={selectedFile ? selectedFile.name : 'Chọn ảnh JPG/PNG (tối đa 10MB)'}
              >
                {selectedFile ? selectedFile.name : 'Chọn ảnh JPG/PNG (tối đa 10MB)'}
              </label>
            </div>

            {preview && (
              <div className="preview-section">
                <img src={preview} alt="Preview" className="preview-image" />
              </div>
            )}

            <div className="action-buttons">
              <button onClick={handleDiagnose} disabled={!selectedFile || loading} className="btn-diagnose">
                {loading ? 'Đang phân tích...' : 'Chẩn đoán'}
              </button>
              <button onClick={handleClear} disabled={loading} className="btn-clear">
                Xóa
              </button>
              <button onClick={handleViewHistory} className="btn-history">
                Lịch sử
              </button>
            </div>

            {error && <div className="error-message">{error}</div>}
          </div>
        </div>

        {results && (
          <div className="results-section fade-in">
            {results.warnings && results.warnings.length > 0 && (
              <div className="warnings-section">
                {results.warnings.map((warning, index) => (
                  <div
                    key={index}
                    className={`warning-card warning-${(warning.level || 'medium').toLowerCase()}`}
                  >
                    <div className="warning-header">
                      <span className="warning-icon">!</span>
                      <h3>{warning.message}</h3>
                    </div>
                    <p className="warning-details">{warning.details}</p>
                    {warning.suggestion && (
                      <div className="warning-suggestion">
                        <strong>Khuyến nghị:</strong>
                        <pre>{warning.suggestion}</pre>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div
              className="diagnosis-banner"
              style={{ backgroundColor: getSeverityColor(results.diagnosis.confidence, results.diagnosis.isReliable) }}
            >
              <h2>{results.diagnosis.diseaseNameVi}</h2>
              <p className="disease-name-en">{results.diagnosis.diseaseNameEn}</p>
              {/* Ẩn độ tin cậy
              <p className="confidence">
                Độ tin cậy: {results.diagnosis.confidence.toFixed(1)}%
                {results.diagnosis.rawConfidence &&
                  results.diagnosis.rawConfidence !== results.diagnosis.confidence && (
                    <span className="raw-confidence">
                      {' '}
                      (gốc: {results.diagnosis.rawConfidence.toFixed(1)}%)
                    </span>
                  )}
              </p>
              <p className="severity-label">
                {getSeverityLabel(results.diagnosis.confidence, results.diagnosis.isReliable)}
              </p>
              */}
              {!results.diagnosis.isReliable && (
                <p className="unreliable-warning">
                  Kết quả này có thể không chính xác. Nên kiểm tra bổ sung trước khi quyết định.
                </p>
              )}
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

            <div className="predictions-card">
              <h3>Top 3 Dự Đoán</h3>
              <div className="predictions-list">
                {results.diagnosis.top3Predictions.map((pred, index) => (
                  <div key={index} className="prediction-item">
                    <div className="prediction-rank">#{index + 1}</div>
                    <div className="prediction-info">
                      <div className="prediction-name">{pred.name_vi || pred.nameVi || pred.class}</div>
                      <div className="prediction-name-en">{pred.name_en || pred.nameEn || pred.class}</div>
                    </div>
                    <div className="prediction-confidence">
                      <div className="confidence-bar">
                        <div className="confidence-fill" style={{ width: `${pred.confidence}%` }} />
                      </div>
                      <span className="confidence-text">{pred.confidence.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {(results.overlay || results.heatmap) && (
              <div className="heatmap-card">
                <h3>Vùng Bệnh Được Phát Hiện</h3>
                <p className="heatmap-description">
                  Vùng màu đánh dấu các pixel bất thường mà mô hình tập trung trên lá.
                </p>
                <div className="heatmap-image">
                  <img src={`${api.defaults.baseURL}${results.overlay || results.heatmap}`} alt="Vùng bệnh được phát hiện" />
                </div>
              </div>
            )}

            {results.recommendation && (
              <div className="recommendation-card">
                <h3>Khuyến Nghị Điều Trị</h3>

                <div className="recommendation-section">
                  <h4>Triệu Chứng</h4>
                  <p>{results.recommendation.symptoms}</p>
                </div>

                <div className="recommendation-section">
                  <h4>Nguyên Nhân</h4>
                  <p>{results.recommendation.cause}</p>
                </div>

                <div className="recommendation-section">
                  <h4>Cách Điều Trị</h4>
                  <p>{results.recommendation.treatment}</p>
                </div>

                <div className="recommendation-section">
                  <h4>Phòng Ngừa</h4>
                  <p>{results.recommendation.prevention}</p>
                </div>
              </div>
            )}

            {results.performance && (
              <div className="performance-card">
                <h3>Hiệu Suất và Độ Tin Cậy</h3>
                <div className="performance-stats">
                  <div className="stat-item">
                    <span className="stat-label">Thời gian ML processing:</span>
                    <span className="stat-value">{results.performance.processing_time_s?.toFixed(2)}s</span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Tổng thời gian:</span>
                    <span className="stat-value">{results.performance.total_time_ms}ms</span>
                  </div>
                  {results.oodDetection && (
                    <>
                      <div className="stat-item">
                        <span className="stat-label">OOD detection:</span>
                        <span className="stat-value">
                          {results.oodDetection.action} ({results.oodDetection.confidenceLevel})
                        </span>
                      </div>
                      <div className="stat-item">
                        <span className="stat-label">OOD score:</span>
                        <span className="stat-value">
                          {((results.oodDetection.oodScore || results.oodDetection.ood_score || 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                  {results.qualityCheck && (
                    <>
                      <div className="stat-item">
                        <span className="stat-label">Chất lượng ảnh:</span>
                        <span className="stat-value">
                          {results.qualityCheck.overallQuality || results.qualityCheck.overall_quality}
                        </span>
                      </div>
                      <div className="stat-item">
                        <span className="stat-label">Quality score:</span>
                        <span className="stat-value">
                          {((results.qualityCheck.qualityScore || results.qualityCheck.quality_score || 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                  {results.calibration && (
                    <div className="stat-item">
                      <span className="stat-label">Confidence adjustment:</span>
                      <span className="stat-value">{(results.calibration.totalAdjustment * 100).toFixed(1)}%</span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {results.diagnosisId && (
              <div className="diagnosis-id">
                <small>Diagnosis ID: {results.diagnosisId}</small>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default TomatoDiagnose;
